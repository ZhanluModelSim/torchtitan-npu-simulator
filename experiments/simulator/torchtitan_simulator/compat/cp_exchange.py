# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Observe DeepSeek V4's CP doc-chunk restore and ratio-4 carry exchanges."""

from __future__ import annotations

import logging
from functools import wraps
from importlib import metadata

import torch
import torch.distributed as dist

from torchtitan_simulator.capture.collective_facts import collective_fact_scope, retain_backward_facts


def _process_group_ranks(group) -> list[int]:
    process_group = group.get_group() if hasattr(group, "get_group") else group
    return dist.get_process_group_ranks(process_group)


def observe_deepseek_v4_cp_exchange(scope) -> list[list[int]]:
    """Observe CP exchanges and retain host split lists across the Meta lift."""
    from torchtitan_npu.models.deepseek_v4 import cp_attention, cp_compressor
    from torchtitan_npu.models.deepseek_v4 import metadata as dsv4_metadata

    original_chunk_plan = cp_attention.chunk_plan
    original_to_slab = cp_attention.to_slab
    original_carry_exchange = cp_compressor.CarryExchange._exchange
    plans: dict[
        tuple[int, int], tuple[list[int], list[int], int, tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]
    ] = {}
    host_splits: list[list[int]] = []
    warned_missing_backward = False

    def _warn_missing_backward(unmatched_nodes: tuple[str, ...]) -> None:
        nonlocal warned_missing_backward
        if warned_missing_backward:
            return
        warned_missing_backward = True
        versions = []
        for package in ("torchtitan-npu", "spmd-types", "torch"):
            try:
                version = metadata.version(package)
            except metadata.PackageNotFoundError:
                version = "unknown"
            versions.append(f"{package}={version}")
        logging.getLogger(__name__).warning(
            "DeepSeek V4 CP exchange retained forward routing facts but could not identify the native "
            "backward collective. Backward geometry is unavailable. Observed nodes: %s. Installed: %s",
            ", ".join(unmatched_nodes) or "<none>",
            ", ".join(versions),
        )

    @wraps(original_chunk_plan)
    def observe_plan(cu_seqlens: torch.Tensor, cp_size: int, rank: int, slab_len: int):
        plan = original_chunk_plan(cu_seqlens, cp_size, rank, slab_len)
        peer_plans = [
            plan if peer == rank else original_chunk_plan(cu_seqlens, cp_size, peer, slab_len)
            for peer in range(cp_size)
        ]
        # ``chunk_plan`` names ``send_split``/``recv_split`` for slab -> doc-chunk,
        # while ``to_slab`` executes the reverse (doc-chunk -> slab) exchange:
        # ``input_split_sizes=plan.recv_split``, ``output_split_sizes=plan.send_split``.
        sends = tuple(tuple(peer_plan.recv_split) for peer_plan in peer_plans)
        receives = tuple(tuple(peer_plan.send_split) for peer_plan in peer_plans)
        # The host lists survive the Meta lift. Keep both references so IDs cannot
        # be reused or confused between two plans with equal local split counts.
        plans[id(plan.recv_split), id(plan.send_split)] = (plan.recv_split, plan.send_split, rank, sends, receives)
        host_splits.extend((plan.send_split, plan.recv_split))
        return plan

    @wraps(original_to_slab)
    def observe_to_slab(tensor: torch.Tensor, plan, *, group):
        if plan is None or group is None or tensor.device.type != "meta":
            return original_to_slab(tensor, plan, group=group)
        entry = plans.get((id(plan.recv_split), id(plan.send_split)))
        if entry is None or entry[0] is not plan.recv_split or entry[1] is not plan.send_split:
            return original_to_slab(tensor, plan, group=group)
        _, _, local, sends, receives = entry
        ranks = _process_group_ranks(group)
        if (
            len(ranks) != len(sends)
            or ranks[local] != dist.get_rank()
            or tuple(plan.recv_split) != sends[local]
            or tuple(plan.send_split) != receives[local]
            or tensor.size(0) != 1
            or tensor.size(1) != sum(plan.recv_split)
        ):
            raise ValueError("CP exchange contradicts its native routing plan or ordered process group")
        tail = tensor.shape[2:]
        facts = {
            "source": "deepseek_v4_cp_routing_geometry_v1",
            "send_rows": sends,
            "recv_rows": receives,
            "rank_input_shapes": [(sum(row), *tail) for row in sends],
            "rank_output_shapes": [(sum(row), *tail) for row in receives],
        }
        with collective_fact_scope(facts):
            result = original_to_slab(tensor, plan, group=group)
        if tensor.requires_grad and torch.is_grad_enabled():
            unmatched_nodes = retain_backward_facts(result, facts, source=tensor)
            if unmatched_nodes is not None:
                _warn_missing_backward(unmatched_nodes)
        return result

    @wraps(original_carry_exchange)
    def observe_carry_exchange(self, x: torch.Tensor, *, group, send_split: list[int], recv_split: list[int]):
        if group is None or x.device.type != "meta":
            return original_carry_exchange(self, x, group=group, send_split=send_split, recv_split=recv_split)
        ranks = _process_group_ranks(group)
        cp_size = len(ranks)
        local = ranks.index(dist.get_rank())
        sends = tuple(tuple(cp_compressor._ring_split(peer + 1, self.ratio, cp_size)) for peer in range(cp_size))
        receives = tuple(tuple(cp_compressor._ring_split(peer - 1, self.ratio, cp_size)) for peer in range(cp_size))
        if tuple(send_split) != sends[local] or tuple(recv_split) != receives[local]:
            raise ValueError("CP carry exchange contradicts its native ring routing plan or ordered process group")
        tail = x.shape[2:]
        facts = {
            "source": "deepseek_v4_cp_routing_geometry_v1",
            "send_rows": sends,
            "recv_rows": receives,
            "rank_input_shapes": [(sum(row), *tail) for row in sends],
            "rank_output_shapes": [(sum(row), *tail) for row in receives],
        }
        with collective_fact_scope(facts):
            result = original_carry_exchange(self, x, group=group, send_split=send_split, recv_split=recv_split)
        if x.requires_grad and torch.is_grad_enabled():
            unmatched_nodes = retain_backward_facts(result, facts, source=x)
            if unmatched_nodes is not None:
                _warn_missing_backward(unmatched_nodes)
        return result

    scope.replace(cp_attention, "chunk_plan", observe_plan)
    if getattr(dsv4_metadata, "chunk_plan", None) is original_chunk_plan:
        scope.replace(dsv4_metadata, "chunk_plan", observe_plan)
    scope.replace(cp_attention, "to_slab", observe_to_slab)
    scope.replace(cp_compressor.CarryExchange, "_exchange", observe_carry_exchange)
    return host_splits
