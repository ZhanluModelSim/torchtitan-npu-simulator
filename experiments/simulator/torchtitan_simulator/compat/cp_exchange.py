# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Retain full-group facts for the native DeepSeek CP exchanges."""

from __future__ import annotations

from contextvars import ContextVar
from functools import wraps
from typing import Any

import torch
import torch.distributed as dist

from torchtitan_simulator.capture.collective_facts import (
    collective_fact_scope,
    retain_backward_facts,
)

_PERMUTATION: ContextVar[torch.Tensor | None] = ContextVar("simulator_cp_permutation", default=None)
_WINDOW_FACTS: ContextVar[dict[str, Any] | None] = ContextVar(
    "simulator_cp_window_facts", default=None
)
_SOURCE = "deepseek_v4_cp_routing_geometry_v2"


def _group_ranks(group: Any) -> list[int]:
    process_group = group.get_group() if hasattr(group, "get_group") else group
    return dist.get_process_group_ranks(process_group)


def _host_values(tensor: torch.Tensor) -> torch.Tensor:
    values = getattr(tensor, "_sim_host_attention_values", None)
    if values is not None:
        return torch.tensor(values, dtype=torch.int64)
    if tensor.device.type == "cpu" and not tensor.is_meta:
        return tensor.to(torch.int64)
    raise RuntimeError("CP metadata requires host document boundaries before the Meta lift")


def _locations(permutation: torch.Tensor) -> torch.Tensor:
    permutation = permutation.detach().reshape(-1).to("cpu")
    locations = torch.empty_like(permutation)
    locations[permutation] = torch.arange(permutation.numel(), dtype=permutation.dtype)
    return locations


def _permutation() -> torch.Tensor:
    permutation = _PERMUTATION.get()
    if permutation is None:
        raise RuntimeError("CP exchange ran before native preprocessing bound its permutation")
    return permutation


def _flatten_counts(permutation: torch.Tensor, cp_size: int) -> torch.Tensor:
    if permutation.numel() % cp_size:
        raise ValueError("CP permutation length must be divisible by the CP degree")
    width = permutation.numel() // cp_size
    owners = (_locations(permutation) // width).reshape(cp_size, width)
    return torch.stack([torch.bincount(row, minlength=cp_size) for row in owners])


def _window_counts(
    permutation: torch.Tensor,
    metadata: Any,
    *,
    window_size: int,
    cp_size: int,
) -> torch.Tensor:
    from torchtitan_npu.models.deepseek_v4.cp_layout import DocumentRanges

    width = permutation.numel() // cp_size
    chunks = 2 * cp_size if metadata.head is not None else cp_size
    rows = permutation.reshape(cp_size, width)
    cu_seqlens = _host_values(metadata.cu_seqlens)
    # The local q frame is already rank-local; the native window planner uses the global row.
    query_cu = cu_seqlens
    head = DocumentRanges.build(rows, query_cu // chunks)
    tail = (
        DocumentRanges.build(rows, query_cu // chunks + width // 2)
        if metadata.head is not None
        else None
    )
    head_prefix = DocumentRanges(head.window(cu_seqlens, window_size).start, head.start)
    tail_prefix = (
        None
        if tail is None
        else DocumentRanges(tail.window(cu_seqlens, window_size).start, tail.start)
    )
    owners = _locations(permutation) // width
    counts = []
    for peer in range(cp_size):
        tokens = head_prefix.token_ids(peer)
        if tail_prefix is not None:
            tail_start = torch.maximum(tail_prefix.start[peer], head.start[peer])
            tail_end = torch.maximum(tail_start, tail_prefix.end[peer])
            tail_tokens = DocumentRanges(
                tail_start.unsqueeze(0), tail_end.unsqueeze(0)
            ).token_ids(0)
            tokens = torch.cat((tokens, tail_tokens))
            if tokens.numel() > 1:
                tokens, _ = torch.sort(tokens)
        remote = tokens[owners[tokens] != peer]
        # The native planner includes two local keys to keep the collective active.
        requested = torch.cat((remote, rows[peer, : min(2, width)]))
        counts.append(torch.bincount(owners[requested], minlength=cp_size))
    return torch.stack(counts)


def _facts(
    counts: torch.Tensor,
    *,
    tail: tuple[int, ...],
    ranks: list[int],
    local: int,
    plan: Any,
) -> dict[str, Any]:
    if counts.shape != (len(ranks), len(ranks)):
        raise ValueError("CP exchange facts do not cover the ordered process group")
    sends = tuple(tuple(int(value) for value in row) for row in counts.t().tolist())
    receives = tuple(tuple(int(value) for value in row) for row in counts.tolist())
    if (
        tuple(plan.send_split_sizes()) != sends[local]
        or tuple(plan.recv_split_sizes()) != receives[local]
    ):
        raise ValueError("CP exchange contradicts the native planner's split sizes")
    return {
        "source": _SOURCE,
        "send_rows": sends,
        "recv_rows": receives,
        "rank_input_shapes": [(sum(row), *tail) for row in sends],
        "rank_output_shapes": [(sum(row), *tail) for row in receives],
    }


def _retain(result: torch.Tensor, facts: dict[str, Any], source: torch.Tensor) -> None:
    if not source.requires_grad or not torch.is_grad_enabled():
        return
    unmatched = retain_backward_facts(result, facts, source=source)
    if unmatched is not None:
        raise RuntimeError(f"CP exchange backward facts could not be retained: {unmatched}")


def observe_deepseek_v4_cp_exchange(scope):
    """Install CP observers before parallelize binds native forward methods."""
    from torchtitan_npu.models.deepseek_v4.context_parallel import (
        CPAttention,
        ContextParallelCompressor,
        ContextParallelCompressorMixin,
    )

    def bind_permutation(permutation: torch.Tensor) -> None:
        if permutation.device.type != "cpu" or permutation.is_meta:
            raise RuntimeError("CP capture requires the native host permutation")
        token = _PERMUTATION.set(permutation.detach())
        scope.defer(lambda: _PERMUTATION.reset(token))

    original_attention = CPAttention.forward
    original_window = CPAttention._exchange_window
    original_flatten = ContextParallelCompressorMixin._restore_flat_input
    original_carry = ContextParallelCompressor._prepend_carry
    flatten_cache: dict[int, torch.Tensor] = {}
    window_cache: dict[tuple[Any, ...], torch.Tensor] = {}

    @wraps(original_attention)
    def observe_attention(self, q, swa_k, attn_sink, attention_metadata, **kwargs):
        group = self.group
        if (
            q.device.type != "meta"
            or group is None
            or group.size() <= 1
            or attention_metadata.xchg is None
        ):
            return original_attention(self, q, swa_k, attn_sink, attention_metadata, **kwargs)
        ranks = _group_ranks(group)
        local = ranks.index(dist.get_rank())
        window_size = self.inner.window_size
        key = (
            len(ranks),
            window_size,
            attention_metadata.head is not None,
            tuple(_host_values(attention_metadata.cu_seqlens).tolist()),
        )
        counts = window_cache.get(key)
        if counts is None:
            counts = _window_counts(
                _permutation(), attention_metadata, window_size=window_size, cp_size=len(ranks)
            )
            window_cache[key] = counts
        facts = _facts(
            counts,
            tail=swa_k.shape[2:],
            ranks=ranks,
            local=local,
            plan=attention_metadata.xchg.swa,
        )
        window_token = _WINDOW_FACTS.set(facts)
        with collective_fact_scope(facts):
            try:
                return original_attention(self, q, swa_k, attn_sink, attention_metadata, **kwargs)
            finally:
                _WINDOW_FACTS.reset(window_token)

    @wraps(original_window)
    def observe_window(self, win_k, metadata):
        facts = _WINDOW_FACTS.get()
        if facts is None or win_k.device.type != "meta":
            return original_window(self, win_k, metadata)
        with collective_fact_scope(facts):
            result = original_window(self, win_k, metadata)
        for value in result:
            if value is not None:
                _retain(value, facts, win_k)
        return result

    @wraps(original_flatten)
    def observe_flatten(self, x, metadata):
        group = self.group
        if metadata is None or x.device.type != "meta" or group is None or group.size() <= 1:
            return original_flatten(self, x, metadata)
        ranks = _group_ranks(group)
        local = ranks.index(dist.get_rank())
        counts = flatten_cache.get(len(ranks))
        if counts is None:
            counts = _flatten_counts(_permutation(), len(ranks))
            flatten_cache[len(ranks)] = counts
        facts = _facts(counts, tail=x.shape[2:], ranks=ranks, local=local, plan=metadata)
        with collective_fact_scope(facts):
            result = original_flatten(self, x, metadata)
        _retain(result, facts, x)
        return result

    @wraps(original_carry)
    def observe_carry(self, x, positions):
        group = self.group
        if (
            x.device.type != "meta"
            or group is None
            or group.size() <= 1
            or self.compress_ratio != 4
        ):
            return original_carry(self, x, positions)
        ranks = _group_ranks(group)
        block = self.compress_ratio
        counts = torch.zeros((len(ranks), len(ranks)), dtype=torch.int64)
        for peer in range(len(ranks)):
            if peer + 1 < len(ranks):
                # Native rank zero has no predecessor and the last rank has no successor.
                counts[peer, peer + 1] = block
        facts = {
            "source": _SOURCE,
            "send_rows": tuple(tuple(int(value) for value in row) for row in counts.tolist()),
            "recv_rows": tuple(tuple(int(value) for value in row) for row in counts.t().tolist()),
            "rank_input_shapes": [(sum(row), *x.shape[2:]) for row in counts.tolist()],
            "rank_output_shapes": [(sum(row), *x.shape[2:]) for row in counts.t().tolist()],
        }
        with collective_fact_scope(facts):
            result = original_carry(self, x, positions)
        _retain(result[0], facts, x)
        return result

    scope.replace(CPAttention, "forward", observe_attention)
    scope.replace(CPAttention, "_exchange_window", observe_window)
    scope.replace(ContextParallelCompressorMixin, "_restore_flat_input", observe_flatten)
    scope.replace(ContextParallelCompressor, "_prepend_carry", observe_carry)
    return bind_permutation
