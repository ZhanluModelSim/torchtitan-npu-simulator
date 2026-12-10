# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Give data-dependent MotVLA selection operators a shape on Meta."""

from contextvars import ContextVar

import torch
from torch import Tensor


@torch.library.custom_op("routing::bincount_with_size", mutates_args=())
def _bincount_with_size(indices: Tensor, size: int) -> Tensor:
    return indices.bincount(minlength=size)


@_bincount_with_size.register_fake
def _bincount_with_size_fake(indices, size):
    return indices.new_empty((size,), dtype=torch.int64)


def install_motvla_meta_routing(scope, *, image_tokens, prefix_tokens):
    from torchtitan_npu.models.motvla.model import MoE

    native_select = MoE._select_expert
    native_count = MoE._count_selected
    native_valid_rows = MoE._valid_rows

    def valid_rows(module, valid):
        if valid.device.type != "meta":
            return native_valid_rows(module, valid)
        return torch.nonzero_static(valid.flatten(), size=valid.numel() - 7).flatten()

    def select(module, ids, valid, expert):
        if ids.device.type != "meta":
            return native_select(module, ids, valid, expert)
        valid_tokens = valid.numel() - 7
        quotient, remainder = divmod(valid_tokens * module.c.topk, module.c.experts)
        mask = (ids == expert) & valid.flatten()[:, None]
        return torch.nonzero_static(mask, size=quotient + (expert < remainder)).unbind(1)

    def count(module, ids, take, *, is_image):
        if ids.device.type != "meta":
            return native_count(module, ids, take, is_image=is_image)
        # The input adapter supplies all visual tokens and seven text pads.
        visual_count = take.numel() // prefix_tokens * image_tokens
        num_tokens = visual_count if is_image else take.numel() - visual_count - 7
        selected_rows = torch.nonzero_static(take, size=num_tokens).flatten()
        return _bincount_with_size(ids[selected_rows].flatten(), module.c.experts).float()

    scope.replace(MoE, "_valid_rows", valid_rows)
    scope.replace(MoE, "_select_expert", select)
    scope.replace(MoE, "_count_selected", count)


def install_motvla_grouped_offsets(scope):
    """Retain the per-expert counts proved by the simulator's balanced routes."""
    from torchtitan_npu.models.motvla.experts import GroupedExperts, GroupedRouting
    from torchtitan_simulator.capture.grouped_matmul import retain_group_sizes

    group_sizes: ContextVar[tuple[int, ...] | None] = ContextVar("motvla_group_sizes", default=None)
    native_route = GroupedRouting.forward
    native_offsets = GroupedExperts.group_offsets

    def route(module, flat, shared, valid_rows, weights, ids):
        if not flat.is_meta:
            return native_route(module, flat, shared, valid_rows, weights, ids)
        dispatcher = module.token_dispatcher
        mesh = getattr(dispatcher, "ep_mesh", None)
        ep_size, ep_rank = (mesh.size(), mesh.get_local_rank()) if mesh is not None else (1, 0)
        experts = dispatcher.num_experts
        if experts % ep_size:
            raise ValueError("MotVLA grouped offsets require complete expert partitions")
        quotient, remainder = divmod(valid_rows.shape[0] * dispatcher.top_k, experts)
        local_experts = experts // ep_size
        start = ep_rank * local_experts
        sizes = tuple(ep_size * (quotient + int(idx < remainder)) for idx in range(start, start + local_experts))
        token = group_sizes.set(sizes)
        try:
            return native_route(module, flat, shared, valid_rows, weights, ids)
        finally:
            group_sizes.reset(token)

    def offsets(module, counts):
        result = native_offsets(module, counts)
        sizes = group_sizes.get()
        if sizes is not None:
            retain_group_sizes(result, sizes)
        return result

    scope.replace(GroupedRouting, "forward", route)
    scope.replace(GroupedExperts, "group_offsets", offsets)
