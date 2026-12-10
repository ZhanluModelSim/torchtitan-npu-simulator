# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Grouped execution of MotVLA's original routed experts."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from torchtitan.models.common.token_dispatcher import (
    AllToAllDispatchMetadata,
    AllToAllTokenDispatcher,
    LocalTokenDispatcher,
)


class GroupedExperts(nn.Module):
    """Expert-major weights and the gate/up/down grouped GEMMs from sys2mot."""

    def __init__(self, experts):
        super().__init__()
        self.limit = experts[0].limit
        self.num_experts = len(experts)
        for name in ("gate", "up", "down"):
            weights = torch.stack([getattr(expert, name).weight for expert in experts])
            self.register_parameter(name, nn.Parameter(weights))

    def group_offsets(self, counts):
        return counts.cumsum(0, dtype=torch.int32)

    def forward(self, routed, counts):
        gate, up, down = (p.to_local() if isinstance(p, DTensor) else p for p in (self.gate, self.up, self.down))
        if routed.device.type == "cpu":
            # Use ordinary BLAS for CPU parity and CPU-distributed tests.
            lengths = counts.tolist()

            def matmul(x, weights):
                parts = (F.linear(piece, weight) for piece, weight in zip(x.split(lengths), weights, strict=True))
                return torch.cat(tuple(parts))
        else:
            offsets = self.group_offsets(counts)

            def matmul(x, weights):
                return torch._grouped_mm(x.bfloat16(), weights.bfloat16().transpose(-2, -1), offs=offsets)

        gated, lifted = matmul(routed, gate), matmul(routed, up)
        if self.limit:
            gated = gated.clamp(max=self.limit)
            lifted = lifted.clamp(-self.limit, self.limit)
        return matmul(F.silu(gated) * lifted, down).to(routed.dtype)


class GroupedRouting(nn.Module):
    def __init__(self, experts, num_experts, top_k):
        super().__init__()
        self.experts = GroupedExperts(experts)
        self.token_dispatcher = LocalTokenDispatcher(LocalTokenDispatcher.Config(num_experts=num_experts, top_k=top_k))

    def apply_expert_parallel(self, mesh):
        self.token_dispatcher = AllToAllTokenDispatcher(
            AllToAllTokenDispatcher.Config(
                num_experts=self.token_dispatcher.num_experts,
                top_k=self.token_dispatcher.top_k,
            )
        )
        self.token_dispatcher.wire_meshes(ep_mesh=mesh)
        for name, param in self.experts.named_parameters():
            setattr(self.experts, name, nn.Parameter(distribute_tensor(param, mesh, [Shard(0)])))

    def forward(self, flat, shared, valid_rows, weights, ids):
        compact_ids = ids[valid_rows]
        if self._debug_force_load_balance:
            compact_ids = torch.arange(compact_ids.numel(), device=flat.device).view_as(compact_ids)
            compact_ids = compact_ids % self.token_dispatcher.num_experts
        counts = compact_ids.new_zeros(self.token_dispatcher.num_experts).scatter_add(
            0, compact_ids.flatten(), torch.ones_like(compact_ids).flatten()
        )
        dispatcher = self.token_dispatcher
        routed, local_counts, metadata = dispatcher.dispatch(flat[valid_rows], weights[valid_rows], compact_ids, counts)
        output = self.experts(routed, local_counts)
        if isinstance(dispatcher, AllToAllTokenDispatcher):
            assert dispatcher.ep_mesh is not None
            assert isinstance(metadata, AllToAllDispatchMetadata)
            output = dispatcher._unpermute(output, metadata.input_shape, metadata.permuted_indices)
            output = dispatcher._combine_token_exchange(
                output, dispatcher.ep_mesh.get_group(), metadata.input_splits, metadata.output_splits
            )
        rows = valid_rows[metadata.token_indices_experts_sorted_N]
        scores = metadata.topk_scores_experts_sorted_N.to(flat.dtype).unsqueeze(-1)
        return shared.index_add(0, rows, output * scores)

    @property
    def _debug_force_load_balance(self):
        return self.experts.gate.is_meta
