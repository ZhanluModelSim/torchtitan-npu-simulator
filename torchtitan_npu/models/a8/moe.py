# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fixed-width A8 experts with ordinary or paired latent inputs."""

import math

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.nn import functional as F
from torchtitan.protocols.module import Module, ModuleList

from torchtitan_npu.models.omni100t.layers import Linear, SwiGLU, VariableWidthDispatcher, shard_expert_weights
from torchtitan_npu.models.system3 import model as system3

from .parallel import reduce_sum


class _RouteScores(Module):
    sequence_meshes: tuple[DeviceMesh, ...] = ()

    def __init__(self, num_experts: int, top_k: int, route_scale: float | None, *, balanced: bool):
        super().__init__()
        self.num_experts, self.top_k = num_experts, top_k
        self.route_scale = route_scale
        self._debug_force_load_balance = balanced

    def forward(self, logits: torch.Tensor):
        probs = logits.softmax(-1)
        scores = probs if self.route_scale is None else system3.sqrtsoftplus(logits) * self.route_scale
        weights, ids = scores.topk(self.top_k, dim=-1)
        if self._debug_force_load_balance and logits.is_meta:
            ids = torch.arange(ids.numel(), device=logits.device).view_as(ids) % self.num_experts
            weights = scores.gather(1, ids)
        eps = 1e-9 if self.route_scale is None else 1e-8
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(eps)
        # The counts also give the reference's mean one-hot density, without
        # allocating [tokens, top_k, experts].
        counts = ids.new_zeros(self.num_experts)
        counts.scatter_add_(0, ids.flatten(), torch.ones_like(ids).flatten())
        # The auxiliary density is document-wide. Keep local dispatch counts
        # separate and average the probability terms through the loss weights.
        density = counts.float()
        assignments = ids.numel()
        for mesh in self.sequence_meshes:
            density = reduce_sum(density, mesh)
            assignments *= mesh.size()
        balance = self.num_experts * ((density / assignments) * probs.mean(0)).sum()
        return ids, weights, counts, balance


class _SharedExpert(SwiGLU):
    def forward(self, x: torch.Tensor, up: torch.Tensor | None = None, clamp: float | None = None) -> torch.Tensor:
        if up is None:
            return super().forward(x)
        return self.w2(system3.swiglu(self.w3(up), self.w1(x), clamp))


class A8MoE(Module):
    """ETD sends both latent projections in one dispatch and returns one latent vector."""

    def __init__(
        self,
        *,
        dim: int,
        num_experts: int,
        top_k: int,
        intermediate: int,
        shared: int,
        latent: int | None = None,
        clamp: float | None = None,
        route_scale: float | None = None,
        aux_weight: float = 1.0,
        z_weight: float = 0.0,
    ):
        super().__init__()
        if not 0 < top_k <= num_experts or shared < 1 or (latent is None) != (route_scale is None):
            raise ValueError("Invalid A8 routing or latent expert configuration")
        self.grouped_projection = None
        self.width = width = latent or dim
        self.intermediate = intermediate
        self.clamp = clamp
        self.aux_weight, self.z_weight = aux_weight, z_weight
        self.latent = latent is not None
        if self.latent:
            self.gate_down, self.up_down = Linear(dim, width), Linear(dim, width)
            self.latent_up = Linear(width, dim)
        self.router = Linear(dim, num_experts)
        if self.latent:
            system3.normal_init_(self.router.weight, std=0.02 / math.sqrt(num_experts))
        self.routing = _RouteScores(num_experts, top_k, route_scale, balanced=self.router.weight.is_meta)
        self.shared = ModuleList(_SharedExpert(width, intermediate) for _ in range(shared))
        self.w_gate = nn.Parameter(torch.empty(num_experts, intermediate, width))
        self.w_up = nn.Parameter(torch.empty(num_experts, intermediate, width))
        self.w_down = nn.Parameter(torch.empty(num_experts, width, intermediate))
        for weight in (self.w_gate, self.w_up, self.w_down):
            if self.latent:
                bound = 1 / math.sqrt(weight.size(-1))
                nn.init.uniform_(weight, -bound, bound)
            else:
                nn.init.normal_(weight, std=0.02)
        if not self.latent:
            for weight in self.shared.parameters():
                nn.init.normal_(weight, std=0.02)
        self.token_dispatcher = VariableWidthDispatcher(
            VariableWidthDispatcher.Config(num_experts=num_experts, top_k=top_k)
        )

    def shard_experts(self, mesh) -> None:
        self.token_dispatcher.wire_meshes(ep_mesh=mesh)
        shard_expert_weights(self, mesh)

    def _experts(self, payload: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        gate, up = payload.chunk(2, dim=-1) if self.latent else (payload, payload)
        if not payload.is_meta:
            # Small CPU oracle uses the original FP32 linear math. The dispatcher
            # already placed each expert's tokens in one contiguous interval.
            sizes = counts.tolist()
            parts = []
            for i, (g, u) in enumerate(zip(gate.split(sizes), up.split(sizes), strict=True)):
                act = system3.swiglu(F.linear(u, self.w_up[i]), F.linear(g, self.w_gate[i]), self.clamp)
                parts.append(F.linear(act, self.w_down[i]))
            return torch.cat(parts)

        offsets = counts.cumsum(0, dtype=torch.int32)

        def project(x, weight, rows, cols):
            local = weight.to_local() if isinstance(weight, DTensor) else weight
            matrices = local.view(counts.numel(), rows, cols)
            transposed = matrices.bfloat16().transpose(1, 2)
            if self.grouped_projection is not None:
                return self.grouped_projection(x, transposed, offsets)
            return torch._grouped_mm(x, transposed, offs=offsets)

        g = gate.bfloat16().contiguous()
        u = up.bfloat16().contiguous() if self.latent else g
        gate_out = project(g, self.w_gate, self.intermediate, self.width)
        up_out = project(u, self.w_up, self.intermediate, self.width)
        act = system3.swiglu(up_out, gate_out, self.clamp)
        return project(act, self.w_down, self.width, self.intermediate).to(payload.dtype)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = x.flatten(0, 1)
        logits = self.router(tokens).float()
        ids, scores, counts, balance = self.routing(logits)
        aux = self.aux_weight * balance
        if self.z_weight:
            aux = aux + self.z_weight * logits.logsumexp(-1).square().mean()
        if self.latent:
            gate, up = self.gate_down(tokens), self.up_down(tokens)
            packed = torch.cat((gate, up), -1)
            shared = sum(e(gate, up, self.clamp) for e in self.shared)
        else:
            gate = packed = tokens
            shared = sum(e(tokens) for e in self.shared)
        payload, local_counts, metadata = self.token_dispatcher.dispatch(packed, scores, ids, counts)
        routed = self.token_dispatcher.combine(self._experts(payload, local_counts), metadata, gate)
        out = routed + shared
        return (self.latent_up(out) if self.latent else out).view_as(x), aux
