# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Grouped GEMM and routing follow TorchTitan's grouped experts.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F


class Qwen4MLP(nn.Module):
    def __init__(self, dim, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(dim, intermediate_size, bias=False)
        self.up_proj = nn.Linear(dim, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen4Experts(nn.Module):
    """Use TorchTitan's grouped GEMM with the Qwen4 packed gate/up layout."""

    def __init__(self, config, grouped):
        super().__init__()
        self.grouped = grouped
        self.num_experts = config.num_experts
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * config.moe_intermediate_size, config.hidden_size)
        )
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, config.hidden_size, config.moe_intermediate_size))

    def _grouped_forward(self, x, counts):
        offsets = counts.cumsum(dim=0, dtype=torch.int32)
        first = torch._grouped_mm(x.bfloat16(), self.gate_up_proj.bfloat16().transpose(-2, -1), offs=offsets)
        if x.device.type == "npu":
            import torch_npu

            hidden = torch_npu.npu_swiglu(first, dim=-1)
        else:
            gate, up = first.chunk(2, dim=-1)
            hidden = F.silu(gate) * up
        output = torch._grouped_mm(hidden, self.down_proj.bfloat16().transpose(-2, -1), offs=offsets)
        return output.to(x.dtype)

    def _reference_forward(self, x, token_ids, scores, counts):
        output = torch.zeros_like(x)
        starts = [0, *counts.cumsum(0).tolist()]
        for expert, (start, end) in enumerate(pairwise(starts)):
            if start < end:
                ids = token_ids[start:end]
                gate, up = F.linear(x.index_select(0, ids), self.gate_up_proj[expert]).chunk(2, dim=-1)
                hidden = F.linear(F.silu(gate) * up, self.down_proj[expert])
                output.index_add_(0, ids, hidden * scores[start:end, None])
        return output

    def _npu_grouped_forward(self, x, indices, weights):
        import torch_npu

        permuted, row_ids = torch_npu.npu_moe_token_permute(x.contiguous(), indices.to(torch.int32).contiguous())
        counts = torch.histc(indices.float(), bins=self.num_experts, min=0, max=self.num_experts)
        routed = self._grouped_forward(permuted, counts)
        return torch_npu.npu_moe_token_unpermute(routed, row_ids, probs=weights.contiguous())

    def forward(self, x, indices, weights):
        if self.grouped and x.device.type == "npu":
            return self._npu_grouped_forward(x, indices, weights)
        topk = indices.size(-1)
        flat_indices = indices.flatten()
        # Expert IDs are exactly representable in FP32. Ascend sorts integer
        # tensors on AICPU, while this form stays on the accelerator.
        sort_keys = flat_indices.float() if x.device.type == "npu" else flat_indices
        order = sort_keys.argsort(stable=True)
        counts = torch.bincount(flat_indices, minlength=self.num_experts)
        token_ids = order // topk
        if not self.grouped:
            return self._reference_forward(x, token_ids, weights.flatten().index_select(0, order), counts)
        routed = self._grouped_forward(x.index_select(0, token_ids), counts)
        combined = torch.empty_like(routed).index_copy_(0, order, routed)
        return (combined.unflatten(0, (-1, topk)) * weights[..., None]).sum(dim=1)


class Qwen4RoutedMLP(nn.Module):
    def __init__(self, config, grouped):
        super().__init__()
        self.topk = config.num_experts_per_tok
        self.normalize_scores = config.norm_topk_prob
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = Qwen4Experts(config, grouped)
        self.shared_expert = Qwen4MLP(config.hidden_size, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        scores = self.gate(tokens).softmax(-1, dtype=torch.float32)
        weights, indices = scores.topk(self.topk, dim=-1)
        if self.normalize_scores:
            weights = weights / weights.sum(-1, keepdim=True)
        routed = self.experts(tokens, indices, weights.to(tokens.dtype))
        shared = self.shared_expert_gate(tokens).sigmoid() * self.shared_expert(tokens)
        return (routed + shared).reshape_as(hidden)
