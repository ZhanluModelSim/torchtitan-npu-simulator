# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Override: run the DeepSeek-V4 MoE router gate on TileKernels.

Supported layers run the fused TileKernels moe_topk_gate pair
(``moe_topk_gate_forward_kernel_asc_kernel`` /
``moe_topk_gate_backward_kernel_asc_kernel`` through the compile-safe
``torchtitan_npu::tilelang_moe_topk_gate`` custom op): one forward launch
computes the sqrt(softplus) scores, applies the choice bias (the vision bias
on image tokens), selects the top-k in descending order and emits the
top-sum-normalised, scaled weights; the registered autograd backward runs the
fused backward kernel.

Configurations the fused kernel does not cover (hash routing, non-sqrtsoftplus
scoring, unnormalised weights, group-limited routing, debug force-balancing, a
selection order that is not explicitly descending, top-k wider than the
kernel's warp limit, or ``fused_moe_topk_gate=False``) keep the reference
composition below and only swap the top-k selection for the TileKernels TopK
indices kernel.  When ``fused_moe_topk_gate`` is enabled for a layer whose
recipe is unsupported, the router warns before taking the fallback.  The fused
branch returns before ``_select_experts``, so the fused gate and the standalone
``tilelang_topk_gate`` op never run for the same layer in one forward.

The 0.3.0 DeepSeek-V4 recipe does not set ``sorted_topk=True``, so enabling
this override on V4 only falls back and warns for its non-hash layers; the
fused branch currently applies to DeepSeek-V4.1 recipes, which set it
explicitly.  The fused branch does not compute score gradients: only
``grad_topk_weights`` reaches ``grad_logits``, and a score-dependent loss that
produces a non-``None`` ``grad_scores`` fails fast in the backward.
"""

# The fused branch keeps TorchTitan's shape-suffix variable names (x_BLD, logits_TE, ...).
# pylint: disable=huawei-invalid-name

import warnings
from dataclasses import dataclass

import torch
from torch.distributed.tensor import DTensor
from torchtitan.config import derive, override

from torchtitan_npu.ops.tilelang import tilelang_moe_topk_gate, tilelang_topk_gate
from torchtitan_npu.ops.tilelang.moe_topk_gate import MAX_MOE_TOPK
from torchtitan_npu.patches.torchtitan.models.common.moe import HashRouter

_MAX_FUSED_TOPK = MAX_MOE_TOPK


def _fused_gate_recipe_unsupported_reason(router: object) -> str | None:
    """Return why the fused kernel does not cover ``router``'s recipe."""

    score_func = getattr(router, "score_func", None)
    if score_func != "sqrtsoftplus":
        return f"score_func={score_func!r} (requires 'sqrtsoftplus')"
    if not getattr(router, "route_norm", False):
        return "route_norm=False"
    if getattr(router, "num_expert_groups", None) is not None:
        return "num_expert_groups is configured"
    if getattr(router, "_debug_force_load_balance", False):
        return "_debug_force_load_balance=True"
    if getattr(router, "sorted_topk", None) is not True:
        return "selection order is not explicitly descending (requires sorted_topk=True)"
    top_k = getattr(router, "top_k", 0)
    if top_k > _MAX_FUSED_TOPK:
        return f"top_k={top_k} (limit {_MAX_FUSED_TOPK})"
    return None


def _router_uses_fused_gate(router: object) -> bool:
    """Whether the fused kernel covers ``router``'s recipe."""

    return (
        bool(getattr(router, "fused_moe_topk_gate", True))
        and not bool(getattr(router, "hash", False))
        and _fused_gate_recipe_unsupported_reason(router) is None
    )


class TilelangHashRouter(HashRouter):
    """DeepSeek-V4 router using the fused TileKernels MoE TopK gate."""

    @dataclass(kw_only=True, slots=True)
    class Config(HashRouter.Config):
        # Opt out to keep the reference composition with the standalone TopK op.
        fused_moe_topk_gate: bool = True

    def __init__(self, config: Config):
        super().__init__(config)
        self.fused_moe_topk_gate = config.fused_moe_topk_gate
        self._warn_if_fused_gate_falls_back()

    def _warn_if_fused_gate_falls_back(self) -> None:
        """Warn when an enabled fused gate cannot cover this layer."""

        if not self.fused_moe_topk_gate or self.hash:
            return
        reason = _fused_gate_recipe_unsupported_reason(self)
        if reason is None:
            return
        warnings.warn(
            f"fused_moe_topk_gate=True is not supported by {type(self).__qualname__}; "
            f"falling back to the standalone topk_gate path: {reason}",
            UserWarning,
            stacklevel=2,
        )

    def _select_experts(self, scores_for_choice: torch.Tensor) -> torch.Tensor:
        if isinstance(scores_for_choice, DTensor):
            raise ValueError("TileKernels topk_gate does not support DTensor inputs.")
        if scores_for_choice.device.type != "npu":
            raise ValueError("TileKernels topk_gate requires NPU inputs.")
        if scores_for_choice.dtype != torch.float32:
            raise ValueError("TileKernels topk_gate requires float32 scores.")

        num_experts = scores_for_choice.size(-1)
        flat_scores = scores_for_choice.reshape(-1, num_experts).contiguous()
        flat_indices = tilelang_topk_gate(flat_scores, self.top_k)
        return flat_indices.view(*scores_for_choice.shape[:-1], self.top_k)

    def _fused_gate_supported(self) -> bool:
        """Whether the fused kernel covers this layer's routing recipe."""

        return _router_uses_fused_gate(self)

    def forward(self, x_BLD, expert_bias_E=None, *, input_ids=None, image_mask=None):
        if not self._fused_gate_supported():
            return super().forward(x_BLD, expert_bias_E, input_ids=input_ids, image_mask=image_mask)

        # Compute gate in float32 to help stability of expert load balancing
        # (the reference router's autocast discipline, unchanged).
        with torch.autocast(device_type=x_BLD.device.type, dtype=torch.float32):
            logits_BLE = self.gate(x_BLD)
        if isinstance(logits_BLE, DTensor):
            logits_BLE = logits_BLE.to_local()
        if isinstance(expert_bias_E, DTensor):
            expert_bias_E = expert_bias_E.to_local()
        if isinstance(image_mask, DTensor):
            image_mask = image_mask.to_local()
        if logits_BLE.dtype != torch.float32:
            logits_BLE = logits_BLE.float()

        num_experts = logits_BLE.size(-1)
        batch_shape = logits_BLE.shape[:-1]
        logits_TE = logits_BLE.reshape(-1, num_experts).contiguous()

        bias = None if expert_bias_E is None else expert_bias_E.reshape(-1).float().contiguous()
        image_bias = None
        image_token_mask = None
        if image_mask is not None and self.bias_vl is not None:
            bias_vl = self.bias_vl.to_local() if isinstance(self.bias_vl, DTensor) else self.bias_vl
            image_bias = bias_vl.reshape(-1).float().contiguous()
            image_token_mask = image_mask.reshape(-1).contiguous()

        topk_idx_TK, topk_weights_TK, scores_TE = tilelang_moe_topk_gate(
            logits_TE,
            bias,
            image_bias,
            image_token_mask,
            self.top_k,
            self.route_scale,
        )
        top_k = self.top_k
        return (
            topk_weights_TK.view(*batch_shape, top_k),
            topk_idx_TK.view(*batch_shape, top_k),
            scores_TE.view(*logits_BLE.shape),
        )


@override(
    target=HashRouter.Config,
    exact=True,
    description="DeepSeek-V4 routing via the fused TileKernels moe_topk_gate with a topk_gate fallback",
)
def tilelang(cfg: HashRouter.Config, *, fused_moe_topk_gate: bool = True) -> TilelangHashRouter.Config:
    """Select the fused router; only ``fused_moe_topk_gate`` is configurable here."""

    return derive(cfg, TilelangHashRouter.Config, fused_moe_topk_gate=fused_moe_topk_gate)
