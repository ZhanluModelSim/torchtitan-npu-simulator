# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
MegaMoE overrides: ASC fuses routed and shared experts, HMC replaces routed experts only.

The expert weights keep the stock Torchtitan storage and checkpoint layout, so
initialization, expert/FSDP sharding and checkpoints are unchanged: ``w13`` is
stored as ``(..., 2, F, D)`` and ``w2`` as ``(..., D, F)`` for the routed
experts (``GroupedLinear``), and as ``(2, F, D)`` / ``(D, F)`` for the shared
experts (``Linear``).
"""

from __future__ import annotations

__all__ = [
    "MegaMoE",
    "MegaMoECompute",
    "MegaMoeRoutedExperts",
    "asc",
    "destroy_mega_moe_context",
    "hmc",
    "init_mega_moe_context",
]

from typing import Literal

from torchtitan.config import derive, override
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import MoE, RoutedExperts

from torchtitan_npu.models.common.activation import LimitedSwiGLU

from ._asc import (
    MegaMoE,
    MegaMoECompute,
    _compute_sharding_config,  # noqa: F401 - shared with the torchao adaptor
    _local,  # noqa: F401 - shared with the torchao adaptor
    _swiglu_limit,  # noqa: F401 - shared with the torchao adaptor
    _validate_mega_moe_capacity,
    _validate_shared_sharding_consistency,  # noqa: F401 - shared with the torchao adaptor
    _validate_stock_expert_projections,  # noqa: F401 - shared with the torchao adaptor
    build_compute_config,
    destroy_mega_moe_context,
    init_mega_moe_context,
)
from ._hmc import MegaMoeRoutedExperts


@override(
    target=MoE.Config,
    description="Fused MegaMoE routed+shared experts (torchtitan_npu::npu_mega_moe); requires num_max_tokens_per_rank",
)
def asc(cfg: MoE.Config, num_max_tokens_per_rank: int) -> MegaMoE.Config:
    """Replace the MoE expert computation with the fused MegaMoE implementation."""
    _validate_mega_moe_capacity(num_max_tokens_per_rank)
    return derive(
        cfg,
        MegaMoE.Config,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        expert_compute=build_compute_config(cfg),
    )


@override(
    target=RoutedExperts.Config,
    exact=True,
    fqns=["*.feed_forward.routed_experts"],
    description="Fuse routed experts with HyperMulticore MegaMoE.",
)
def hmc(
    cfg: RoutedExperts.Config,
    *,
    precision: Literal["bf16", "block_fp8"] = "bf16",
    use_fx: bool = False,
    forward_dispatch_dtype: Literal["bf16", "mxfp8"] = "bf16",
    token_reduction: Literal["default", "expert_order_fp32"] | None = None,
) -> MegaMoeRoutedExperts.Config:
    if precision not in ("bf16", "block_fp8"):
        raise ValueError(f"Unsupported MegaMoE precision: {precision!r}")
    if (forward_dispatch_dtype != "bf16" or token_reduction is not None) and not (use_fx and precision == "block_fp8"):
        raise ValueError("MegaMoE dispatch and reduction options require Block FP8 with use_fx=True")
    if not isinstance(cfg.activation_fn, LimitedSwiGLU.Config) or not getattr(
        cfg.token_dispatcher, "absorb_router_scores", False
    ):
        raise ValueError("MegaMoE requires clamped SwiGLU with pre-W2 router scores")
    if cfg.output_postprocess is not None or any(type(proj) is not GroupedLinear.Config for proj in (cfg.w13, cfg.w2)):
        raise ValueError("MegaMoE requires plain grouped linears and no expert output postprocessing")
    return derive(
        cfg,
        MegaMoeRoutedExperts.Config,
        precision=precision,
        use_fx=use_fx,
        forward_dispatch_dtype=forward_dispatch_dtype,
        token_reduction=token_reduction,
        top_k=cfg.token_dispatcher.top_k,
        swiglu_limit=cfg.activation_fn.swiglu_limit,
    )
