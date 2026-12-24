# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native MXFP8 compute recipe for the absorbed-MLA DSA decoders."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torchtitan.models.common.linear import Linear
from torchtitan.models.common.moe import GroupedExperts

from ..param_swaps import mxfp8_param_swap
from ..recipes import ParamSwapSpec

if TYPE_CHECKING:
    from torchtitan.protocols.module import Module

    from ..recipes import RecipeContext


# These are standard GEMMs or the native grouped-expert GEMM's weight owner.
# The unused pre-absorption wkv_b config, BatchedLinear, and indexer, router,
# embedding, norm and output paths retain their original precision.
_PROJECTIONS = frozenset(
    {
        "attention.wq_a",
        "attention.wq_b",
        "attention.wkv_a",
        "attention.wo",
        "feed_forward.w1",
        "feed_forward.w2",
        "feed_forward.w3",
        "moe.shared_experts.w1",
        "moe.shared_experts.w2",
        "moe.shared_experts.w3",
        "moe.routed_experts.inner_experts",
    }
)


def _is_compute_projection(config: Module.Config, fqn: str) -> bool:
    root, _, rest = fqn.partition(".")
    index, _, projection = rest.partition(".")
    return (
        root in ("layers", "mtp_layers")
        and index.isdecimal()
        and (projection in _PROJECTIONS or (root == "mtp_layers" and projection == "eh_proj"))
    )


def _mxfp8_recipe(_filters: dict, ctx: RecipeContext) -> list[ParamSwapSpec]:
    if (
        ctx.enable_sparse_attention_quantization
        or ctx.li_quantization is not None
        or (ctx.kv_norm_quantization is not None and ctx.kv_norm_quantization.format is not None)
        or ctx.enable_mxfp4_qat
    ):
        raise ValueError(f"{ctx.model_type} all_mxfp8 only quantizes the selected GEMMs.")
    if ctx.enable_fsdp_prequantize:
        raise ValueError(f"{ctx.model_type} all_mxfp8 does not support FSDP prequantization.")
    # Conversion precedes overrides in the Trainer. This particular override
    # would replace the quantized GroupedExperts config and drop its weights' wrappers.
    imports = getattr(ctx.override_config, "imports", ())
    if any(
        (entry[0] if isinstance(entry, tuple) else entry) == "torchtitan_npu.override.common.swiglu_group.asc"
        for entry in imports
    ):
        raise ValueError(f"{ctx.model_type} all_mxfp8 requires the native routed experts without swiglu_group.asc.")
    return [ParamSwapSpec(swap_config=mxfp8_param_swap(), filter=_is_compute_projection)]


UNIFIED_NPU_QUANTIZED_MODULES = (Linear.Config, GroupedExperts.Config)
DSA_RECIPE_MATRIX = {"all_mxfp8": _mxfp8_recipe}
