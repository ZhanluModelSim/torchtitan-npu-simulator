# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.5-specific TorchAO-NPU recipe declarations."""

from __future__ import annotations

from torchtitan.models.common.linear import Linear

from ..filters import match_config_fqn_suffix
from ..param_swaps import block_fp8_param_swap
from ..recipes import FilterSpec, ParamSwapSpec, RecipeContext


class Qwen35FilterKeys:
    DENSE_MODEL = "dense_model"


# The mixed recipe defaults to W4A8 for dense FFN projections and W8A8
# for attention and DeltaNet projections. DeltaNet gates stay BF16 by default.
QWEN35_MIX_W4A8_FQNS = (
    ".feed_forward.w1",
    ".feed_forward.w2",
    ".feed_forward.w3",
)

QWEN35_MIX_W8A8_FQNS = (
    ".attention.wq",
    ".attention.wk",
    ".attention.wv",
    ".attention.wo",
    ".delta_net.in_proj_q",
    ".delta_net.in_proj_k",
    ".delta_net.in_proj_v",
    ".delta_net.in_proj_z",
    ".delta_net.out_proj",
)

# Keep DeltaNet gates in BF16: their narrow FSDP shards do not support Block FP8 prequantization.
_DENSE_MODEL_PROJECTIONS = (*QWEN35_MIX_W8A8_FQNS, *QWEN35_MIX_W4A8_FQNS)

QWEN35_FILTER_SPECS: dict[str, FilterSpec] = {
    Qwen35FilterKeys.DENSE_MODEL: {"suffixes": _DENSE_MODEL_PROJECTIONS},
}

QWEN35_PREQUANTIZE_DEFAULT_FQNS: dict[str, tuple[str, ...]] = {
    Qwen35FilterKeys.DENSE_MODEL: _DENSE_MODEL_PROJECTIONS,
}

UNIFIED_NPU_QUANTIZED_MODULES = (Linear.Config,)
SPECIFIC_NPU_QUANTIZED_MODULES: dict[type, type] = {}


def _dense_param_swap(
    fqns: tuple[str, ...],
    ctx: RecipeContext,
    *,
    enable_mxfp4_qat: bool,
) -> ParamSwapSpec:
    """Dense-model spec whose quantize filter and prequantize whitelist are ``fqns``.

    Both come from the same tuple so, when FSDP prequantize is enabled, a weight
    can never be quantized without also taking the FP8 FSDP-prequantize path
    (or vice versa). Carrying the whitelist on the spec, rather than a fixed
    scope, lets ``W4A8_W8A8_MIX`` follow a CLI ``w4a8-fqns`` / ``w8a8-fqns``
    override.
    """
    return ParamSwapSpec(
        swap_config=block_fp8_param_swap(
            enable_mxfp4_qat=enable_mxfp4_qat,
            dst_type_max=ctx.dst_type_max,
            enable_fsdp_prequantize=ctx.enable_fsdp_prequantize,
            fsdp_prequantize_dtype="fp8",
        ),
        filter=match_config_fqn_suffix(*fqns),
        prequantize_fqns=fqns,
    )


def _w4a8_mxfp_dense_model(filters: dict, ctx: RecipeContext) -> ParamSwapSpec:
    return ParamSwapSpec(
        swap_config=block_fp8_param_swap(
            enable_mxfp4_qat=True,
            dst_type_max=ctx.dst_type_max,
            enable_fsdp_prequantize=ctx.enable_fsdp_prequantize,
            fsdp_prequantize_dtype="fp8",
        ),
        filter=filters[Qwen35FilterKeys.DENSE_MODEL],
        scope=Qwen35FilterKeys.DENSE_MODEL,
    )


def _w8a8_mxfp8_dense_model(filters: dict, ctx: RecipeContext) -> ParamSwapSpec:
    return ParamSwapSpec(
        swap_config=block_fp8_param_swap(
            enable_fsdp_prequantize=ctx.enable_fsdp_prequantize,
            fsdp_prequantize_dtype="fp8",
        ),
        filter=filters[Qwen35FilterKeys.DENSE_MODEL],
        scope=Qwen35FilterKeys.DENSE_MODEL,
    )


def _normalized_pattern(pattern: str) -> str:
    return pattern.strip().lstrip(".")


def _patterns_overlap(left: str, right: str) -> bool:
    """Whether two dotted-suffix patterns can select the same config-tree FQN."""
    return left == right or left.endswith(f".{right}") or right.endswith(f".{left}")


def _validate_mixed_dense_fqns(
    w4a8_fqns: tuple[str, ...],
    w8a8_fqns: tuple[str, ...],
) -> None:
    """Fail fast on mixed-recipe selections that cannot be applied unambiguously.

    The two buckets are applied by two converters in order, and a node already
    quantized by the first converter is skipped by the second (idempotent
    replacement). An overlapping pattern would therefore be silently claimed by
    W4A8, so it is rejected instead. Empty buckets are skipped by the builder;
    both-empty is a no-op recipe and is rejected here.
    """
    if not w4a8_fqns and not w8a8_fqns:
        raise ValueError(
            "recipe 'W4A8_W8A8_MIX' selects no weights: w4a8_fqns and w8a8_fqns are both empty. "
            "Leave one unset to use its recipe default, or list at least one FQN pattern."
        )
    for name, patterns in (("w4a8_fqns", w4a8_fqns), ("w8a8_fqns", w8a8_fqns)):
        if not all(patterns):
            raise ValueError(f"{name} contains an empty pattern; list dotted config-tree FQN suffixes only.")
        if any(pattern[0].isspace() for pattern in patterns):
            raise ValueError(f"{name} contains whitespace after a leading dot; remove it from the FQN suffix.")
    conflicts = [
        (w4a8_pattern, w8a8_pattern)
        for w4a8_pattern in w4a8_fqns
        for w8a8_pattern in w8a8_fqns
        if _patterns_overlap(w4a8_pattern, w8a8_pattern)
    ]
    if conflicts:
        raise ValueError(
            "recipe 'W4A8_W8A8_MIX' has overlapping w4a8_fqns/w8a8_fqns patterns: "
            f"{conflicts}. A weight can be either W4A8 or W8A8, never both; "
            "use disjoint suffixes, e.g. put 'layers.0.feed_forward.w1' in one list "
            "and 'layers.0.feed_forward.w2' in the other. To put every projection in "
            "one bucket, pass an explicit empty list for the other (e.g. w8a8_fqns=[])."
        )


def _mixed_w4a8_w8a8_dense_model(ctx: RecipeContext) -> list[ParamSwapSpec]:
    """One W4A8 entry (MXFP4 fake quant) + one W8A8 entry (plain Block FP8).

    ``None`` selects the recipe default for that bucket
    (``QWEN35_MIX_W4A8_FQNS`` / ``QWEN35_MIX_W8A8_FQNS``); an explicit list
    replaces it, so a layer matched by neither bucket stays BF16. Each bucket
    also prequantizes exactly its own resolved fqns.
    """
    w4a8_patterns = QWEN35_MIX_W4A8_FQNS if ctx.w4a8_fqns is None else ctx.w4a8_fqns
    w8a8_patterns = QWEN35_MIX_W8A8_FQNS if ctx.w8a8_fqns is None else ctx.w8a8_fqns
    w4a8_fqns = tuple(_normalized_pattern(pattern) for pattern in w4a8_patterns)
    w8a8_fqns = tuple(_normalized_pattern(pattern) for pattern in w8a8_patterns)
    _validate_mixed_dense_fqns(w4a8_fqns, w8a8_fqns)

    specs: list[ParamSwapSpec] = []
    if w4a8_fqns:
        specs.append(_dense_param_swap(w4a8_fqns, ctx, enable_mxfp4_qat=True))
    if w8a8_fqns:
        specs.append(_dense_param_swap(w8a8_fqns, ctx, enable_mxfp4_qat=False))
    return specs


QWEN35_RECIPE_MATRIX = {
    "W4A8_MXFP": lambda filters, ctx: [_w4a8_mxfp_dense_model(filters, ctx)],
    "W8A8_MXFP8": lambda filters, ctx: [_w8a8_mxfp8_dense_model(filters, ctx)],
    "W4A8_W8A8_MIX": lambda _filters, ctx: _mixed_w4a8_w8a8_dense_model(ctx),
}
