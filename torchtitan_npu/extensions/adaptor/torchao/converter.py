# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchAO-NPU converter integration hosted by ``torchtitan-npu`` (facade).

This module is the public entry (``apply_quantization_converter``) and a thin
facade re-exporting the split-out implementation (converter classes, the generic
recipe template, the config registry, family configs).  It is loaded lazily by
the quantized-training / quantized-export paths only.

NOTE: the large re-export block below is a deliberate compatibility surface --
existing callers and CPU tests read these symbols off the ``converter`` module
(which used to be a single monolithic file).  Keep it stable or update those
consumers in the same change.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from torchao_npu.quantization.quant_configs import (  # noqa: F401  (re-exported)
    BlockMXQuantizeConfig,
    FP8QuantizeConfig,
    HiF8QuantizeConfig,
    MXQuantizeConfig,
)
from torchtitan.config import derive  # noqa: F401  (re-exported)
from torchtitan.models.common.linear import Linear  # noqa: F401  (re-exported for tests)
from torchtitan.models.common.moe import GroupedExperts  # noqa: F401  (re-exported for tests)
from torchtitan.models.utils import validate_converter_order
from torchtitan.protocols.module import Module  # noqa: F401  (re-exported for tests)
from torchtitan.tools.logging import logger

import torchtitan_npu  # noqa: F401  (apply moe/GroupedExperts patch before we bind it below)
from torchtitan_npu.models.deepseek_v4_1.indexer import (
    InnerIndexer as DeepSeekV41InnerIndexer,  # noqa: F401  (re-exported)
)
from torchtitan_npu.override.common.swiglu_group.ascendc import AscGroupedExperts  # noqa: F401  (re-exported)

from .components.deepseek_v4 import _prepare_quant_lightning_indexer_inputs  # noqa: F401  (re-exported)
from .configs import (
    _DSV4_CONFIG_FILTERS,  # noqa: F401  (re-exported for tests)
    _DSV41_CONFIG_FILTERS,  # noqa: F401  (re-exported for tests)
    _QWEN35_CONFIG_FILTERS,  # noqa: F401  (re-exported for tests)
    ModelType,  # noqa: F401  (re-exported for tests)
    _model_type_for_spec,
)
from .configs.deepseek_v4 import (  # noqa: F401  (re-exported for tests)
    SPECIFIC_NPU_QUANTIZED_MODULES,
    UNIFIED_NPU_QUANTIZED_MODULES,
    NpuQuantizedAscGroupedExpertsModule,
    V4FilterKeys,
)
from .filters import (  # noqa: F401
    ConfigFilterFn,
    _match_fqn_suffix,
    _override_kwargs,
    _replace_config,
    any_config_filter,
    match_config_fqn_suffix,
)
from .param_swaps import _patch_selective_ac_save_ops, block_fp8_param_swap, mxfp8_param_swap
from .recipes import (
    NpuAllToAllQuantizeConverter,
    NpuQuantizeConverter,
    _npu_quantized_module_cache,  # noqa: F401  (re-exported for tests)
    _recipe_converters,
)

if TYPE_CHECKING:
    from torchtitan.components.quantization import QuantizationConverter
    from torchtitan.protocols.model_spec import ModelSpec

    from torchtitan_npu.config.configs import QuantizationExtensionConfig


_AC_BLOCK_OPS_PATCHED = [False]


# extension.quantization.save-block-ops-level levels -> the transformer-block ops
# added to the selective-AC save list, grouped by the module they belong to
# and ordered best first.
_BLOCK_SAVE_OPS = (
    # 1: MoE routing
    (1, "npu.npu_moe_token_permute.default"),
    (1, "torchtitan_npu.npu_moe_re_routing.default"),
    (1, "torchtitan_npu.npu_moe_token_unpermute.default"),
    # 2: attention
    (2, "cann_ops_transformer.sparse_flash_mla.default"),
    (2, "cann_ops_transformer.lightning_indexer.default"),
    # 3: mHC
    (3, "cann_ops_transformer.mhc_pre_sinkhorn.default"),
    (3, "cann_ops_transformer.mhc_post.default"),
    (3, "npu.npu_mhc_sinkhorn.default"),
)


def _save_block_ops_under_selective_ac(level: int) -> None:
    """extension.quantization.save-block-ops-level: keep the attention / mHC /
    MoE-routing results across the selective-AC boundary instead of
    re-deriving them in the backward.

    torchtitan's ``_get_default_save_ops()`` doesn't know about custom NPU
    ops, so the min-cut partitioner always recomputes them. ``_BLOCK_SAVE_OPS``
    orders them best-first by profiled win, an upper bound rather than a
    guarantee -- a recomputed kernel off the critical path may already be
    overlapped.

    NOT bit-exact (forward and recompute don't compile to the same fused
    kernel), so this needs a loss A/B before being trusted.

    Resolution is deferred to call time (inside the returned closure, not
    at patch time) because some ops register only once model modules have
    imported ``cann_ops_transformer``.
    """
    if level <= 0:
        return
    wanted = tuple(path for lvl, path in _BLOCK_SAVE_OPS if lvl <= level)
    _patch_selective_ac_save_ops(_AC_BLOCK_OPS_PATCHED, wanted, f"save_block_ops_level={level}")


def _check_recipe_fqn_coverage(
    built_converters: list[object],
    recipe_fqns: tuple[str, ...],
) -> None:
    """Fail fast when a user ``w4a8_fqns``/``w8a8_fqns`` pattern selected nothing.

    These lists are a per-weight promise, unlike the recipe-default scopes, so a
    pattern that matches no real config-tree node is a typo or stale name. The
    converter's ``require_match`` only proves the *union* matched, which hides
    one broken pattern next to a working one.
    """
    if not recipe_fqns:
        return
    matched: set[str] = set()
    for converter in built_converters:
        matched |= getattr(converter, "matched_quantized_fqns", set())
    unmatched = [pattern for pattern in recipe_fqns if not any(_match_fqn_suffix(fqn, pattern) for fqn in matched)]
    if unmatched:
        raise ValueError(
            f"w4a8_fqns/w8a8_fqns patterns matched no quantized projection: {unmatched}. "
            f"Check the spelling against the model's dense projection FQNs "
            f"(matched projections: {sorted(matched)[:8]}{'...' if len(matched) > 8 else ''})."
        )


def _check_prequantize_policy(
    converters: list[object],
    prequantize_fqns: tuple[str, ...],
    *,
    strict: bool,
) -> None:
    """Validate whitelist coverage after conversion.

    ``strict`` distinguishes the two whitelist sources. A *user-provided*
    whitelist is a promise that every pattern exists, so a pattern matching no
    pre-quantizing node is a typo or stale name and must fail fast. The
    *recipe default* whitelist enumerates the full projection set including
    optional modules, so a zero-match default entry is a legitimate absent module
    and only logs.
    """
    if not prequantize_fqns:
        return
    matched: set[str] = set()
    for converter in converters:
        matched |= getattr(converter, "matched_prequantize_fqns", set())
    unmatched = [pattern for pattern in prequantize_fqns if pattern not in matched]
    if not unmatched:
        return
    if not strict:
        logger.info(
            "fsdp_prequantize default whitelist entries not present in this model, skipped: %s",
            unmatched,
        )
        return
    raise ValueError(
        f"fsdp_prequantize_fqns patterns matched no quantized weight: {unmatched}. "
        f"Check the spelling against the model's quantized projections "
        f"(all patterns: {list(prequantize_fqns)})."
    )


def _validate_fsdp_prequantize_policy(
    *,
    converter_configs: list[QuantizationConverter.Config],
    built_converters: list[object],
    enable_fsdp_prequantize: bool,
    recipe: str,
    strict: bool,
) -> None:
    """Validate the fsdp-prequantize config against what was actually quantized.

    1. Union the prequantize whitelist patterns declared by every converter config.
    2. Fail fast if prequantize is enabled but the recipe pre-quantizes no scope.
    3. Verify every declared pattern matched a real node (via
       :func:`_check_prequantize_policy`): fail-fast for a user whitelist, log-only
       for the recipe-default whitelist.
    """
    effective_fqns = tuple(
        dict.fromkeys(
            fqn
            for converter_config in converter_configs
            for fqn in (getattr(converter_config, "prequantize_fqns", None) or ())
        )
    )
    if enable_fsdp_prequantize and not effective_fqns:
        raise ValueError(
            f"enable_fsdp_prequantize=True but recipe {recipe!r} pre-quantizes no "
            "weight scope; use all_block_fp8, "
            "W4A8_MXFP/W8A8_MXFP8/W4A8_W8A8_MIX (Qwen3.5 dense weights only), "
            "or mix (routed experts only), "
            "or disable enable_fsdp_prequantize."
        )
    _check_prequantize_policy(built_converters, effective_fqns, strict=strict)


def apply_quantization_converter(
    model_spec: ModelSpec | None,
    quantization_config: QuantizationExtensionConfig,
    *,
    model_compile_enabled: bool,
    override_config=None,
) -> ModelSpec:
    """Apply the selected TorchAO-NPU recipe to an existing BF16 model spec."""

    if model_spec is None:
        raise ValueError("TorchAO-NPU quantization requires model_spec to be configured")
    if quantization_config.enable_quantized_training or quantization_config.all_to_all_quant_format is not None:
        quantization_config.validate()
    # Recipe-independent, so it is installed here rather than in
    # _hif8_param_swap: these are block ops, not quantized ops, and MXFP8 wants
    # them saved just as much as HiF8 does. Off by default at level 0.
    # Both DeepEP payload formats use the upstream default dispatch save entry.
    _save_block_ops_under_selective_ac(quantization_config.save_block_ops_level)
    if not quantization_config.enable_quantized_training:
        logger.info("enable_quantized_training=False; skipping TorchAO-NPU quantization")
        return model_spec

    model_config = model_spec.model
    model_type = _model_type_for_spec(model_spec)
    converter_configs = _recipe_converters(
        quantization_config.recipe,
        model_type=model_type,
        enable_sparse_attention_quantization=quantization_config.enable_sparse_attention_quantization,
        enable_mxfp4_qat=quantization_config.enable_mxfp4_qat,
        dst_type_max=quantization_config.dst_type_max,
        enable_fsdp_prequantize=quantization_config.enable_fsdp_prequantize,
        fsdp_prequantize_dtype=quantization_config.fsdp_prequantize_dtype,
        model_compile_enabled=model_compile_enabled,
        li_quantization=quantization_config.li_quantization,
        kv_norm_quantization=quantization_config.kv_norm_quantization,
        fsdp_prequantize_fqns=quantization_config.fsdp_prequantize_fqns,
        enable_save_quant_codes=quantization_config.enable_save_quant_codes,
        hif8_scale_interval=quantization_config.hif8_scale_interval,
        hif8_amax_history_len=quantization_config.hif8_amax_history_len,
        w4a8_fqns=quantization_config.w4a8_fqns,
        w8a8_fqns=quantization_config.w8a8_fqns,
        model_config=model_config,
        override_config=override_config,
    )
    if quantization_config.all_to_all_quant_format == "mxfp8":
        # The startup config selects the dispatcher before Trainer applies overrides.
        use_moonep = (
            _override_kwargs(override_config, "torchtitan_npu.override.common.token_dispatcher.asc_moonep") is not None
        )
        converter_configs.append(
            NpuAllToAllQuantizeConverter.Config(model_compile_enabled=model_compile_enabled, use_moonep=use_moonep)
        )
    validate_converter_order(converter_configs)

    built_converters: list[object] = []
    for converter_config in converter_configs:
        converter = converter_config.build()
        built_converters.append(converter)
        model_config = converter.convert(model_config)

    if quantization_config.recipe == "W4A8_W8A8_MIX":
        _check_recipe_fqn_coverage(
            built_converters,
            tuple(quantization_config.w4a8_fqns or ()) + tuple(quantization_config.w8a8_fqns or ()),
        )

    # Aggregate the per-node whitelist decisions. Only patterns actually handed
    # to a pre-quantizing scope participate (e.g. "mix" runs dense as plain MX,
    # so dense patterns are not passed there and must not be reported as
    # unmatched). Zero-match handling is source-dependent: user whitelists fail
    # fast on typos, the recipe default tolerates absent optional modules.
    # Shard-alignment validation depends on the runtime FSDP sharding and is
    # left to the fail-fast guard in the wrapper tensor.
    _validate_fsdp_prequantize_policy(
        converter_configs=converter_configs,
        built_converters=built_converters,
        enable_fsdp_prequantize=quantization_config.enable_fsdp_prequantize,
        recipe=quantization_config.recipe,
        strict=quantization_config.fsdp_prequantize_fqns is not None,
    )
    logger.info(
        "Applied TorchAO-NPU quantization summary: %s",
        {
            "compute_quantization": quantization_config.enable_quantized_training,
            "recipe": quantization_config.recipe,
            "sparse_attention_quantization": quantization_config.enable_sparse_attention_quantization,
            "mxfp4_qat": quantization_config.enable_mxfp4_qat,
            "li_quantization": quantization_config.li_quantization,
            "kv_norm_format": quantization_config.kv_norm_quantization.format,
            "kv_norm_block_size": quantization_config.kv_norm_quantization.block_size,
            "dst_type_max": quantization_config.dst_type_max,
            "enable_fsdp_prequantize": quantization_config.enable_fsdp_prequantize,
            "fsdp_prequantize_dtype": quantization_config.fsdp_prequantize_dtype,
            "all_to_all_quant_format": quantization_config.all_to_all_quant_format,
            "w4a8_fqns": quantization_config.w4a8_fqns,
            "w8a8_fqns": quantization_config.w8a8_fqns,
        },
    )
    return replace(model_spec, model=model_config)


__all__ = [
    "ConfigFilterFn",
    "NpuAllToAllQuantizeConverter",
    "NpuQuantizeConverter",
    "NpuQuantizedAscGroupedExpertsModule",
    "any_config_filter",
    "apply_quantization_converter",
    "block_fp8_param_swap",
    "match_config_fqn_suffix",
    "mxfp8_param_swap",
]
