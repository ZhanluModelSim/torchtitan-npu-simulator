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

import logging
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING

from torchao_npu.quantization.quant_configs import (  # noqa: F401  (re-exported)
    BlockMXQuantizeConfig,
    FP8QuantizeConfig,
    HiF8QuantizeConfig,
    Int8QuantizeConfig,
    MXQuantizeConfig,
)
from torchtitan.config import derive  # noqa: F401  (re-exported)
from torchtitan.config.transform import validate_converter_compatibility
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import GroupedLinear, Linear  # noqa: F401  (re-exported for tests)

import torchtitan_npu  # noqa: F401  (apply package patches before binding model classes)
from torchtitan_npu.models.deepseek_v4_1.indexer import (
    InnerIndexer as DeepSeekV41InnerIndexer,  # noqa: F401  (re-exported)
)

from .components.deepseek_v4 import (
    _prepare_quant_lightning_indexer_inputs,  # noqa: F401  (re-exported)
)
from .configs import (
    _BERT_CONFIG_FILTERS,  # noqa: F401  (re-exported for tests)
    _DSV4_CONFIG_FILTERS,  # noqa: F401  (re-exported for tests)
    _DSV41_CONFIG_FILTERS,  # noqa: F401  (re-exported for tests)
    ModelType,
    _model_type_for_config,
)
from .configs.deepseek_v4 import (  # noqa: F401  (re-exported for tests)
    SPECIFIC_NPU_QUANTIZED_MODULES,
    UNIFIED_NPU_QUANTIZED_MODULES,
    V4FilterKeys,
)
from .filters import (  # noqa: F401
    ConfigFilterFn,
    _match_fqn_suffix,
    _override_kwargs,
    _replace_config,
    any_config_filter,
    match_config_fqn_glob,
    match_config_fqn_suffix,
)
from .param_swaps import block_fp8_param_swap, mxfp8_param_swap
from .recipes import (
    NpuAllToAllQuantizeConverter,
    NpuQuantizeConverter,
    _npu_quantized_module_cache,  # noqa: F401  (re-exported for tests)
    _recipe_converters,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from torchtitan.models.base.model import BaseModel

    from torchtitan_npu.config.configs import QuantizationExtensionConfig


def _save_block_ops_under_selective_ac(level: int) -> None:
    if level > 0:
        raise NotImplementedError("NPU selective rematerialization save policies are not supported in this upgrade")


def _log_prequantize_policy(
    model_config: Module.Config,
    converters: list[object],
    *,
    recipe: str,
    user_fqns: list[str] | None,
) -> None:
    """Report the union of all weight scopes without changing compute quantization."""
    declared: dict[str, None] = {}
    matched: set[str] = set()
    unsupported_layouts: set[str] = set()
    for converter in converters:
        if isinstance(converter, NpuQuantizeConverter) and converter.config.prequantize_fqns:
            declared.update(dict.fromkeys(converter.config.prequantize_fqns))
            matched.update(converter.matched_prequantize_fqns)
            unsupported_layouts.update(converter.unsupported_layout_patterns)

    # Plain MX, HiF8 and INT8 recipes never receive the explicit request.
    requested = user_fqns or list(declared)
    selected = [pattern for pattern in requested if pattern in matched]
    modules: set[str] = set()
    weights: set[str] = set()
    enabled = 0
    for fqn, node, _, _ in model_config.traverse(Module.Config, recurse=True):
        modules.add(fqn)
        weight = getattr(getattr(node, "_torchao_npu_config", None), "weight_config", None)
        if weight is not None:
            weights.add(fqn)
            if isinstance(weight, BlockMXQuantizeConfig) and weight.fsdp_prequantize:
                enabled += 1

    log_skipped = logger.warning if user_fqns else logger.info
    for pattern in requested:
        if pattern in matched:
            continue
        if pattern in unsupported_layouts:
            reason = "unsupported_layout"
        elif any(_match_fqn_suffix(fqn, pattern) for fqn in weights):
            reason = "unsupported_weight_config"
        elif any(_match_fqn_suffix(fqn, pattern) for fqn in modules):
            reason = "not_quantized"
        else:
            reason = "not_found"
        log_skipped("[FSDP Prequantize] skipped=%s reason=%s", pattern, reason)

    if not selected:
        logger.warning(
            "[FSDP Prequantize] %s; compute quantization unchanged",
            "no_eligible_match" if declared else "no_eligible_scope",
        )
    logger.info(
        "[FSDP Prequantize] source=%s recipe=%s configured=%s enabled_nodes=%d skipped_patterns=%d",
        "user" if user_fqns else "default",
        recipe,
        selected,
        enabled,
        len(requested) - len(selected),
    )


def apply_quantization_converter(
    model_config: BaseModel.Config | None,
    quantization_config: QuantizationExtensionConfig,
    *,
    override_config=None,
) -> BaseModel.Config:
    """Apply the selected TorchAO-NPU recipe to an existing BF16 model config."""

    if model_config is None:
        raise ValueError("TorchAO-NPU quantization requires model to be configured")
    # Recipe-independent, so it is installed here rather than in
    # _hif8_param_swap: these are block ops, not quantized ops, and MXFP8 wants
    # them saved just as much as HiF8 does. Off by default -- at level 0
    # nothing is patched and the partition is the one we ship today.
    _save_block_ops_under_selective_ac(quantization_config.save_block_ops_level)
    if not quantization_config.enable_quantized_training:
        logger.info("enable_quantized_training=False; skipping TorchAO-NPU quantization")
        return model_config
    quantization_config.validate()

    model_type = _model_type_for_config(model_config)
    converter_configs = _recipe_converters(
        quantization_config.recipe,
        model_type=model_type,
        enable_sparse_attention_quantization=quantization_config.enable_sparse_attention_quantization,
        enable_mxfp4_qat=quantization_config.enable_mxfp4_qat,
        dst_type_max=quantization_config.dst_type_max,
        enable_fsdp_prequantize=quantization_config.enable_fsdp_prequantize,
        fsdp_prequantize_dtype=quantization_config.fsdp_prequantize_dtype,
        li_quantization=quantization_config.li_quantization,
        kv_norm_quantization=quantization_config.kv_norm_quantization,
        fsdp_prequantize_fqns=quantization_config.fsdp_prequantize_fqns,
        enable_hif8_save_quant_codes=quantization_config.enable_hif8_save_quant_codes,
        model_config=model_config,
        override_config=override_config,
    )
    if quantization_config.all_to_all_quant_format == "mxfp8":
        # MXFP8 communication specializes both token exchange and MoonEP weight prefetch.
        converter_configs = [
            *converter_configs,
            NpuAllToAllQuantizeConverter.Config(
                override_config=override_config,
            ),
        ]
    validate_converter_compatibility(list(converter_configs))

    built_converters: list[object] = []
    for converter_config in converter_configs:
        converter = converter_config.build()
        built_converters.append(converter)
        model_config = converter.convert(model_config)

    # TrainerEx converts before applying overrides. DeepEP and MoonEP share a dispatcher
    # config at this point, so require the CANN DeepEP backend explicitly.
    if (
        model_type is ModelType.V4_1
        and quantization_config.recipe == "all_block_fp8"
        and quantization_config.skip_w2_gemm_replay
        and _override_kwargs(override_config, "torchtitan_npu.override.common.token_dispatcher.asc_deepep") is not None
    ):
        from torchtitan.models.common.moe.token_dispatcher import DeepEPTokenDispatcher

        for layer in getattr(model_config, "layers", ()):
            moe = layer.feed_forward
            routed = getattr(moe, "routed_experts", None)
            dispatcher = getattr(routed, "token_dispatcher", None)
            if not isinstance(dispatcher, DeepEPTokenDispatcher.Config):
                continue
            for name in ("routed_experts", "shared_experts"):
                # Post-W2 weighting and output postprocessing read the routed output during replay.
                if name == "routed_experts" and (
                    not getattr(dispatcher, "absorb_router_scores", False)
                    or getattr(routed, "output_postprocess", None) is not None
                ):
                    continue
                w2 = getattr(getattr(moe, name, None), "w2", None)
                if w2 is None or getattr(w2, "bias", False):
                    continue
                swap = getattr(w2, "_torchao_npu_config", None)
                if swap is None or not isinstance(swap.weight_config, BlockMXQuantizeConfig):
                    continue

                # Preserve the resolved FSDP policy without changing W13 or attention sharing this config.
                w2_swap = copy(swap)
                w2_swap.weight_config = replace(
                    swap.weight_config, forward_only_region=f"feed_forward.{name}.w2.projection"
                )
                w2._torchao_npu_config = w2_swap

    if quantization_config.enable_fsdp_prequantize:
        _log_prequantize_policy(
            model_config,
            built_converters,
            recipe=quantization_config.recipe,
            user_fqns=quantization_config.fsdp_prequantize_fqns,
        )

    logger.info(
        "Applied TorchAO-NPU recipe=%s, sparse_attention_quantization=%s, mxfp4_qat=%s, "
        "li_quantization=%s, kv_norm_quantization=%s, kv_norm_block_size=%s, "
        "dst_type_max=%s, enable_fsdp_prequantize=%s, fsdp_prequantize_dtype=%s",
        quantization_config.recipe,
        quantization_config.enable_sparse_attention_quantization,
        quantization_config.enable_mxfp4_qat,
        quantization_config.li_quantization,
        quantization_config.kv_norm_quantization.format,
        quantization_config.kv_norm_quantization.block_size,
        quantization_config.dst_type_max,
        quantization_config.enable_fsdp_prequantize,
        quantization_config.fsdp_prequantize_dtype,
    )
    return model_config


__all__ = [
    "ConfigFilterFn",
    "NpuQuantizeConverter",
    "any_config_filter",
    "apply_quantization_converter",
    "block_fp8_param_swap",
    "match_config_fqn_glob",
    "match_config_fqn_suffix",
    "mxfp8_param_swap",
]
