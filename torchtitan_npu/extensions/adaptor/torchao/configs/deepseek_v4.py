# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4 recipe matrix + filter specs + quantized-module config.

Hosts V4's ``UNIFIED_NPU_QUANTIZED_MODULES`` /``SPECIFIC_NPU_QUANTIZED_MODULES``
and the DeepSeek-family shared config-node types
and routed-expert row builder.  V4.1 re-declares its own copies in
:mod:`.deepseek_v4_1` so a V4.1-only divergence is a local edit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

import tyro
from torchao.quantization.quant_api import quantize_
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.moe import GroupedExperts

from torchtitan_npu.models.deepseek_v4.compressor import InnerIndexer as DeepSeekV4InnerIndexer
from torchtitan_npu.override.common.swiglu_group.ascendc import AscGroupedExperts, _ensure_cann_ops_loaded
from torchtitan_npu.patches.torchtitan.models.common.linear import BatchedLinear

from ..filters import any_config_filter
from ..param_swaps import _hif8_param_swap, block_fp8_param_swap, mxfp8_param_swap
from ..recipes import FilterSpec, ParamSwapSpec, RecipeContext

if TYPE_CHECKING:
    from torchao.core.config import AOBaseConfig


class NpuQuantizedAscGroupedExpertsModule(AscGroupedExperts):
    """Parameter-quantized routed experts with the AscGroupedExperts forward."""

    @dataclass(kw_only=True, slots=True)
    class Config(AscGroupedExperts.Config):
        _torchao_npu_config: Annotated[AOBaseConfig | None, tyro.conf.Suppress] = None

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        if config._torchao_npu_config is None:
            raise ValueError(f"{type(self).__name__}.Config requires _torchao_npu_config")
        _ensure_cann_ops_loaded()
        quantize_(
            self,
            config._torchao_npu_config,
            filter_fn=lambda candidate, _fqn: candidate is self,
        )


# Per-model "config-node type -> dedicated quantized module class" overrides the
# generic class factory.  Empty for models without a specialized expert path.
SPECIFIC_NPU_QUANTIZED_MODULES: dict[type, type] = {
    GroupedExperts.Config: NpuQuantizedAscGroupedExpertsModule,
    AscGroupedExperts.Config: NpuQuantizedAscGroupedExpertsModule,
}

# Per-model config-node types that may be param-swapped, and those to skip.
UNIFIED_NPU_QUANTIZED_MODULES = (
    Linear.Config,
    BatchedLinear.Config,
    GroupedExperts.Config,
    DeepSeekV4InnerIndexer.Config,
)

# The MTP block (``mtp_layers.N``) owns two dense projections, ``e_proj`` and
# ``h_proj``, that the suffixes below miss; its attention / shared experts are
# already covered by those suffixes, so only these two are MTP-specific.
_MTP_PROJECTIONS = (".e_proj", ".h_proj")

_DENSE = (
    ".attention.wq_a",
    ".attention.wq_b",
    ".attention.wkv",
    ".attention.wo_a",
    ".attention.wo_b",
    ".attention.indexer.wq_b",
    ".moe.shared_experts.w1",
    ".moe.shared_experts.w2",
    ".moe.shared_experts.w3",
    *_MTP_PROJECTIONS,
)
_ROUTED = (".moe.routed_experts.inner_experts",)


class V4FilterKeys:
    """Canonical DeepSeek-V4 filter names (avoid hand-written string keys)."""

    DENSE = "dense"
    ROUTED_EXPERT = "routed_expert"
    LIGHTNING_INDEXER = "lightning_indexer"
    LIGHTNING_INDEXER_METADATA = "lightning_indexer_metadata"


V4_FILTER_SPECS: dict[str, FilterSpec] = {
    V4FilterKeys.DENSE: {"suffixes": _DENSE},
    V4FilterKeys.ROUTED_EXPERT: {"suffixes": _ROUTED},
    V4FilterKeys.LIGHTNING_INDEXER: {"suffixes": (".attention.indexer.inner_indexer",)},
}

V4_PREQUANTIZE_DEFAULT_FQNS: dict[str, tuple[str, ...]] = {
    V4FilterKeys.DENSE: _DENSE,
    V4FilterKeys.ROUTED_EXPERT: _ROUTED,
}


def _routed_expert_block_fp8(filters: dict, ctx: RecipeContext) -> ParamSwapSpec:
    return ParamSwapSpec(
        swap_config=block_fp8_param_swap(
            enable_mxfp4_qat=ctx.enable_mxfp4_qat,
            dst_type_max=ctx.dst_type_max,
            enable_fsdp_prequantize=ctx.enable_fsdp_prequantize,
            fsdp_prequantize_dtype=ctx.fsdp_prequantize_dtype,
        ),
        filter=filters[V4FilterKeys.ROUTED_EXPERT],
        scope=V4FilterKeys.ROUTED_EXPERT,
    )


DEEPSEEK_V4_RECIPE_MATRIX = {
    "all_mxfp8": lambda filters, ctx: [
        ParamSwapSpec(
            swap_config=mxfp8_param_swap(),
            filter=any_config_filter(filters[V4FilterKeys.DENSE], filters[V4FilterKeys.ROUTED_EXPERT]),
        ),
    ],
    "all_hif8": lambda filters, ctx: [
        ParamSwapSpec(
            swap_config=_hif8_param_swap(
                ctx.enable_save_quant_codes,
                ctx.hif8_scale_interval,
                ctx.hif8_amax_history_len,
            ),
            filter=any_config_filter(filters[V4FilterKeys.DENSE], filters[V4FilterKeys.ROUTED_EXPERT]),
        ),
    ],
    "mix": lambda filters, ctx: [
        ParamSwapSpec(swap_config=mxfp8_param_swap(), filter=filters[V4FilterKeys.DENSE], scope=V4FilterKeys.DENSE),
        _routed_expert_block_fp8(filters, ctx),
    ],
    "all_block_fp8": lambda filters, ctx: [
        ParamSwapSpec(
            swap_config=block_fp8_param_swap(
                enable_fsdp_prequantize=ctx.enable_fsdp_prequantize,
                fsdp_prequantize_dtype="fp8",
            ),
            filter=filters[V4FilterKeys.DENSE],
            scope=V4FilterKeys.DENSE,
        ),
        _routed_expert_block_fp8(filters, ctx),
    ],
}
