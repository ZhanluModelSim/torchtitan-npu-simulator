# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""BERT FFN-only W8A8 integer QAT declarations."""

from torchao_npu.configs import ParamSwapConfig
from torchao_npu.quantization.filters import is_weight_parameter
from torchao_npu.quantization.quant_configs import Int8QuantizeConfig
from torchtitan.models.common.linear import Linear

from ..recipes import ParamSwapSpec, RecipeContext


class BertFilterKeys:
    FFN = "ffn"


# The layer wildcard is one dotted path component. Keeping the complete path
# avoids matching the self-attention output projection, which also ends in
# ``output.dense``.
_FFN = (
    ".bert.encoder.layer.*.intermediate.dense",
    ".bert.encoder.layer.*.output.dense",
)


BERT_PREQUANTIZE_DEFAULT_FQNS: dict[str, tuple[str, ...]] = {}
UNIFIED_NPU_QUANTIZED_MODULES = (Linear.Config,)
SPECIFIC_NPU_QUANTIZED_MODULES: dict[type, type] = {}


def _w8a8_int_ffn(filters: dict, ctx: RecipeContext) -> ParamSwapSpec:
    del ctx
    return ParamSwapSpec(
        swap_config=ParamSwapConfig(
            activation_config=Int8QuantizeConfig(quant_mode="pertoken"),
            weight_config=Int8QuantizeConfig(quant_mode="perchannel"),
            params_filter_fn=is_weight_parameter,
        ),
        filter=filters[BertFilterKeys.FFN],
        scope=BertFilterKeys.FFN,
    )


BERT_RECIPE_MATRIX = {
    "W8A8_INT": lambda filters, ctx: [_w8a8_int_ffn(filters, ctx)],
}
