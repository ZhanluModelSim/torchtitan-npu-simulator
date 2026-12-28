# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Replace only the parameterless V4.1 projection/pooling leaf."""

from dataclasses import dataclass

from torchtitan.models.common.linear import Linear

from torchtitan_npu.models.deepseek_v4_1.compressor import CompressorImplementation
from torchtitan_npu.ops.ascendc.ds41_compressor import compressor


class AscV41CompressorImplementation(CompressorImplementation):
    @dataclass(kw_only=True, slots=True)
    class Config(CompressorImplementation.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)
        from cann_ops_transformer.ops.attention.compressor import compressor_v2

        self._compressor_v2 = compressor_v2

    def forward(self, hidden, wkv, wgate, ratio):
        if ratio != 2:
            raise ValueError("The V4.1 DS41 pooling implementation supports ratio 2 only")
        if type(wkv) is not Linear or type(wgate) is not Linear:
            raise ValueError(
                "DS41 fused projections require plain Linear modules; LoRA/quantized swaps are unsupported"
            )
        if wkv.bias is not None or wgate.bias is not None:
            raise ValueError("DS41 fused projections require bias=False on wkv and wgate")
        return compressor(hidden, wkv.weight, wgate.weight, compressor_v2=self._compressor_v2)
