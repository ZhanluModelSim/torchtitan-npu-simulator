# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in CANN compressor for V4.1 training."""

from typing import TYPE_CHECKING

from torchtitan.config import derive, override

from torchtitan_npu.models.deepseek_v4_1.compressor import CompressorImplementation

if TYPE_CHECKING:
    from .ascendc import AscV41CompressorImplementation


@override(
    target=CompressorImplementation.Config,
    exact=True,
    description="Use CANN compressor_v2 for V4.1 forward and backward",
)
def asc(cfg: CompressorImplementation.Config) -> "AscV41CompressorImplementation.Config":
    from .ascendc import AscV41CompressorImplementation

    return derive(cfg, AscV41CompressorImplementation.Config)
