# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Register ``torchao_npu`` quantized tensors and configs with torchao's safetensors allowlists.

torchao/transformers gate safetensors support purely by class name: an unknown
name in ``ALLOWED_TENSORS_SUBCLASSES`` makes ``is_metadata_torchao`` reject the
whole header, and ``ALLOWED_CLASSES`` maps names to the classes used to rebuild
each entry.
"""

__all__ = ["register_torchao_safetensors"]

from typing import cast

from torchao.prototype.safetensors import safetensors_utils

from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig
from torchao_npu.quantized_tensors import MXTensor


def register_torchao_safetensors() -> None:
    """Add the NPU MX tensor and quant configs to torchao's safetensors allowlists."""
    # The upstream literal is inferred as a closed TypedDict, but its runtime
    # contract is an explicitly extensible class-name registry.
    allowed_classes = cast("dict[str, type[object]]", safetensors_utils.ALLOWED_CLASSES)
    allowed_classes["MXTensor"] = MXTensor

    # Quant configs: stored as MXTensor attributes, looked up by name on load.
    allowed_classes["MXQuantizeConfig"] = MXQuantizeConfig
    allowed_classes["BlockMXQuantizeConfig"] = BlockMXQuantizeConfig


# Register on import so ``import torchao_npu.serialization`` is sufficient.
register_torchao_safetensors()
