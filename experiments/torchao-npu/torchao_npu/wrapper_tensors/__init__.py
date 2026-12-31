# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Training weight wrappers with lazy optional-kernel imports.

The INT8 BERT path only needs the INT8 wrapper.  Importing every wrapper at
package import time would also import the MX quantization primitives, which
require the CANN ``cann_ops_nn`` extension even when no MX recipe is selected.
Keeping the optional wrappers lazy preserves the existing public imports while
allowing independent recipes to initialize without unrelated kernel modules.
"""

from __future__ import annotations

__all__ = [
    "BaseTrainingWeightWrapperTensor",
    "BlockMXTrainingWeightWrapperTensor",
    "Float8TrainingWeightWrapperTensor",
    "HiF4TrainingWeightWrapperTensor",
    "HiF8TrainingWeightWrapperTensor",
    "Int8TrainingWeightWrapperTensor",
    "MXTrainingWeightWrapperTensor",
]

from importlib import import_module
from typing import TYPE_CHECKING

from torchao_npu.wrapper_tensors.base_wrapper_tensor import BaseTrainingWeightWrapperTensor

if TYPE_CHECKING:
    from torchao_npu.wrapper_tensors.block_mx_wrapper_tensor import BlockMXTrainingWeightWrapperTensor
    from torchao_npu.wrapper_tensors.float8_wrapper_tensor import Float8TrainingWeightWrapperTensor
    from torchao_npu.wrapper_tensors.hif4_wrapper_tensor import HiF4TrainingWeightWrapperTensor
    from torchao_npu.wrapper_tensors.hif8_wrapper_tensor import HiF8TrainingWeightWrapperTensor
    from torchao_npu.wrapper_tensors.int8_wrapper_tensor import Int8TrainingWeightWrapperTensor
    from torchao_npu.wrapper_tensors.mx_wrapper_tensor import MXTrainingWeightWrapperTensor

_LAZY_WRAPPERS = {
    "BlockMXTrainingWeightWrapperTensor": ("block_mx_wrapper_tensor", "BlockMXTrainingWeightWrapperTensor"),
    "Float8TrainingWeightWrapperTensor": ("float8_wrapper_tensor", "Float8TrainingWeightWrapperTensor"),
    "HiF4TrainingWeightWrapperTensor": ("hif4_wrapper_tensor", "HiF4TrainingWeightWrapperTensor"),
    "HiF8TrainingWeightWrapperTensor": ("hif8_wrapper_tensor", "HiF8TrainingWeightWrapperTensor"),
    "Int8TrainingWeightWrapperTensor": ("int8_wrapper_tensor", "Int8TrainingWeightWrapperTensor"),
    "MXTrainingWeightWrapperTensor": ("mx_wrapper_tensor", "MXTrainingWeightWrapperTensor"),
}


def __getattr__(name: str):
    try:
        module_name, attribute_name = _LAZY_WRAPPERS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(f"{__name__}.{module_name}"), attribute_name)
    globals()[name] = value
    return value
