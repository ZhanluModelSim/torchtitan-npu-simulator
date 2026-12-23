# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MX tensor subclass integration for dispatch and saved storage capture."""

import sys
from functools import cache


def mx_tensor_types() -> tuple[type, ...]:
    if "torchao_npu.quantized_tensors.mx_tensor" not in sys.modules:
        return ()
    return _loaded_mx_tensor_types()


def mx_matmul_types() -> tuple[type, ...]:
    if "torchao_npu.quantized_tensors.mx_tensor" not in sys.modules:
        return ()
    return _loaded_mx_matmul_types()


@cache
def _loaded_mx_matmul_types() -> tuple[type, ...]:
    from torchao_npu.quantized_tensors.grouped_mx_tensor import GroupedMXTensor
    from torchao_npu.quantized_tensors.mx_tensor import MXTensor

    return (MXTensor, GroupedMXTensor)


@cache
def _loaded_mx_tensor_types() -> tuple[type, ...]:
    from torchao_npu.quantized_tensors.block_mx_tensor import BlockMXTensor
    from torchao_npu.quantized_tensors.dual_axis_mx_tensor import DualAxisMXTensor

    return (*_loaded_mx_matmul_types(), DualAxisMXTensor, BlockMXTensor)
