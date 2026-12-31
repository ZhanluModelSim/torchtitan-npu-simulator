# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import subprocess
import sys
from textwrap import dedent

import pytest


@pytest.mark.parametrize(
    "module_name, class_name",
    [
        ("base_wrapper_tensor", "BaseTrainingWeightWrapperTensor"),
        ("float8_wrapper_tensor", "Float8TrainingWeightWrapperTensor"),
        ("mx_wrapper_tensor", "MXTrainingWeightWrapperTensor"),
        ("block_mx_wrapper_tensor", "BlockMXTrainingWeightWrapperTensor"),
        ("hif4_wrapper_tensor", "HiF4TrainingWeightWrapperTensor"),
        ("hif8_wrapper_tensor", "HiF8TrainingWeightWrapperTensor"),
        ("int8_wrapper_tensor", "Int8TrainingWeightWrapperTensor"),
    ],
)
def test_public_wrapper_import_matches_submodule(module_name, class_name):
    """Check each public import in a fresh interpreter before quantization."""
    source = dedent(f"""
        from torchao_npu.wrapper_tensors import __all__, {class_name} as public_class
        from torchao_npu.wrapper_tensors.{module_name} import {class_name} as implementation_class

        assert {class_name!r} in __all__
        assert public_class is implementation_class
    """)
    subprocess.run([sys.executable, "-c", source], check=True)
