# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Validate MoonEP's single-scale BlockMX representation on Ascend 950."""

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")


@pytest.mark.smoke
@pytest.mark.parametrize("rows, cols, qat", [(33, 65, False), (96, 160, False), (128, 256, True)])
def test_block_mx_scale2_is_recoverable_from_scale1(npu_device, rows, cols, qat):
    pytest.importorskip("torchao")
    pytest.importorskip("torchao_npu")
    pytest.importorskip("cann_ops_nn")
    torch_npu.npu.set_device(npu_device)
    if not torch_npu.npu.get_device_name().startswith("Ascend950"):
        pytest.skip("BlockMX requires an Ascend 950")
    from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig
    from torchao_npu.quantized_tensors.block_mx_tensor import BlockMXTensor

    generator = torch.Generator(device="npu").manual_seed(rows * 1000 + cols)
    weight = torch.randn(2, rows, cols, device=npu_device, dtype=torch.bfloat16, generator=generator)
    fp4 = MXQuantizeConfig(elem_dtype=torch.float4_e2m1fn_x2) if qat else None
    config = BlockMXQuantizeConfig(mxfp4_fake_quantize_config=fp4)
    block = BlockMXTensor.from_hp(weight, config, axis=-1)
    recovered = BlockMXTensor.recover_scale2(block.scale1.view(torch.uint8), cols)
    torch.testing.assert_close(recovered, block.scale2.view(torch.uint8), rtol=0, atol=0)
