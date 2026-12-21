# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Validate the single-scale BlockMX wire representation on a real Ascend NPU."""

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
pytestmark = pytest.mark.smoke


@pytest.mark.parametrize("rows, cols", [(33, 65), (96, 160)], ids=["uneven", "three_row_blocks"])
def test_block_mx_scale2_is_recoverable_from_scale1(npu_device, rows, cols):
    """The transmitted first-axis scale must reproduce CANN's second-axis scale bytes."""
    from torchtitan_npu.extensions.adaptor.torchao.moonep_weights import _recover_block_scale2

    torch.npu.set_device(npu_device)
    generator = torch.Generator(device="npu").manual_seed(rows * 1000 + cols)
    weight = torch.randn(2, rows, cols, device=npu_device, dtype=torch.bfloat16, generator=generator)
    _, scale1, scale2 = torch_npu.npu_dynamic_block_mx_quant(
        weight,
        dst_type=torch.float8_e4m3fn,
        scale_alg=0,
        dst_type_max=0.0,
    )
    recovered = _recover_block_scale2(scale1.view(torch.uint8), rows, cols)
    torch.npu.synchronize()

    assert recovered.shape == scale2.shape
    torch.testing.assert_close(recovered, scale2.view(torch.uint8), rtol=0, atol=0)
