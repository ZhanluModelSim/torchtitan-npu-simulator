# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from torchao_npu.ops import mxfp8_deepep_payload as payload
from torchao_npu.quantization.quant_configs import MXQuantizeConfig
from torchao_npu.quantized_tensors.mx_tensor import MXTensor


@pytest.mark.parametrize("rows", [0, 3])
def test_matching_activation_round_trips_wire_bytes(rows):
    qdata = torch.arange(rows * 96, dtype=torch.uint8).reshape(rows, 96).view(torch.float8_e4m3fn)
    scale = torch.arange(rows * 4, dtype=torch.uint8).reshape(rows, 2, 2)
    params = (32, "rint", 0, 0.0)
    original = MXTensor(qdata, scale, torch.bfloat16, -1, MXQuantizeConfig(scale_alg=0))

    data, packed = payload._quantize_payload(original, params)
    restored = payload._wire_tensor(data, packed, torch.bfloat16, params, False)

    assert data is qdata
    assert packed.shape == (rows, 4)
    torch.testing.assert_close(restored.qdata.view(torch.uint8), qdata.view(torch.uint8))
    torch.testing.assert_close(restored.scale, scale)


def test_scale_algorithm_change_requantizes_with_requested_params(monkeypatch):
    original = MXTensor(
        torch.ones(3, 64).to(torch.float8_e4m3fn),
        torch.zeros(3, 1, 2, dtype=torch.uint8),
        torch.bfloat16,
        -1,
        MXQuantizeConfig(scale_alg=0),
    )
    decoded = torch.full(original.shape, 2.0, dtype=torch.bfloat16)
    params = (32, "rint", 1, 0.0)

    def quantize(tensor, *actual_params):
        assert tensor is decoded and actual_params == params
        return tensor.to(torch.float8_e4m3fn), torch.full((3, 1, 2), 127, dtype=torch.uint8)

    monkeypatch.setattr(MXTensor, "dequantize", lambda self: decoded)
    monkeypatch.setattr(payload, "_mxfp8_quantize_or_empty", quantize)
    data, packed = payload._quantize_payload(original, params)
    torch.testing.assert_close(data.bfloat16(), decoded)
    torch.testing.assert_close(packed, torch.full((3, 2), 127, dtype=torch.uint8))
