# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU checks for the DeepEP MXFP8 payload layout and tensor reconstruction."""

import pytest
import torch
from torchao_npu.ops.mxfp8_deepep_payload import quantize_payload, wire_tensor
from torchao_npu.quantization.quant_configs import MXQuantizeConfig

_MXFP8_CONFIG = MXQuantizeConfig()


def test_quantize_payload_does_not_decode_activation(monkeypatch):
    from torchao_npu.ops import mxfp8_deepep_payload as payload

    activation = torch.ones(2, 64, dtype=torch.bfloat16)

    def fail_decode(_):
        raise AssertionError("quantize_payload must receive a high-precision activation")

    def quantize(x, block_size, round_mode, scale_alg, dst_type_max):
        assert x is activation
        assert (block_size, round_mode, scale_alg, dst_type_max) == (
            _MXFP8_CONFIG.block_size,
            _MXFP8_CONFIG.round_mode,
            _MXFP8_CONFIG.scale_alg,
            _MXFP8_CONFIG.dst_type_max,
        )
        return torch.zeros(2, 64, dtype=torch.float8_e4m3fn), torch.zeros(2, 1, 2, dtype=torch.uint8)

    monkeypatch.setattr(payload, "dequantize_if_mxfp8", fail_decode)
    monkeypatch.setattr(payload, "_mxfp8_quantize_or_empty", quantize)
    data, scale = quantize_payload(activation, _MXFP8_CONFIG)

    assert data.shape == activation.shape
    assert scale.shape == (2, 2)


def test_quantize_payload_rejects_rank_three_activation():
    with pytest.raises(ValueError, match="2D BF16/FP16/FP32 activation"):
        quantize_payload(torch.empty(4, 2, 128, dtype=torch.bfloat16), _MXFP8_CONFIG)


def test_quantize_payload_rejects_non_32_block_size():
    with pytest.raises(ValueError, match="block_size=32"):
        quantize_payload(torch.empty(4, 128, dtype=torch.bfloat16), MXQuantizeConfig(block_size=64))


def test_wire_tensor_reuses_activation_config():
    qdata = torch.zeros((2, 128), dtype=torch.float8_e4m3fn)
    scale = torch.arange(8, dtype=torch.uint8).reshape(2, 4)

    received = wire_tensor(qdata, scale, torch.bfloat16, _MXFP8_CONFIG, False)

    assert received.quant_config is _MXFP8_CONFIG
    assert received.qdata is qdata
    assert torch.equal(received.scale, torch.tensor([[[0, 1], [2, 3]], [[4, 5], [6, 7]]], dtype=torch.uint8))


def test_wire_tensor_rejects_rank_one_payloads():
    with pytest.raises(ValueError, match="rank-2 qdata and scale"):
        wire_tensor(
            torch.empty(128, dtype=torch.uint8),
            torch.empty(4, 4, dtype=torch.uint8),
            torch.bfloat16,
            _MXFP8_CONFIG,
            False,
        )


def test_wire_tensor_rejects_row_mismatch():
    with pytest.raises(ValueError, match="payload row mismatch: qdata has 4 rows, scale has 3 rows"):
        wire_tensor(
            torch.empty(4, 128, dtype=torch.uint8),
            torch.empty(3, 4, dtype=torch.uint8),
            torch.bfloat16,
            _MXFP8_CONFIG,
            False,
        )


def test_wire_tensor_rejects_odd_packed_scale_width():
    # 128 hidden / 32 block_size = 4 scales, packed as two uint8 bytes each, so
    # any odd byte count cannot be reshaped back into the (rows, pairs, 2) layout.
    with pytest.raises(ValueError, match="packed scale width must be even, got 5"):
        wire_tensor(
            torch.empty(4, 128, dtype=torch.uint8),
            torch.empty(4, 5, dtype=torch.uint8),
            torch.bfloat16,
            _MXFP8_CONFIG,
            False,
        )
