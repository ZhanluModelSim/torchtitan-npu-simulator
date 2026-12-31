# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch
from assets.hif4_reference import hif4_reference


@pytest.mark.parametrize("alg", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_zero_ties_and_saturation(dtype, alg):
    x = torch.zeros(2, 64, dtype=dtype)
    x[1, :2] = torch.tensor([7.75, -7.75])  # Ea=1, both shift bits set, clamp 8 to 7.
    x[1, 8:16] = torch.tensor([0.125, 0.375, 0.625, 0.875, 0.1240234375, 0.1259765625, -0.375, -0.625])
    ref = hif4_reference(x, alg)
    assert ref.scales.tolist() == [[[0] * 4], [[192, 1, 1, 0]]]
    assert ref.packed.tolist() == [[0] * 32, [0xF7, 0, 0, 0, 0x20, 0x42, 0x10, 0xAA] + [0] * 24]
    expected = torch.zeros_like(x, dtype=torch.float32)
    expected[1, :2] = torch.tensor([7, -7])
    expected[1, 8:16] = torch.tensor([0, 0.5, 0.5, 1, 0, 0.25, -0.5, -0.5])
    torch.testing.assert_close(ref.decoded, expected, rtol=0, atol=0)


@pytest.mark.parametrize("peak,code", [(7.875, 192), (9.625, 194)])
def test_ea_halfway_rounds_to_even(peak, code):
    # BF16 products are 1.125 and 1.375, halfway between adjacent E6M2 scales.
    x = torch.full((1, 64), peak, dtype=torch.bfloat16)
    assert hif4_reference(x, 0).scales[0, 0, 0].item() == code


@pytest.mark.parametrize("alg,b,c,q", [(0, 9, 0x45, 7), (1, 11, 0x55, 4)])
def test_subblock_thresholds(alg, b, c, q):
    x = torch.zeros(1, 64, dtype=torch.bfloat16)
    x[0, :40:8] = torch.tensor([7, 3.75, 1.875, 4, 2])
    ref = hif4_reference(x, alg)
    assert ref.scales.tolist() == [[[192, b, c, 1]]]
    assert ref.packed[0, :20:4].tolist() == [7, q, q, 4, 4]


def test_fp16_rounds_to_bf16_before_s1p2():
    x = torch.zeros(1, 64, dtype=torch.float16)
    x[0, 0] = 7
    # Both exceed 1/8 in FP16. Only the first rounds back to 1/8 in BF16.
    x[0, 8:10] = torch.tensor([0.125244140625, 0.125732421875])
    assert hif4_reference(x, 0).packed[0, 4].item() == 0x10


def test_unit_blocks():
    x = torch.ones(1, 128, dtype=torch.bfloat16)
    x[:, 64:] = -2
    ref = hif4_reference(x, 0)
    # Ea = 5/32 and 5/16, with both shift bits set in every subgroup.
    assert ref.scales.tolist() == [[[181, 255, 255, 255], [185, 255, 255, 255]]]
    assert ref.packed.tolist() == [[0x66] * 32 + [0xEE] * 32]
    torch.testing.assert_close(ref.decoded, x.float() * (15 / 16), rtol=0, atol=0)


def test_restart_at_lane_64():
    x = torch.zeros(1, 65, dtype=torch.float16)
    x[0, 63:] = torch.tensor([7, -14])
    ref = hif4_reference(x, 0)
    assert ref.scales.tolist() == [[[192, 128, 0, 128], [196, 1, 1, 0]]]
    assert ref.packed.tolist() == [[0] * 31 + [0x70, 0x0F] + [0] * 31]
    torch.testing.assert_close(ref.decoded, x.float(), rtol=0, atol=0)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 2**-60, 2**22])
def test_unsupported_inputs(value):
    with pytest.raises(ValueError):
        hif4_reference(torch.full((1, 64), value, dtype=torch.bfloat16), 0)
