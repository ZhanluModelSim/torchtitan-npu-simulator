# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import pytest
import torch
from torchao_npu.ops.kv_cache_fake_quant import fake_quantize_mx_bf16


@pytest.mark.parametrize(
    ("quant_mode", "group_size"),
    [("nope_rope_fp4_bf16", 16), ("nope_rope_fp8_bf16", 32)],
    ids=["main-kv-fp4", "swa-fp8"],
)
def test_kv_fake_quantize_real_epilog_round_trip_and_backward(quant_mode, group_size):
    x = torch.tensor([0.5, 1.0, 2.0], device="npu", dtype=torch.bfloat16)[:, None].repeat(1, 512)
    x.requires_grad_()

    result = fake_quantize_mx_bf16(x, quant_group_size=group_size, quant_mode=quant_mode)

    assert result.dtype == x.dtype
    assert torch.equal(result, x.detach())
    upstream = torch.linspace(-1, 1, x.numel(), device=x.device, dtype=x.dtype).reshape_as(x)
    result.backward(upstream)
    assert torch.equal(x.grad, upstream)


def test_swa_fp8_rounds_group_scale_to_power_of_two():
    # Each group has amax=1.203125. Rounding amax / 448 up to 2**-8
    # maps 308 to E4M3 value 320. Without rounding, the result is 1.203125.
    x = torch.full((1, 512), 1.203125, device="npu", dtype=torch.bfloat16)

    result = fake_quantize_mx_bf16(x, quant_group_size=32, quant_mode="nope_rope_fp8_bf16")

    assert torch.equal(result, torch.full_like(x, 1.25))
