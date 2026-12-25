# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import pytest
import torch

# kv_compress_epilog encodes whole 128-element spans, so every fixture keeps that width.
_HEAD_DIM = 128


@pytest.mark.parametrize("shape", [(2, 3, _HEAD_DIM), (6, 1, _HEAD_DIM)], ids=["compressor", "smla"])
def test_kv_fake_quantize_decodes_packed_cache_and_preserves_ste(monkeypatch, shape):
    from torchao_npu.ops.kv_cache_fake_quant import fake_quantize_mx_bf16

    x = torch.linspace(-1, 1, 6 * _HEAD_DIM, dtype=torch.bfloat16).reshape(shape).requires_grad_()
    seen = []

    def packed_fp4_encoder(cache, rows, slots, *, quant_group_size, quant_mode, round_scale):
        seen.append(rows.detach().clone())
        assert cache.dtype == torch.uint8
        # 64 packed bytes and eight BF16 group scales, in a 32-byte-aligned row.
        assert cache.shape == (6, 96)
        assert torch.equal(slots, torch.arange(6, dtype=torch.int32))
        assert (quant_group_size, quant_mode, round_scale) == (16, "nope_rope_fp4_bf16", True)
        # E2M1 low-first pair [0.5, 1.0], with two distinct BF16 group scales.
        cache[:, :64] = 0x21
        cache[:, 64:80] = torch.tensor([[0.5, 2.0] * 4], dtype=torch.bfloat16).view(torch.uint8)

    monkeypatch.setattr(
        torch.ops.cann_ops_transformer,
        "kv_compress_epilog",
        SimpleNamespace(default=packed_fp4_encoder),
        raising=False,
    )

    result = fake_quantize_mx_bf16(x)

    row = [0.25, 0.5] * 8 + [1.0, 2.0] * 8
    expected = torch.tensor(row * 4, dtype=x.dtype).repeat(6).reshape(shape)
    assert len(seen) == 1
    assert torch.equal(seen[0], x.detach().reshape(6, _HEAD_DIM))
    assert result.shape == x.shape
    assert result.dtype == x.dtype
    assert torch.equal(result, expected)
    grad = torch.linspace(-0.5, 0.5, x.numel(), dtype=x.dtype).reshape_as(x)
    result.backward(grad)
    assert torch.equal(x.grad, grad)


@pytest.mark.parametrize(
    ("quant_mode", "group_size"),
    [("nope_rope_fp4_bf16", 16), ("nope_rope_fp8_bf16", 32)],
    ids=["main-kv-fp4", "swa-fp8"],
)
def test_kv_fake_quantize_refuses_a_head_dim_the_epilog_cannot_encode(monkeypatch, quant_mode, group_size):
    from torchao_npu.ops.kv_cache_fake_quant import fake_quantize_mx_bf16

    calls = []
    monkeypatch.setattr(
        torch.ops.cann_ops_transformer,
        "kv_compress_epilog",
        SimpleNamespace(default=lambda *args, **kwargs: calls.append(kwargs)),
        raising=False,
    )

    # Divisible by the group size, so the layout itself is valid: only the operator's 128-element
    # alignment rejects it, before any cache is allocated or the operator launched.
    with pytest.raises(ValueError, match="multiple of 128"):
        fake_quantize_mx_bf16(
            torch.zeros(2, 1, 64, dtype=torch.bfloat16), quant_group_size=group_size, quant_mode=quant_mode
        )

    assert calls == []
