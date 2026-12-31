# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from torchao_npu.ops import packed_mxfp4


@pytest.mark.parametrize("rows,packed_width", [(251, 256), (1, 48), (0, 16)])
def test_vector_decoder_matches_e2m1_table(rows, packed_width, monkeypatch):
    monkeypatch.setattr(packed_mxfp4, "_MAX_PACKED_BYTES_PER_LAUNCH", 32768)
    raw = torch.arange(packed_width, dtype=torch.int32).to(torch.uint8).repeat(rows, 1)
    exponents = torch.arange(2, 2 + rows, dtype=torch.int32)[:, None].expand(-1, packed_width // 16)
    table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    codes = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(-2).long()
    expected = torch.ldexp(table[codes], (exponents - 127).repeat_interleave(32, dim=-1)).to(torch.bfloat16)
    actual = packed_mxfp4.unpack_validated_expert_rows(raw.npu(), exponents.byte().contiguous().npu())
    torch.testing.assert_close(actual.cpu().view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)


@pytest.mark.parametrize("counts", [(0, 2, 0, 1, 0), (1, 0, 2, 0, 3), (0, 0, 0, 0, 0), ()])
def test_active_expert_decoder_skips_empty_tiles(counts, monkeypatch):
    # Each expert spans a full 4096-byte tile and a partial tile.
    experts = len(counts)
    raw = torch.arange(experts * 87 * 48).byte().reshape(experts, 87, 48).npu()
    scales = torch.arange(experts * 87 * 3).remainder(251).add(2).byte().reshape(experts, 87, 3).npu()
    offsets = torch.tensor(counts, dtype=torch.int32).cumsum(0, dtype=torch.int32).npu()
    expected = packed_mxfp4.unpack_validated_expert_rows(raw, scales)
    empty = torch.empty

    def marked_empty(*args, **kwargs):
        buffer = empty(*args, **kwargs)
        if buffer.shape == expected.shape and buffer.dtype == expected.dtype:
            buffer.fill_(99)
        return buffer

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", marked_empty)
        # Force 2 + 2 + 1 experts so later chunks can start with an empty expert after a nonzero offset.
        patch.setattr(packed_mxfp4, "_MAX_PACKED_BYTES_PER_LAUNCH", 2 * 87 * 48)
        actual = packed_mxfp4.unpack_validated_expert_rows(raw, scales, offsets=offsets)
    for i, count in enumerate(counts):
        target = expected[i] if count else torch.full_like(expected[i], 99)
        torch.testing.assert_close(actual[i].cpu().view(torch.int16), target.cpu().view(torch.int16), rtol=0, atol=0)
    assert actual.shape == expected.shape


def test_active_expert_beyond_flat_launch_limit():
    # The last expert starts past 2**28 packed bytes. Touch only its rows.
    raw = torch.empty((96, 1152, 2560), dtype=torch.uint8, device="npu")
    scales = torch.empty((96, 1152, 160), dtype=torch.uint8, device="npu")
    raw[-1].fill_(0x21)
    scales[-1].fill_(128)
    offsets = torch.zeros(96, dtype=torch.int64, device="npu")
    offsets[-1] = 1
    actual = packed_mxfp4.unpack_validated_expert_rows(raw, scales, offsets=offsets)
    expected = torch.tensor([1.0, 2.0], dtype=torch.bfloat16).repeat(1152, 2560)
    torch.testing.assert_close(actual[-1].cpu(), expected, rtol=0, atol=0)
