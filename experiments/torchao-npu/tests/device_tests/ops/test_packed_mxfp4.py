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
