# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The DSA dense attention mask semantics at the fused-kernel boundary.

``npu_fusion_attention`` treats a True ``atten_mask`` as *masked* (the repo's
causal masks are ``triu(..., diagonal=1)``), so the mask built from the
indexer's top-k selection must be False at the selected (visible) keys.
"""

import torch

from torchtitan_npu.models.glm5_next.attention import DSAAttention


def _mask(topk_indices, batch_size, seq_length):
    attention = object.__new__(DSAAttention)
    return attention._dense_mask_from_topk(topk_indices, batch_size, seq_length)


def test_selected_keys_are_visible_in_the_fused_kernel_mask() -> None:
    # The dense form is square: every query row selects from the full S.
    topk = torch.tensor([[[1, 3], [0, 2], [2, 3], [1, 2]]])
    mask = _mask(topk, batch_size=1, seq_length=4)
    assert mask.shape == (1, 1, 4, 4)
    # Selected keys carry False (visible); everything else True (masked).
    for row, selected in enumerate(topk[0].tolist()):
        for key in range(4):
            expected = key not in selected
            assert bool(mask[0, 0, row, key]) is expected, (row, key)


def test_masked_softmax_attention_only_attends_selected_keys() -> None:
    # Numeric parity: feed the exported mask straight into a CPU masked
    # softmax attention; the selected keys must contribute and the masked
    # ones must not.
    torch.manual_seed(0)
    seq, dim, heads = 6, 8, 2
    topk = torch.arange(0, 12).div(2, rounding_mode="floor").remainder(seq).view(1, seq, 2)
    mask = _mask(topk, batch_size=1, seq_length=seq)
    query = torch.randn(1, heads, seq, dim)
    key = torch.randn(1, heads, seq, dim)
    scores = query @ key.transpose(-2, -1) / dim**0.5
    scores = scores.masked_fill(mask.expand_as(scores), float("-inf"))
    output = torch.softmax(scores, dim=-1) @ key
    visible = mask.eq(False).expand(scores.shape)
    # Every visible pair got nonzero attention weight; masked pairs got zero.
    weights = torch.softmax(scores, dim=-1)
    assert (weights[visible] > 0).all()
    assert (weights.masked_select(~visible) == 0).all()
    assert not torch.allclose(output, torch.zeros_like(output))
