# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Regression coverage for DeepSeek-V4.1 vision data and special-token embedding."""

from pathlib import Path

import pytest
import torch

from torchtitan_npu.models.deepseek_v4_1 import DEEPSEEK_V4_1_SPECIAL_TOKENS
from torchtitan_npu.models.deepseek_v4_1.model import DeepSeekV41MultimodalModel
from torchtitan_npu.models.deepseek_v4_1.vision.data import (
    DeepSeekMultiModalTokenizer,
    _align_mm_sample,
    _process_mm_sample_deepseek,
)

ASSETS = Path(__file__).resolve().parents[3] / "assets"

pytestmark = pytest.mark.cpu


def _tokenizer():
    return DeepSeekMultiModalTokenizer.Config(**DEEPSEEK_V4_1_SPECIAL_TOKENS).build(
        tokenizer_path=str(ASSETS / "deepseek_v3")
    )


def test_tokenizer_adds_missing_v41_special_tokens_for_repo_asset():
    tokenizer = _tokenizer()
    assert tokenizer.image_token == DEEPSEEK_V4_1_SPECIAL_TOKENS["image_token"]
    assert tokenizer.video_token == DEEPSEEK_V4_1_SPECIAL_TOKENS["video_token"]
    assert tokenizer.vision_start_token == DEEPSEEK_V4_1_SPECIAL_TOKENS["vision_start_token"]
    assert tokenizer.vision_end_token == DEEPSEEK_V4_1_SPECIAL_TOKENS["vision_end_token"]
    assert tokenizer.image_newline_token == DEEPSEEK_V4_1_SPECIAL_TOKENS["image_newline_token"]
    ids = [
        tokenizer.image_id,
        tokenizer.video_id,
        tokenizer.vision_start_id,
        tokenizer.vision_end_id,
        tokenizer.image_newline_id,
        tokenizer.pad_id,
    ]
    assert len(set(ids)) == len(ids)


def test_align_mm_sample_pads_tail_without_touching_input():
    sample = {
        "input_ids": torch.tensor([1, 2, 3]),
        "labels": torch.tensor([2, 3, 4]),
        "positions": torch.arange(3),
    }
    aligned = _align_mm_sample(sample, multiple=2, pad_id=0)
    assert aligned is not None
    assert sample["input_ids"].tolist() == [1, 2, 3]
    assert aligned["input_ids"].tolist() == [1, 2, 3, 0]
    assert aligned["labels"].tolist() == [2, 3, 4, -100]
    assert aligned["positions"].tolist() == [0, 1, 2, 3]
    assert aligned["padding_mask"].tolist() == [False, False, False, True]


def test_caption_processing_starts_with_bos_and_supervises_eos():
    tokenizer = _tokenizer()
    processed = _process_mm_sample_deepseek(texts=["hello"], images=[None], tokenizer=tokenizer)
    assert processed is not None
    assert processed["input_ids"][0].item() == tokenizer.bos_id
    assert processed["labels"][-1].item() == tokenizer.eos_id


class _EmbedProbe(torch.nn.Module):
    IMAGE_SPECIAL_TOKEN_FIELDS = DeepSeekV41MultimodalModel.IMAGE_SPECIAL_TOKEN_FIELDS

    def __init__(self):
        super().__init__()
        self.tok_embeddings = torch.nn.Embedding(16, 4)
        self.image_special_embeddings = torch.nn.Embedding(3, 4)

    _embed_special_tokens = DeepSeekV41MultimodalModel._embed_special_tokens


def test_embed_special_tokens_keeps_marker_weight_in_graph_without_markers():
    probe = _EmbedProbe()
    tokens = torch.tensor([1, 2, 3])
    special_tokens = {
        "image_id": 7,
        "vision_start_id": 8,
        "vision_end_id": 9,
        "image_newline_id": 10,
    }
    actual = probe._embed_special_tokens(tokens, special_tokens)
    torch.testing.assert_close(actual, probe.tok_embeddings(tokens), rtol=0, atol=0)
    actual.sum().backward()
    assert probe.image_special_embeddings.weight.grad is not None
    assert not probe.image_special_embeddings.weight.grad.count_nonzero()


def test_embed_special_tokens_masks_out_of_vocab_ids():
    probe = _EmbedProbe()
    tokens = torch.tensor([1, 16, 17, 8, 9, 10])
    special_tokens = {
        "image_id": 16,
        "pad_id": 17,
        "vision_start_id": 8,
        "vision_end_id": 9,
        "image_newline_id": 10,
    }
    actual = probe._embed_special_tokens(tokens, special_tokens)
    torch.testing.assert_close(actual[[0, 1, 2]], probe.tok_embeddings.weight[[1, 0, 0]], rtol=0, atol=0)
    torch.testing.assert_close(actual[3:], probe.image_special_embeddings.weight, rtol=0, atol=0)
