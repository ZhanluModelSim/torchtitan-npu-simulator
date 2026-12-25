# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.unit_tests.models.common.text_data_utils import IntegerTextTokenizer, aligned_text_config
from torchtitan_npu.models.deepseek_v4_1 import build_model_config
from torchtitan_npu_recipes.tests.models.deepseek_v4_1 import _make_trainer_config


def test_long_document_continuation_uses_context_boundaries(tmp_path):
    dataset = tmp_path / "data.json"
    dataset.write_text('{"text":"3"}\n{"text":"4 5 6 7 8"}\n')
    loader = aligned_text_config(dataset).build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=IntegerTextTokenizer(),
        max_context_length=4,
        num_tokens_per_microbatch=4,
    )
    try:
        iterator = iter(loader)
        next(iterator)
        inputs = next(iterator).as_input_dict()
    finally:
        loader.close()

    config = build_model_config("deepseek_v4_1_debugmodel_text")
    attention = config.layers[2].attention.inner_attention
    metadata = attention.build_attention_metadata(inputs["positions"])

    torch.testing.assert_close(metadata.cu_seq_q, torch.tensor([0, 2, 4], dtype=torch.int32))
    torch.testing.assert_close(metadata.cu_seq_k, torch.tensor([0, 1, 2], dtype=torch.int32))
    torch.testing.assert_close(metadata.position_k, torch.tensor([0, 1, 0, 1]))


@pytest.mark.parametrize("token_budget", (4, 8), ids=("one-context", "two-contexts"))
def test_text_recipe_preprocess_builds_folded_metadata_map(tmp_path, token_budget, monkeypatch):
    from torchtitan.models.common import decoder as decoder_module

    # SPMD annotation requires a process group; this case checks data/metadata,
    # while the decoder seam tests cover the named annotation contract.
    monkeypatch.setattr(decoder_module, "annotate_input_spmd_types", lambda _context, batch, _shardings: batch)
    dataset = tmp_path / "data.json"
    dataset.write_text('{"text":"3 4"}\n{"text":"5 6"}\n{"text":"7"}\n')
    recipe = _make_trainer_config("deepseek_v4_1_debugmodel_text")
    recipe.dataloader = replace(
        recipe.dataloader, dataset=aligned_text_config(dataset).dataset, repeat=False, shuffle=False
    )
    with torch.device("meta"):
        model = recipe.model.build()
    context = SimpleNamespace(cp_enabled=False)
    loader = recipe.dataloader.build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=IntegerTextTokenizer(),
        max_context_length=4,
        num_tokens_per_microbatch=token_budget,
    )
    try:
        batches = list(loader)
    finally:
        loader.close()

    # Two aligned four-token documents fill the rows; the final two-token
    # document is dropped at finite EOF, as in the release text loader.
    assert len(batches) == 8 // token_budget
    tokens = torch.tensor([1, 3, 4, 0, 1, 5, 6, 0])
    labels = torch.tensor([3, 4, 2, -100, 5, 6, 2, -100])
    positions = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    for index, microbatch in enumerate(batches):
        batch = microbatch.as_input_dict()
        inputs, actual_labels, kwargs, loss_kwargs = model.preprocess_inputs(
            batch, parallelism_context=context, parallelism=recipe.parallelism
        )
        row = slice(index * token_budget, (index + 1) * token_budget)
        torch.testing.assert_close(inputs, tokens[row], rtol=0, atol=0)
        torch.testing.assert_close(actual_labels, labels[row], rtol=0, atol=0)
        torch.testing.assert_close(kwargs["positions"], positions[row], rtol=0, atol=0)
        assert int(microbatch.loss_token_counts) == 3 * token_budget // 4
        assert {"positions", "padding_mask", "attention_metadata"} <= set(kwargs)
        # The native mask marks padding, while num_valid_tokens counts its complement.
        torch.testing.assert_close(kwargs["padding_mask"], labels[row] == -100)
        backends = [layer.attention.inner_attention for layer in recipe.model.layers]
        assert set(kwargs["attention_metadata"]) == {backend.attention_metadata_key for backend in backends}
        for backend in backends:
            metadata = kwargs["attention_metadata"][backend.attention_metadata_key]
            bounds = torch.tensor([0, 4] if token_budget == 4 else [0, 4, 8], dtype=torch.int32)
            pooled = bounds // max(backend.compress_ratio, 1)
            torch.testing.assert_close(metadata.cu_seq_q, bounds, rtol=0, atol=0)
            torch.testing.assert_close(metadata.cu_seq_k, pooled, rtol=0, atol=0)
            torch.testing.assert_close(metadata.position_k, positions[row], rtol=0, atol=0)
