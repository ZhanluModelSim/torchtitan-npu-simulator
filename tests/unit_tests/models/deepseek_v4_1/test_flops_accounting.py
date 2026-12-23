# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4.1 MFU FLOPs accounting.

The parameter half follows the pinned TorchTitan 0.3.0 ``6 * active_params``
convention, with Engram's sparse lookup table removed from the dense-matmul
term. The attention half replaces the helper's dense-attention estimate with
V4.1's model topology:

* causal sliding-window attention and selected entries within each document;
* Full indexers scoring the visible prefix and Reindex scoring the candidate pool;
* selected scores driving backward at the selector that produced them.

The tests use parameter-free stand-ins where only the attention terms are
under test. This keeps the full 1M geometry cheap enough for CPU CI.
"""

import pytest
import torch

from torchtitan_npu.models.deepseek_v4_1 import model_registry
from torchtitan_npu.models.deepseek_v4_1.model import DeepSeekV41Model


class _NoParameters:
    """Parameter-free model stand-in for attention-only arithmetic tests."""

    def __init__(self, n_layers):
        self.layers = {str(idx): _NoEngramLayer() for idx in range(n_layers)}

    def named_parameters(self):
        return iter(())


class _NoEngramLayer:
    engram = None


@pytest.mark.parametrize(
    ("flavor", "seq_len", "expected"),
    (
        (
            "deepseek_v4_1_debugmodel",
            512,
            35_329_248,
        ),
        # Same debug topology at 4K. Reindex remains capped at 32 entries.
        (
            "deepseek_v4_1_debugmodel",
            4096,
            41_345_916,
        ),
        # At 4K the published Flash candidate pool (2048 x 8) is wider than
        # the sequence, so hierarchical Reindex has not reached its cap yet.
        (
            "deepseek_v4_1_flash_40layers_24experts_text",
            4096,
            9_098_732_544,
        ),
        # At 1M the four Reindex layers reach the 16,384-entry candidate cap.
        (
            "deepseek_v4_1_flash",
            1_048_576,
            20_997_989_460,
        ),
    ),
)
def test_flops_are_window_plus_compressed_plus_hierarchical_indexer(
    flavor,
    seq_len,
    expected,
):
    config = model_registry(flavor).model
    assert isinstance(config, DeepSeekV41Model.Config)

    nparams, flops = config.get_nparams_and_flops(
        _NoParameters(config.n_layers),
        seq_len=seq_len,
    )

    assert nparams == 0
    assert flops == expected


def test_packed_attention_flops_reset_at_document_boundaries():
    config = model_registry("deepseek_v4_1_flash_text").model
    assert isinstance(config, DeepSeekV41Model.Config)

    # Independent per-query reference for a 2K Flash document. At this
    # length the Reindex candidate cap exceeds every visible prefix.
    expected = 0
    for position in range(1, 2049):
        selected_ratio_two = min(position // 2, 512)
        selected_ratio_one = min(position, 512)
        attention_pairs = 40 * min(position, 128) + 18 * selected_ratio_two + 20 * selected_ratio_one
        candidate_pairs = 3 * (position // 2) + 5 * position
        selected_score_pairs = 3 * selected_ratio_two + 5 * selected_ratio_one
        expected += 12 * 64 * 512 * attention_pairs + 32 * 128 * (2 * candidate_pairs + 4 * selected_score_pairs)

    assert config.attention_flops_for_documents([2048, 2048]) == 2 * expected
    assert config.attention_flops_for_documents([4096]) > 2 * expected


def test_reuse_aux_loss_counts_backward_at_the_score_producer():
    config = model_registry("deepseek_v4_1_debugmodel").model
    assert isinstance(config, DeepSeekV41Model.Config)
    reuse_attention = config.layers[3].attention.inner_attention
    reuse_aux_loss = reuse_attention.aux_loss
    for layer in config.layers:
        layer.attention.inner_attention.aux_loss = None

    flops_without_aux_loss = config.attention_flops_for_documents([8, 8])
    reuse_attention.aux_loss = reuse_aux_loss
    # Layer 3 reuses layer 2's ratio-2 selection. Each document sees
    # 0 + 1 + 1 + 2 + 2 + 3 + 3 + 4 = 16 selected entries across its queries.
    assert config.attention_flops_for_documents([8, 8]) - flops_without_aux_loss == 4 * 8 * 32 * 32


def test_flash_4k_full_model_flops_keep_engram_as_lookup_storage():
    """Real model coverage: Engram tables count toward size, not dense 6P."""

    config = model_registry("deepseek_v4_1_flash").model
    assert isinstance(config, DeepSeekV41Model.Config)
    with torch.device("meta"):
        model = config.build()

    engram_tables = [layer.engram.table.weight for layer in model.layers.values() if layer.engram is not None]
    engram_table_nparams = sum(table.numel() for table in engram_tables)

    nparams, flops = config.get_nparams_and_flops(model, seq_len=4096)

    assert engram_table_nparams == 196_614_815_744
    assert nparams == sum(parameter.numel() for parameter in model.parameters())
    assert flops == 105_882_173_088
