# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections import defaultdict
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch.nn.functional import cross_entropy
from torchtitan.components.loss import ChunkedLossWrapper

from torchtitan_npu.models.deepseek_v3_2 import model_registry
from torchtitan_npu.models.deepseek_v3_2.config_registry import deepseek_v3_2_671b, deepseek_v3_2_smoke
from torchtitan_npu.models.deepseek_v3_2.model import SparseInnerAttention
from torchtitan_npu.patches.torchtitan.models.common.aux_loss import AuxLoss


def test_debugmodel_indexer_weight_projection_uses_linear_initialization():
    model_spec = model_registry("debugmodel")
    init = model_spec.model.layers[0].attention.indexer.weights_proj.param_init

    assert isinstance(init["weight"], partial)
    assert init["weight"].func.__name__ == "trunc_normal_"
    assert init["weight"].keywords == {"std": 0.02}


def test_671b_trainer_selects_the_released_dense_and_routed_geometry():
    model = deepseek_v3_2_671b().model_spec.model

    assert (model.vocab_size, model.dim) == (129280, 7168)
    assert len(model.layers) == 61
    assert not model.mtp_layers
    assert all(layer.feed_forward is not None and layer.moe is None for layer in model.layers[:3])
    assert all(layer.feed_forward is None and layer.moe is not None for layer in model.layers[3:])

    attention = model.layers[-1].attention
    assert isinstance(attention.inner_attention, SparseInnerAttention.Config)
    assert (attention.n_heads, attention.q_lora_rank, attention.kv_lora_rank) == (128, 1536, 512)
    assert (attention.qk_nope_head_dim, attention.qk_rope_head_dim, attention.v_head_dim) == (128, 64, 128)
    indexer = attention.indexer
    assert (indexer.index_n_heads, indexer.index_head_dim, indexer.index_topk) == (64, 128, 2048)
    assert attention.inner_attention.index_topk == 2048
    assert attention.rope.scaling == indexer.rope.scaling == "yarn"
    assert attention.rope.max_seq_len == indexer.rope.max_seq_len == 163840
    assert attention.rope.rope_factor == indexer.rope.rope_factor == 40.0
    assert attention.rope.original_seq_len == indexer.rope.original_seq_len == 4096
    assert attention.q_norm.eps == attention.kv_norm.eps == model.norm.eps == 1e-6
    assert attention.mscale == 1.0

    router = model.layers[-1].moe.router
    assert (router.num_experts, router.top_k, router.score_func) == (256, 8, "sigmoid")
    assert (router.num_expert_groups, router.num_limited_groups) == (8, 4)
    assert router.route_norm
    assert router.route_scale == 2.5


@pytest.mark.parametrize("num_mtp_layers", [0, 1], ids=["main-decoder", "one-mtp-layer"])
def test_smoke_training_loss_consumes_the_registered_model_output(num_mtp_layers, monkeypatch):
    config = deepseek_v3_2_smoke(num_mtp_layers=num_mtp_layers)
    assert (config.training.local_batch_size, config.training.seq_len) == (1, 64)
    config.parallelism.spmd_backend = "partial_dtensor"
    monkeypatch.setattr(AuxLoss, "_group_counts", defaultdict(int))
    monkeypatch.setattr(AuxLoss, "_step_denominator", None)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        model = config.model_spec.model.build()
        model.init_states()
    loss_fn = config.loss.build()
    if isinstance(loss_fn, ChunkedLossWrapper):
        loss_fn.set_lm_head(model.lm_head)
        model._skip_lm_head = True

    positions = torch.arange(64).unsqueeze(0)
    tokens, labels, model_kwargs = model.preprocess_inputs(
        {"input": positions, "positions": positions},
        positions + 1,
        parallel_dims=SimpleNamespace(cp_enabled=False),
        parallelism=config.parallelism,
        device=torch.device("cpu"),
    )
    denominator = torch.tensor(labels.numel())
    AuxLoss.set_step_denominator(denominator)
    pred = model(tokens, **model_kwargs)
    loss, _ = loss_fn(pred, labels, denominator, positions=positions)

    if num_mtp_layers:
        main_logits, mtp_logits = pred
        assert mtp_logits.shape == (1, 64, 2048)
        shifted_ce = cross_entropy(mtp_logits[0, :-1].detach(), labels[0, 1:], reduction="sum")
        mtp_contribution = 0.3 * shifted_ce / denominator
    else:
        assert pred.shape == (1, 64, 64)
        main_logits = model.lm_head(pred.detach())
        mtp_contribution = 0.0
    assert main_logits.shape == (1, 64, 2048)
    expected_loss = cross_entropy(main_logits[0].detach(), labels[0]) + mtp_contribution
    torch.testing.assert_close(loss, expected_loss)
