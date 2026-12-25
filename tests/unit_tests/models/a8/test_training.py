# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU checks for the A8 text math, independent of simulator fusion hooks."""

import pytest
import torch
from torch.nn import functional as F

from torchtitan_npu.models.a8.config_registry import a8_20t_etd_tiny, a8_100t_model_a_tiny
from torchtitan_npu.models.a8.model_a import _with_local_window
from torchtitan_npu.models.a8.moe import A8MoE
from torchtitan_npu.models.system3.model import RotaryEmbedding


@pytest.mark.parametrize("latent", [False, True], ids=["softmax-z", "paired-latent"])
def test_dispatch_matches_dense_all_expert_outputs_and_gradients(latent):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(431)
        options = dict(latent=4, clamp=0.3, route_scale=2.5) if latent else dict(aux_weight=0.01, z_weight=0.001)
        layer = A8MoE(dim=8, num_experts=4, top_k=2, intermediate=6, shared=1 if latent else 2, **options)
        x = torch.randn(2, 5, 8, requires_grad=True)
    actual, auxiliary = layer(x)
    flat = x.reshape(10, 8)
    logits = flat @ layer.router.weight.T
    probs = logits.softmax(-1)
    scores = F.softplus(logits).sqrt() * 2.5 if latent else probs
    weights, ids = scores.topk(2)
    routing = torch.zeros_like(scores).scatter(1, ids, weights / weights.sum(1, keepdim=True))
    density = F.one_hot(ids, num_classes=4).float().mean((0, 1))
    balance = (density * probs.mean(0)).sum() * 4
    if latent:
        gate = flat @ layer.gate_down.weight.T
        up = flat @ layer.up_down.weight.T
        expected_aux = balance
    else:
        gate = up = flat
        expected_aux = 0.01 * balance + 0.001 * logits.logsumexp(-1).square().mean()

    def expert(w_gate, w_up, w_down):
        z = gate @ w_gate.T
        product = F.silu(z.clamp(max=0.3) if latent else z) * (up @ w_up.T)
        return (product.clamp(-0.3, 0.3) if latent else product) @ w_down.T

    all_outputs = torch.stack([expert(layer.w_gate[i], layer.w_up[i], layer.w_down[i]) for i in range(4)], dim=1)
    expected = (routing.unsqueeze(-1) * all_outputs).sum(1)
    for shared in layer.shared:
        expected = expected + expert(shared.w1.weight, shared.w3.weight, shared.w2.weight)
    if latent:
        expected = expected @ layer.latent_up.weight.T
    torch.testing.assert_close(actual, expected.view_as(x))
    torch.testing.assert_close(auxiliary, expected_aux)
    params = [x, *layer.parameters()]
    grads = torch.autograd.grad(actual.square().sum() + auxiliary, params)
    expected_grads = torch.autograd.grad(expected.square().sum() + expected_aux, params)
    for got, want in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(got, want)


def test_model_a_causal_union_deduplicates_local_and_future_slots():
    selected = torch.tensor([[[0, 3, 4], [1, 0, 4], [2, 0, 1], [3, 1, 2], [4, 0, 2]]])
    indices = _with_local_window(selected, torch.arange(5), window=3)
    # The global slot and the trailing three tokens overlap. Do not double-weight them.
    assert [sorted(i for i in row if i >= 0) for row in indices[0].tolist()] == [
        [0],
        [0, 1],
        [0, 1, 2],
        [1, 2, 3],
        [0, 2, 3, 4],
    ]


@pytest.mark.parametrize("factory", [a8_100t_model_a_tiny, a8_20t_etd_tiny], ids=["model-a", "etd"])
def test_tied_text_loss_uses_shifted_targets_and_backpropagates_auxiliary(factory):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        trainer = factory()
        model = trainer.model_spec.model.build()
        loss_fn = trainer.loss.build(compile_config=trainer.compile)
        tokens = torch.tensor([[7, 0, 21, 29, 7, 18, 5, 3, 9]])
        labels = torch.tensor([[0, 21, 29, -100, 18, 5, 3, 9, -100]])
        logits, aux = model(tokens)
    assert model.tok_embeddings.weight is model.lm_head.weight
    expected = F.cross_entropy(logits[0, :-1], labels[0, :-1]) + aux
    loss, _ = loss_fn((logits, aux), labels, global_valid_tokens=14)
    torch.testing.assert_close(2 * loss, expected)
    empty, _ = loss_fn((logits, aux), torch.full_like(labels, -100))
    torch.testing.assert_close(empty, aux)
    with pytest.raises(ValueError, match="ignored final label"):
        loss_fn((logits, aux), tokens, global_valid_tokens=9)
    loss.backward()
    assert model.tok_embeddings.weight.grad.abs().sum() > 0
    if factory is a8_100t_model_a_tiny:
        assert model.layers[3].attn.index_q.weight.grad.abs().sum() > 0
        assert model.engram_table.weight.grad.abs().sum() > 0
    else:
        assert model.mod_scorer.weight.grad is None
        assert model.layers[5].engram.hash_tables[0].table.weight.grad.abs().sum() > 0


def test_materialized_model_uses_learned_routes_after_meta_initialization():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(135)
        cfg = a8_100t_model_a_tiny().model_spec.model
        with torch.device("meta"):
            model = cfg.build()
        model.to_empty(device="cpu")
        model.init_states()
        reference = cfg.build()
        reference.load_state_dict(model.state_dict())
        tokens = torch.tensor([[3, 17, 3, 5, 2, 7, 9, 11, 16]])
        assert model.tok_embeddings.weight is model.lm_head.weight
        torch.testing.assert_close(model(tokens), reference(tokens))


def test_etd_yarn_survives_materialization_past_original_context(monkeypatch):
    monkeypatch.setattr(RotaryEmbedding, "_yarn_cache", {})
    with torch.random.fork_rng(devices=[]):
        cfg = a8_20t_etd_tiny().model_spec.model
        with torch.device("meta"):
            model = cfg.build()
        model.to_empty(device="cpu")
        model.init_states()
        rotary = next(layer for layer in model.modules() if isinstance(layer, RotaryEmbedding))
        cos, sin = rotary(512, torch.device("cpu"))
    angles = torch.tensor([256.0, 511.0 / 4])
    torch.testing.assert_close(cos[[256, 511], 0], angles.cos())
    torch.testing.assert_close(sin[[256, 511], 0], angles.sin())


def test_sequence_slices_preserve_document_targets_positions_and_hash_history():
    from torchtitan_npu.models.a8.model_a import ModelAGeometry, _engram_ids
    from torchtitan_npu.models.a8.parallel import sequence_slice

    class Axis:
        def __init__(self, rank):
            self.rank = rank

        def size(self):
            return 2

        def get_local_rank(self):
            return self.rank

    tokens = torch.tensor([[3, 11, 2, 19, 5, 9, 0, 7], [1, 5, 6, 4, 2, 17, 7, 3]])
    labels = F.pad(tokens[:, 1:], (0, 1), value=-100)
    positions = torch.arange(8).expand_as(tokens)
    cfg = ModelAGeometry.tiny()
    full_ids = _engram_ids(cfg, tokens)
    for part in range(4):
        local, targets, kwargs = sequence_slice(
            tokens, labels, {"positions": positions}, cp_mesh=Axis(part // 2), tp_mesh=Axis(part % 2)
        )
        begin = 2 * part
        torch.testing.assert_close(targets, labels[:, begin : begin + 2])
        torch.testing.assert_close(kwargs["positions"], positions[:, begin : begin + 2])
        if part < 3:
            torch.testing.assert_close(targets[:, -1], tokens[:, begin + 2])
        else:
            assert (targets[:, -1] == -100).all()
        history = kwargs.get("engram_prefix", local[:, :0])
        actual_ids = _engram_ids(cfg, torch.cat((history, local), dim=1))
        torch.testing.assert_close(actual_ids[:, :, -2:], full_ids[:, :, begin : begin + 2])
