# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.utils.checkpoint import DefaultDeviceType
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.models.common import ComplexRoPE, RMSNorm

from torchtitan_npu.models.glm5_2.config_registry import glm5_2_full, glm5_2_smoke
from torchtitan_npu.models.glm5_2.model import Float32Linear
from torchtitan_npu.patches.torchtitan.models.common.aux_loss import AuxLoss


def test_full_registry_builds_official_main_trunk(monkeypatch):
    monkeypatch.setattr(AuxLoss, "_group_counts", defaultdict(int))
    trainer = glm5_2_full()
    config = trainer.model_spec.model
    assert trainer.model_spec.name == "glm5_2"
    assert (config.vocab_size, config.dim, len(config.layers)) == (154880, 6144, 78)
    assert config.max_seq_len == 1048576
    assert not config.enable_weight_tying and not config.mtp_layers
    owners = {0, 1, 2, *range(6, 75, 4)}
    assert {layer for layer, block in enumerate(config.layers) if block.attention.indexer is not None} == owners
    assert {layer for layer, block in enumerate(config.layers) if block.moe is None} == {0, 1, 2}
    for layer, block in enumerate(config.layers):
        attn = block.attention
        assert (attn.q_lora_rank, attn.kv_lora_rank, attn.n_heads) == (2048, 512, 64)
        assert (attn.qk_nope_head_dim, attn.qk_rope_head_dim, attn.v_head_dim) == (192, 64, 256)
        assert isinstance(attn.rope, ComplexRoPE.Config)
        assert attn.rope.theta == 8_000_000.0
        assert attn.inner_attention.index_topk == 2048
        assert (attn.inner_attention.indexer_loss is not None) == (layer in owners)
        if attn.indexer is not None:
            assert isinstance(attn.indexer.rope, ComplexRoPE.Config)
            assert (attn.indexer.index_n_heads, attn.indexer.index_head_dim, attn.indexer.k_norm.eps) == (32, 128, 1e-6)
            assert isinstance(attn.indexer.weights_proj, Float32Linear.Config)
        if block.moe is not None:
            router = block.moe.router
            assert (router.num_experts, router.top_k, router.score_func) == (256, 8, "sigmoid")
            assert router.route_norm and router.route_scale == 2.5
            assert router.num_expert_groups is None
            assert isinstance(router.gate, Float32Linear.Config)
    assert all(norm.eps == 1e-5 for _, norm, _, _ in config.traverse(RMSNorm.Config))

    config.update_from_config(config=trainer)
    with torch.device("meta"):
        model = config.build()
    assert sum(p.numel() for p in model.parameters()) == 743_377_000_704
    assert {int(name.split(".")[1]) for name, _ in model.named_parameters() if ".indexer." in name} == owners


def _prepare_cpu_step(monkeypatch, *, num_mtp_layers):
    config = glm5_2_smoke(num_mtp_layers=num_mtp_layers)
    config.parallelism.spmd_backend = "partial_dtensor"
    config.training.seq_len = 24
    config.model_spec.model.update_from_config(config=config)
    monkeypatch.setattr(AuxLoss, "_group_counts", defaultdict(int))
    monkeypatch.setattr(AuxLoss, "_step_denominator", None)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2718)
        model = config.model_spec.model.build()
        model.init_states()
    loss_fn = config.loss.build()
    if isinstance(loss_fn, ChunkedLossWrapper):
        loss_fn.set_lm_head(model.lm_head)
        model._skip_lm_head = True
    tokens = torch.arange(24).unsqueeze(0)
    positions = tokens % 20
    tokens, labels, kwargs = model.preprocess_inputs(
        {"input": tokens, "positions": positions},
        tokens + 1,
        parallel_dims=SimpleNamespace(cp_enabled=False),
        parallelism=config.parallelism,
        device=torch.device("cpu"),
    )
    denominator = torch.tensor(labels.numel())
    AuxLoss.set_step_denominator(denominator)
    return model, loss_fn, tokens, labels, kwargs, denominator


def test_native_reuse_keeps_selection_identity_and_checkpoint_gradients(monkeypatch):
    monkeypatch.setattr(DefaultDeviceType, "_default_device_type", "cpu")
    model, loss_fn, tokens, labels, kwargs, denominator = _prepare_cpu_step(monkeypatch, num_mtp_layers=0)
    parameters = dict(model.named_parameters())
    selected, used = {}, {}
    for layer_id, block in model.layers.items():
        layer = int(layer_id)
        if layer in (0, 1, 2, 6):

            def record_full(_module, args, output, layer=layer):
                assert len(args) == 3  # Full layers take no previous selection.
                selected[layer] = output[1]

            block.register_forward_hook(record_full)
        else:

            def record_shared(_module, args, layer=layer):
                used[layer] = args[3]

            block.register_forward_pre_hook(record_shared)

    def forward_backward():
        hidden = model(tokens, **kwargs)
        assert set(selected) == {0, 1, 2, 6}
        assert set(used) == {3, 4, 5}
        assert all(selection is selected[2] for selection in used.values())
        assert selected[2] is not selected[6]
        loss, _ = loss_fn(hidden, labels, denominator, positions=kwargs["positions"])
        loss.backward()
        gradients = {name: parameter.grad for name, parameter in parameters.items()}
        assert all(grad is not None and grad.isfinite().all() for grad in gradients.values())
        return hidden.detach(), gradients

    eager_hidden, eager_grads = forward_backward()
    model.zero_grad(set_to_none=True)
    selected.clear()
    used.clear()
    for key, layer in model.layers.items():
        model.layers[key] = checkpoint_wrapper(layer)
    replay_hidden, replay_grads = forward_backward()

    torch.testing.assert_close(replay_hidden, eager_hidden, rtol=0, atol=0)
    assert set(eager_grads) == set(replay_grads)
    for name in eager_grads:
        torch.testing.assert_close(replay_grads[name], eager_grads[name], rtol=0, atol=0, msg=name)


def test_single_mtp_layer_selects_from_its_own_query_and_uses_mtp_ce(monkeypatch):
    model, loss_fn, tokens, labels, kwargs, denominator = _prepare_cpu_step(monkeypatch, num_mtp_layers=1)
    selections = defaultdict(list)

    def collect(name):
        def record(_module, args, output):
            assert len(args) == 7
            selections[name].append(output[1])

        return record

    model.layers["6"].attention.inner_attention.register_forward_hook(collect("last"))
    model.mtp_layers[0].attention.inner_attention.register_forward_hook(collect("mtp"))
    logits = model(tokens, **kwargs)
    assert len(logits) == 2 and all(logit.shape == (1, 24, 2048) for logit in logits)
    assert len(selections["last"]) == len(selections["mtp"]) == 1
    assert selections["last"][0] is not selections["mtp"][0]

    loss, _ = loss_fn(logits, labels, denominator, positions=kwargs["positions"])
    # Position 19 is the end of the first document. Position 23 has no shifted target.
    shifted_queries = [*range(19), *range(20, 23)]
    main_ce = F.cross_entropy(logits[0][0], labels[0], reduction="sum")
    mtp_ce = F.cross_entropy(
        logits[1][0, shifted_queries], labels[0, [i + 1 for i in shifted_queries]], reduction="sum"
    )
    torch.testing.assert_close(loss, (main_ce + 0.3 * mtp_ce) / denominator)
    loss.backward()
    gradients = dict(model.named_parameters())
    assert gradients["mtp_layers.0.attention.indexer.wq_b.weight"].grad is not None
    assert gradients["mtp_layers.0.eh_proj.weight"].grad is not None


def test_router_and_indexer_weights_project_in_float32_under_autocast(monkeypatch):
    model, *_ = _prepare_cpu_step(monkeypatch, num_mtp_layers=0)
    projections = [model.layers["3"].moe.router.gate, model.layers["0"].attention.indexer.weights_proj]
    x = torch.arange(64, dtype=torch.bfloat16).reshape(1, 1, 64) / 16
    for projection in projections:
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            actual = projection(x)
        expected = F.linear(x.float(), projection.weight.float())
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_multistep_mtp_is_rejected():
    with pytest.raises(ValueError, match="zero or one MTP layer"):
        glm5_2_full(num_mtp_layers=2)
