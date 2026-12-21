# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU parity against the pinned workload-collection Omni reference models.

Set OMNI_REFERENCE_DIR to the omni100t directory checked out at
ZhanluModelSim/workload-collection commit 31d293db1e4a5d1406dbed1bb56eadc932844e4e.
Place the 2030 architecture reference model_100t_dsa.py next to them. Every
reference is checked against its SHA-256 digest. Tests do not use the network.
"""

import hashlib
import importlib.util
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from torchtitan_npu.models.omni100t import config_registry

_REFERENCES = {
    "omni100t_v3_tiny": (
        "model-omni-100T-v3.py",
        "393ac8361faaaf985548bcd352ebea793b1cc56d89cb1a9e7b8d8c35150df86d",
    ),
    "omni20t_tiny": (
        "model-omni20T.py.py",
        "7300ea9b34f178ec878aa8caf4694c2dfdbb85856e4f516984282f5d26da653f",
    ),
    "omni100t_dsa_tiny": (
        "model_100t_dsa.py",
        "79019c6d6de43596c82fb60f967e649f672676f2dc39d5ecc804da354cc91358",
    ),
}


def _reference_key(name):
    return name.replace("mtp_layers.", "mtp.", 1) if name.startswith("mtp_layers.") else name


@pytest.fixture(scope="module", params=tuple(_REFERENCES))
def reference_model(request):
    yield from _load_reference(request.param)


def _load_reference(preset):
    reference_dir = os.environ.get("OMNI_REFERENCE_DIR")
    if reference_dir is None:
        pytest.skip("set OMNI_REFERENCE_DIR to the directory with the pinned Omni references")
    filename, sha = _REFERENCES[preset]
    path = Path(reference_dir) / filename
    if not path.is_file():
        pytest.skip(f"reference file not supplied: {filename}")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, f"unexpected reference source: {path}"
    spec = importlib.util.spec_from_file_location(f"omni_parity_{preset}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        import sys

        patch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        yield preset, module


@pytest.mark.parametrize(("batch", "seq", "seed"), [(1, 4, 44), (1, 8, 41), (2, 24, 42), (1, 33, 43)])
def test_omni_matches_cpu_reference(reference_model, batch, seq, seed):
    preset, reference = reference_model
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        expected_model = reference.Omni100TForCausalLM(reference.Omni100TConfig.tiny()).train()
        config = getattr(config_registry, preset)()
        model = config.model_spec.model.build().train()
        loss_fn = config.loss.build(compile_config=config.compile)
        ref_state = expected_model.state_dict()
        model.load_state_dict({name: ref_state[_reference_key(name)] for name in model.state_dict()})
        tokens = torch.randint(0, expected_model.cfg.vocab_size, (batch, seq))
    ref_labels = tokens.clone()
    if batch > 1:
        ref_labels[1, 4] = -100
    if preset == "omni100t_dsa_tiny":
        from torchtitan_simulator.compat.omni100t import document_labels

        labels = document_labels(ref_labels)
    else:
        labels = torch.full_like(ref_labels, -100)
        labels[:, :-1] = ref_labels[:, 1:]

    expected = expected_model(tokens, n_loops=2, labels=ref_labels)
    logits = model(tokens)
    loss, _ = loss_fn(logits, labels, global_valid_tokens=(labels != -100).sum())
    torch.testing.assert_close(logits[0], expected["logits"], rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(loss, expected["loss"], rtol=2e-6, atol=2e-6)

    expected["loss"].backward()
    loss.backward()
    expected_params = dict(expected_model.named_parameters())
    for name, param in model.named_parameters():
        expected_grad = expected_params[_reference_key(name)].grad
        if expected_grad is None:
            assert param.grad is None, name
        else:
            assert param.grad is not None, name
            torch.testing.assert_close(param.grad, expected_grad, rtol=2e-4, atol=2e-6, msg=name)


def test_omni_loss_normalizes_uneven_ranks_by_each_heads_global_valid_target_count(monkeypatch):
    loss_fn = config_registry.Omni100TLoss(config_registry.Omni100TLoss.Config(mtp_weight=0.3))
    labels = torch.tensor([[0, -100, 1, 2, -100], [-100, 2, -100, -100, -100]])
    generator = torch.Generator().manual_seed(23)
    logits = tuple(torch.randn(2, length, 3, generator=generator, requires_grad=True) for length in (5, 3, 2))
    targets = (labels, labels[:, 1:4], labels[:, 2:4])
    main, mtp1, mtp2 = (
        F.cross_entropy(head.flatten(0, 1), target.flatten()) for head, target in zip(logits, targets, strict=True)
    )
    expected = main + 0.3 * (mtp1 + mtp2)
    expected_grad = torch.autograd.grad(expected, logits)

    monkeypatch.setattr(config_registry.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(config_registry.dist, "get_world_size", lambda: 2)
    observed = []

    def sum_counts(local_counts, *, extra_pg):
        observed.append(local_counts.tolist())
        return torch.tensor([3, 2])

    monkeypatch.setattr(config_registry, "dist_sum_tensor", sum_counts)
    rank_losses = [
        loss_fn(tuple(head[rank : rank + 1] for head in logits), labels[rank : rank + 1], global_valid_tokens=4)[0]
        for rank in range(2)
    ]
    assert observed == [[2, 2], [1, 0]]
    actual = sum(rank_losses)
    torch.testing.assert_close(actual, expected)
    for observed_grad, expected_head_grad in zip(torch.autograd.grad(actual, logits), expected_grad, strict=True):
        torch.testing.assert_close(observed_grad, expected_head_grad)


@pytest.mark.parametrize("absorb", [False, True])
def test_channel_dispatch_and_grouped_experts_match_individual_projections(absorb):
    from torchtitan_npu.models.omni100t.layers import ChannelDispatcher, MoE, Omni100TDsaGeometry

    cfg = Omni100TDsaGeometry()
    layer_config = ChannelDispatcher.Config(num_experts=8, top_k=2, absorb_router_scores=absorb)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        layer = MoE(cfg)
        x = torch.randn(4, 64, requires_grad=True)
        upstream = torch.randn_like(x)
    ids = torch.tensor([[3, 1], [3, 0], [7, 3], [7, 1]])
    widths = torch.tensor([[1, 4], [2, 1], [4, 3], [1, 2]])
    scores = torch.tensor([[0.3, 0.7], [0.6, 0.4], [0.1, 0.9], [0.5, 0.5]], requires_grad=True)
    layer.token_dispatcher = ChannelDispatcher(layer_config)
    actual, _ = layer._ep_experts(x, torch.cat((x, widths), dim=1), scores, ids, torch.tensor([1, 2, 0, 3, 0, 0, 0, 2]))
    rows = []
    for row in range(4):
        outputs = []
        for slot in range(2):
            expert = ids[row, slot]
            width = widths[row, slot] * 8
            token = x[row].bfloat16()
            gate = F.linear(token, layer.w_gate[expert, :width].bfloat16())
            up = F.linear(token, layer.w_up[expert, :width].bfloat16())
            hidden = F.silu(gate) * up
            if absorb:
                hidden = (hidden.float() * scores[row, slot]).bfloat16()
            value = F.linear(hidden, layer.w_down[expert, :, :width].bfloat16())
            outputs.append(value.float() if absorb else value.float() * scores[row, slot])
        rows.append(outputs[0] + outputs[1])
    expected = torch.stack(rows)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=2e-5)
    inputs = (x, scores, layer.w_gate, layer.w_up, layer.w_down)
    for got, want in zip(
        torch.autograd.grad(actual, inputs, upstream), torch.autograd.grad(expected, inputs, upstream), strict=True
    ):
        torch.testing.assert_close(got, want, rtol=0.03, atol=5e-4)


@pytest.fixture(scope="module")
def dsa_reference():
    yield from _load_reference("omni100t_dsa_tiny")


@pytest.mark.parametrize("preset", ["omni100t_dsa", "omni100t_dsa_host"])
def test_full_dsa_text_parameters_match_source(dsa_reference, preset):
    from torchtitan_simulator.config import SimulationConfig, build_meta_model, prepare_capture_config

    _, reference = dsa_reference
    cfg = reference.Omni100TConfig.reference_100t()
    assert not cfg.dynamic_depth
    # The one-pass text loss never enters encoders, draft, latent or loop modules.
    inactive = ("model.encoders.", "model.loop_inject.", "model.mod_gate.", "model.latent_in.", "drafter.")
    with torch.device("meta"):
        expected = reference.Omni100TForCausalLM(cfg)
    params = {
        name: (param.shape, param.dtype) for name, param in expected.named_parameters() if not name.startswith(inactive)
    }
    prepared = prepare_capture_config(
        SimulationConfig(config=preset, seq_len=2048, world_size=16384, expert_parallel_degree=128)
    )
    actual = build_meta_model(prepared)
    assert len(actual.layers) == cfg.n_layers == 192
    assert len(actual.mtp_layers) == cfg.mtp_depth == 2
    for index in range(cfg.n_layers):
        assert actual.config.geometry.kv_writer(index) == cfg.kv_writer(index)
        assert actual.config.geometry.is_global(index) == cfg.is_global(index)
    mapped = {
        _reference_key(name).replace("mem.table.weight", "mem.table"): (param.shape, param.dtype)
        for name, param in actual.named_parameters()
    }
    assert len(mapped) == len(list(actual.parameters()))
    assert mapped == params


def test_dsa_preserves_self_even_outside_topk(dsa_reference):
    _, reference = dsa_reference
    cfg = reference.Omni100TConfig.tiny()
    expected = reference.Omni100TForCausalLM(cfg).model.layers[3].attn
    actual = config_registry.omni100t_dsa_tiny().model_spec.model.build().model.layers[3].attn
    with torch.no_grad():
        expected.wq_idx.weight.fill_(1.0)
        expected.w_ih.weight.zero_()
        actual.load_state_dict(expected.state_dict())
        seq = cfg.dsa_top_k + 1
        x = torch.ones(1, seq, cfg.d_model)
        keys = torch.ones(1, seq, cfg.dsa_index_dim)
        keys[:, -1] = -1
        pos = torch.arange(seq)
        mask = actual._select(x, keys, pos)
        assert mask[0, -1].sum() == seq
        assert torch.equal(mask, expected._select(x, {"ik": keys}, pos))


@pytest.mark.parametrize("width", [16, 128])
def test_dsa_half_rotary_matches_reference_forward_and_gradient(width):
    from torchtitan_simulator.compat.omni100t import _rotary_factors

    from torchtitan_npu.models.omni100t.layers import rope

    pos = torch.arange(9)
    x = torch.linspace(-1, 1, 2 * 4 * 9 * width).view(2, 4, 9, width).requires_grad_()
    cos, sin = _rotary_factors(pos, width // 2, 10_000.0)
    assert cos.shape == sin.shape == (1, 1, 9, width)
    x1, x2 = x.chunk(2, dim=-1)
    result = cos * x + sin * torch.cat((-x2, x1), dim=-1)
    expected = rope(x, pos, 10_000.0)
    torch.testing.assert_close(result, expected)
    grad = x.flip(-1).detach()
    torch.testing.assert_close(torch.autograd.grad(result, x, grad)[0], torch.autograd.grad(expected, x, grad)[0])


@pytest.mark.parametrize("policy", ["full", "selective"])
def test_dsa_replay_matches_reference_loss_and_gradients(dsa_reference, policy, monkeypatch):
    from types import SimpleNamespace

    from torchtitan.distributed.activation_checkpoint import FullAC
    from torchtitan_simulator.compat.checkpoint import logical_named_parameters
    from torchtitan_simulator.compat.omni100t import document_labels
    from torchtitan_simulator.selective_ac import SimulatorSelectiveAC

    monkeypatch.setattr("torchtitan.distributed.activation_checkpoint._disable_dynamo_lru_cache", lambda: None)
    # No accelerator tensors participate in this CPU oracle.
    monkeypatch.setattr(torch.utils.checkpoint.DefaultDeviceType, "_default_device_type", "cpu")
    _, reference = dsa_reference
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(83)
        expected = reference.Omni100TForCausalLM(reference.Omni100TConfig.tiny()).train()
        config = config_registry.omni100t_dsa_tiny(num_mtp_layers=2)
        model = config.model_spec.model.build().train()
        ref_state = expected.state_dict()
        model.load_state_dict({name: ref_state[_reference_key(name)] for name in model.state_dict()})
        tokens = torch.randint(0, expected.cfg.vocab_size, (2, 13))
    config.model_spec.parallelize_fn(
        model,
        parallel_dims=SimpleNamespace(world_size=1, cp=1),
        training=config.training,
        parallelism=config.parallelism,
        compile_config=config.compile,
        ac_config=(FullAC if policy == "full" else SimulatorSelectiveAC).Config(),
        dump_folder="",
    )
    calls = []
    model.layers[3]._checkpoint_wrapped_module.register_forward_pre_hook(lambda *_: calls.append(1))
    labels = document_labels(tokens)
    loss_fn = config.loss.build(compile_config=config.compile)
    loss, _ = loss_fn(model(tokens), labels, global_valid_tokens=(labels != -100).sum())
    oracle = expected(tokens, n_loops=2, labels=tokens)["loss"]
    torch.testing.assert_close(loss, oracle, rtol=2e-6, atol=2e-6)
    loss.backward()
    oracle.backward()
    assert len(calls) == 2
    for index, layer in enumerate(model.layers):
        if hasattr(layer.ffn, "route_tau"):
            ref_ffn = expected.model.layers[index].ffn
            torch.testing.assert_close(layer.ffn.route_tau, ref_ffn.route_tau)
            torch.testing.assert_close(layer.ffn.route_bias, ref_ffn.route_bias)
    params = dict(expected.named_parameters())
    for name, param in logical_named_parameters(model):
        torch.testing.assert_close(param.grad, params[_reference_key(name)].grad, rtol=2e-4, atol=2e-6, msg=name)
