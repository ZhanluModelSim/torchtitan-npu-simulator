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
    reference_dir = os.environ.get("OMNI_REFERENCE_DIR")
    if reference_dir is None:
        pytest.skip("set OMNI_REFERENCE_DIR to the directory with the pinned Omni references")
    preset = request.param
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


def test_channel_dispatch_and_grouped_experts_match_individual_projections():
    from torchtitan_npu.models.omni100t.layers import ChannelDispatcher, MoE, Omni100TDsaGeometry

    cfg = Omni100TDsaGeometry()
    dispatcher = ChannelDispatcher(ChannelDispatcher.Config(num_experts=8, top_k=2))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        layer = MoE(cfg)
        x = torch.randn(4, 64, requires_grad=True)
        upstream = torch.randn_like(x)
    ids = torch.tensor([[3, 1], [3, 0], [7, 3], [7, 1]])
    widths = torch.tensor([[1, 4], [2, 1], [4, 3], [1, 2]])
    scores = torch.tensor([[0.3, 0.7], [0.6, 0.4], [0.1, 0.9], [0.5, 0.5]], requires_grad=True)
    payload, counts, metadata = dispatcher.dispatch(
        torch.cat((x, widths), dim=1), scores, ids, torch.tensor([1, 2, 0, 3, 0, 0, 0, 2])
    )
    actual = dispatcher.combine(layer._grouped_experts(payload, counts), metadata, x)
    rows = []
    for row in range(4):
        outputs = []
        for slot in range(2):
            expert = ids[row, slot]
            width = widths[row, slot] * 8
            token = x[row].bfloat16()
            gate = F.linear(token, layer.w_gate[expert, :width].bfloat16())
            up = F.linear(token, layer.w_up[expert, :width].bfloat16())
            value = F.linear(F.silu(gate) * up, layer.w_down[expert, :, :width].bfloat16())
            outputs.append(value.float() * scores[row, slot])
        rows.append(outputs[0] + outputs[1])
    expected = torch.stack(rows)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=2e-5)
    inputs = (x, scores, layer.w_gate, layer.w_up, layer.w_down)
    for got, want in zip(
        torch.autograd.grad(actual, inputs, upstream), torch.autograd.grad(expected, inputs, upstream), strict=True
    ):
        torch.testing.assert_close(got, want, rtol=0.03, atol=5e-4)
