# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Joint-graph Host Engram gradients and sparse updates against eager training."""

import copy

import pytest
import torch
from torchtitan.experiments.graph_trainer.make_fx_tracer import minimal_fx_tracer, run_traced

from tests.unit_tests.models.deepseek_v4_1.preprocess_utils import tiny_graph_v41_model
from tests.unit_tests.models.deepseek_v4_1.test_engram import _build_engram
from torchtitan_npu.extensions.torchtitan.experiments.graph_trainer.whole_graph_benchmark import _preserve_model_state

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("with_image", [False, True], ids=["text", "image"])
@pytest.mark.parametrize(
    "hidden_grad,freeze_scale",
    [(True, False), (True, True), (False, False)],
    ids=["hidden-anchor", "hidden-anchor-frozen-gate", "gate-fallback"],
)
def test_joint_graph_sparse_updates_match_eager(with_image, hidden_grad, freeze_scale):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        eager = _build_engram()
        if freeze_scale:
            eager.gate.q_weight.requires_grad_(False)
        graph = copy.deepcopy(eager)
        eager_optim = torch.optim.SparseAdam([eager.table.weight], lr=0.05)
        graph_optim = torch.optim.SparseAdam([graph.table.weight], lr=0.05)
        graph.table.enable_graph_training()
        tokens, positions = torch.tensor([4, 4, 5, 4]), torch.arange(4)
        image_mask = torch.tensor([False, True, False, False]) if with_image else None
        hidden = torch.randn(4, 4, 8, requires_grad=hidden_grad)

        def joint(x, input_ids, pos):
            output = graph(x, input_ids, pos, image_mask=image_mask)
            parameters = [p for p in graph.parameters() if p.requires_grad]
            targets = [x, *parameters] if hidden_grad else parameters
            return output, torch.autograd.grad(output.square().mean(), targets)

        traced = minimal_fx_tracer(joint, module=graph)(hidden, tokens, positions)
        assert graph.table.pending_sparse_grad() is None
        assert any(
            node.target == torch.ops.torchtitan_npu.host_engram_lookup_backward.default
            for node in traced.gm.graph.nodes
        )
        traced.gm.graph.eliminate_dead_code()
        traced.gm.recompile()
        replay = run_traced(traced, module=graph)
        for step in range(3):
            x = (hidden.detach() + step / 8).requires_grad_(hidden_grad)
            reference = eager(x, tokens, positions, image_mask=image_mask)
            reference.square().mean().backward()
            output, gradients = replay(x, tokens, positions)
            torch.testing.assert_close(output, reference, atol=0, rtol=0)
            expected_gradients = [p.grad for p in eager.gate.parameters() if p.requires_grad]
            if hidden_grad:
                expected_gradients.insert(0, x.grad)
            for actual, expected in zip(gradients, expected_gradients, strict=True):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            torch.testing.assert_close(
                graph.table.pending_sparse_grad().to_dense(),
                eager.table.pending_sparse_grad().to_dense(),
                atol=0,
                rtol=0,
            )
            assert graph.table.weight.grad is None
            for module, optimizer in ((eager, eager_optim), (graph, graph_optim)):
                module.table.prepare_sparse_optimizer_step()
                optimizer.step()
                module.table.clear_sparse_gradient()
                module.zero_grad(set_to_none=True)
            torch.testing.assert_close(graph.table.weight, eager.table.weight, atol=0, rtol=0)


def test_graph_lookup_reuses_hidden_anchor_without_reading_gate_weight_twice(monkeypatch):
    from torchtitan_npu.models.deepseek_v4_1.engram import core

    engram = _build_engram()
    engram.table.enable_graph_training()
    q_weight = engram.gate.q_weight
    original_local_tensor = core._local_tensor
    reads = []

    def counted_local_tensor(value):
        if value is q_weight:
            reads.append(value)
        return original_local_tensor(value)

    monkeypatch.setattr(core, "_local_tensor", counted_local_tensor)
    hidden = torch.randn(4, 4, 8, requires_grad=True)
    engram(hidden, torch.tensor([4, 4, 5, 4]), torch.arange(4)).square().mean().backward()
    assert len(reads) == 1
    assert engram.table.pending_sparse_grad() is not None


def test_calibration_restores_existing_pending_sparse_gradient():
    engram = _build_engram()
    engram.table.accumulate_sparse_gradient(torch.tensor([1]), torch.ones(1, engram.table.embedding_dim))
    pending = engram.table.pending_sparse_grad()
    with pytest.raises(RuntimeError, match="candidate failed"), _preserve_model_state(engram):
        engram.table.accumulate_sparse_gradient(torch.tensor([2]), torch.ones(1, engram.table.embedding_dim))
        raise RuntimeError("candidate failed")
    assert engram.table.pending_sparse_grad() is pending


def test_graph_root_replays_two_microbatches_and_accumulates_host_sparse_updates(monkeypatch):
    graph = tiny_graph_v41_model(monkeypatch)
    eager = copy.deepcopy(graph)
    graph_engrams = [graph.layers[str(layer)].engram for layer in (1, 14)]
    eager_engrams = [eager.layers[str(layer)].engram for layer in (1, 14)]
    graph_optim = torch.optim.SparseAdam([module.table.weight for module in graph_engrams], lr=0.05)
    eager_optim = torch.optim.SparseAdam([module.table.weight for module in eager_engrams], lr=0.05)
    for module in graph_engrams:
        module.table.enable_graph_training()
    tokens, positions = torch.tensor([4, 4, 5, 4]), torch.arange(4)
    hidden = (torch.arange(128.0).reshape(4, 4, 8) / 64).requires_grad_()

    def joint(x, input_ids, pos):
        output = sum(module(x, input_ids, pos) for module in graph_engrams)
        parameters = [
            parameter
            for engram_module in graph_engrams
            for parameter in engram_module.gate.parameters()
            if parameter.requires_grad
        ]
        return output, torch.autograd.grad(output.square().mean(), [x, *parameters])

    traced = minimal_fx_tracer(joint, module=graph)(hidden, tokens, positions)
    replay = run_traced(traced, module=graph, _validate_runtime=True)
    names = tuple(name for name, _ in graph.named_buffers())
    assert not any("_pending_sparse_grad" in name for name in traced.state_fqns)
    for microbatch in range(2):
        eager.zero_grad(set_to_none=True)
        x = (hidden.detach() + microbatch / 8).requires_grad_()
        expected_x = x.detach().clone().requires_grad_()
        expected = sum(module(expected_x, tokens, positions) for module in eager_engrams)
        expected.square().mean().backward()
        output, gradients = replay(x, tokens, positions)

        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        expected_gradients = [expected_x.grad]
        expected_gradients.extend(
            parameter.grad
            for module in eager_engrams
            for parameter in module.gate.parameters()
            if parameter.requires_grad
        )
        for actual, reference in zip(gradients, expected_gradients, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        assert tuple(name for name, _ in graph.named_buffers()) == names
        for actual, reference in zip(graph_engrams, eager_engrams, strict=True):
            pending = actual.table.pending_sparse_grad()
            assert pending is actual.table._buffers["_pending_sparse_grad"]
            torch.testing.assert_close(
                pending.to_dense(), reference.table.pending_sparse_grad().to_dense(), rtol=0, atol=0
            )

    for modules, optimizer in ((graph_engrams, graph_optim), (eager_engrams, eager_optim)):
        for module in modules:
            module.table.prepare_sparse_optimizer_step()
            torch.testing.assert_close(
                module.table.weight.grad.to_dense(), module.table.pending_sparse_grad().to_dense(), rtol=0, atol=0
            )
        optimizer.step()
    for actual, reference in zip(graph_engrams, eager_engrams, strict=True):
        torch.testing.assert_close(actual.table.weight, reference.table.weight, rtol=0, atol=0)


@pytest.mark.parametrize("multimodal", [False, True], ids=["text", "image"])
def test_graph_buffer_view_preserves_other_owners_aliases_and_cpu_sparse_state(monkeypatch, multimodal):
    model = tiny_graph_v41_model(monkeypatch, multimodal=multimodal)
    table = model.layers["1"].engram.table
    table.enable_graph_training()
    table.accumulate_sparse_gradient(torch.tensor([1]), torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
    pending = table.pending_sparse_grad()
    model.register_buffer("_pending_sparse_grad", torch.tensor(9.0))
    model.buffer_observer = torch.nn.Module()
    model.buffer_observer.register_buffer("_pending_sparse_grad", torch.tensor(7.0))
    model.buffer_observer.register_buffer("sparse_snapshot", pending)
    model.buffer_observer.register_buffer("sparse_alias", pending)
    model.table_alias = table

    for prefix in ("", "root.nested"):
        base = prefix + "." if prefix else ""
        buffers = dict(model.named_buffers(prefix=prefix))
        assert base + "layers.1.engram.table._pending_sparse_grad" not in buffers
        assert base + "table_alias._pending_sparse_grad" not in buffers
        assert buffers[base + "_pending_sparse_grad"] is model._buffers["_pending_sparse_grad"]
        assert buffers[base + "buffer_observer._pending_sparse_grad"] is model.buffer_observer._pending_sparse_grad
        assert buffers[base + "buffer_observer.sparse_snapshot"] is pending
        assert base + "buffer_observer.sparse_alias" not in buffers
        duplicates = dict(model.named_buffers(prefix=prefix, remove_duplicate=False))
        assert duplicates[base + "buffer_observer.sparse_alias"] is pending
        direct = dict(model.named_buffers(prefix=prefix, recurse=False))
        assert direct.keys() == {base + "_pending_sparse_grad"}
        assert direct[base + "_pending_sparse_grad"] is model._buffers["_pending_sparse_grad"]

    model.bfloat16()
    assert table.pending_sparse_grad() is pending
    assert table._buffers["_pending_sparse_grad"] is pending
    assert pending.device.type == "cpu" and pending.dtype == torch.float32
    assert "layers.1.engram.table._pending_sparse_grad" not in dict(model.named_buffers())


def test_graph_root_calibration_restores_sparse_state_hidden_from_graph_inputs(monkeypatch):
    model = tiny_graph_v41_model(monkeypatch)
    table = model.layers["1"].engram.table
    table.enable_graph_training()
    table.accumulate_sparse_gradient(torch.tensor([1]), torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
    pending = table.pending_sparse_grad()
    assert "layers.1.engram.table._pending_sparse_grad" not in dict(model.named_buffers())

    with pytest.raises(RuntimeError, match="candidate failed"), _preserve_model_state(model):
        table.accumulate_sparse_gradient(torch.tensor([2]), torch.tensor([[4.0, 3.0, 2.0, 1.0]]))
        raise RuntimeError("candidate failed")

    assert table.pending_sparse_grad() is pending
    assert table._buffers["_pending_sparse_grad"] is pending
    torch.testing.assert_close(pending.indices(), torch.tensor([[1]]), rtol=0, atol=0)
    torch.testing.assert_close(pending.values(), torch.tensor([[1.0, 2.0, 3.0, 4.0]]), rtol=0, atol=0)


def test_graph_root_named_buffers_skips_lazy_coo_materialization(monkeypatch):
    model = tiny_graph_v41_model(monkeypatch)
    table = model.layers["1"].engram.table
    table.enable_graph_training()
    table.accumulate_sparse_gradient(torch.tensor([1]), torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
    table.accumulate_sparse_gradient(torch.tensor([2]), torch.tensor([[4.0, 3.0, 2.0, 1.0]]))

    buffers = dict(model.named_buffers())

    assert "layers.1.engram.table._pending_sparse_grad" not in buffers
    assert table._host_buffers()._raw_get("_pending_sparse_grad") is None
