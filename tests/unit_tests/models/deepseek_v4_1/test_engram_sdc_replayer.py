# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from torchtitan.experiments.graph_trainer.common_utils import accumulate_param_grads_
from torchtitan.experiments.graph_trainer.make_fx_tracer import minimal_fx_tracer, run_traced
from torchtitan.observability.sdc_replayer import SDCReplayer, SDCReplayMismatch

from tests.unit_tests.models.deepseek_v4_1.preprocess_utils import tiny_graph_v41_model
from torchtitan_npu.models.deepseek_v4_1.engram.host import HostEngramTable


class _ToyEngramModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.table = HostEngramTable.Config(
            vocab_size=16,
            layer_id=1,
            ngram_orders=(2,),
            num_heads=1,
            head_vocab_sizes=(16,),
            embedding_dim=4,
            num_embeddings=16,
            require_token_id_map=False,
        ).build()
        self.proj = torch.nn.Linear(4, 2, bias=False)


def _run_ga2(model: _ToyEngramModel, rows: list[torch.Tensor], grads: list[torch.Tensor]) -> torch.Tensor:
    loss = torch.zeros((), dtype=torch.float32)
    for row_ids, grad_rows in zip(rows, grads, strict=True):
        model.table.accumulate_sparse_gradient(row_ids, grad_rows)
        out = model.proj(grad_rows).sum()
        out.backward()
        loss = loss + out.detach()
    return loss


@pytest.mark.parametrize("num_replays", [1, 2])
def test_sdc_replayer_restores_host_engram_sparse_grad(num_replays: int) -> None:
    torch.manual_seed(0)
    ref_model, replay_model = _ToyEngramModel(), _ToyEngramModel()
    replay_model.load_state_dict(ref_model.state_dict())

    rows = [torch.tensor([1, 3, 1], dtype=torch.int64), torch.tensor([3, 7], dtype=torch.int64)]
    grads = [
        torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.5, 1.5, 2.5, 3.5], [0.25, 0.5, 0.75, 1.0]]),
        torch.tensor([[2.0, 1.0, 0.5, 0.25], [3.0, 2.0, 1.0, 0.5]]),
    ]
    ref_loss = _run_ga2(ref_model, rows, grads)
    ref_sparse = ref_model.table.pending_sparse_grad()
    assert ref_sparse is not None

    replayer = SDCReplayer.Config(num_steps=1, num_replays=num_replays).build(
        modules=[replay_model],
        device=torch.device("cpu"),
    )

    calls = 0

    def execute() -> torch.Tensor:
        nonlocal calls
        calls += 1
        return _run_ga2(replay_model, rows, grads)

    loss = replayer.run_fwd_bwd(execute, step=1, get_loss=lambda v: v)
    replayed_sparse = replay_model.table.pending_sparse_grad()
    assert calls == 1 + num_replays
    assert torch.equal(loss, ref_loss)
    assert replayed_sparse is not None
    assert "table._pending_sparse_grad" not in replay_model.state_dict()
    assert torch.equal(replayed_sparse.indices(), ref_sparse.indices())
    assert torch.equal(replayed_sparse.values(), ref_sparse.values())

    replay_model.bfloat16()
    after_apply = replay_model.table.pending_sparse_grad()
    assert after_apply is not None
    assert after_apply.device.type == "cpu"
    assert after_apply.dtype == torch.float32
    assert torch.equal(after_apply.values(), ref_sparse.values())


def test_sdc_snapshot_interleaved_blocks_without_concatenating_values(monkeypatch):
    model = _ToyEngramModel()
    table = model.table
    replayer = SDCReplayer.Config(num_steps=1, num_replays=1).build(modules=[model], device=torch.device("cpu"))
    for rows in ([3, 7], [1, 3, 9], [2, 7]):
        ids = torch.tensor(rows)
        table.accumulate_sparse_gradient(ids, ids.float().unsqueeze(1).expand(-1, 4))
    original_cat = torch.cat

    def check_cat(tensors, *args, **kwargs):
        assert all(t.ndim == 1 for t in tensors), "SDC must not concatenate full gradient values"
        return original_cat(tensors, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "cat", check_cat)
        snapshot = replayer._state_provider.capture()
    table.scale_pending_sparse_grad(0.5)
    replayer._state_provider.restore(snapshot)
    pending = table.pending_sparse_grad()
    assert pending is not None and pending.is_coalesced()
    assert torch.equal(pending.indices(), torch.tensor([[1, 2, 3, 7, 9]]))
    expected = torch.tensor([1.0, 2.0, 6.0, 14.0, 9.0]).unsqueeze(1).expand(-1, 4)
    assert torch.equal(pending.values(), expected)
    assert table.pending_sparse_grad_squared_norm() == expected.square().sum()


def test_sdc_replayer_detects_corrupted_host_engram_sparse_grad() -> None:
    torch.manual_seed(0)
    model = _ToyEngramModel()
    rows = [torch.tensor([2, 5], dtype=torch.int64)]
    grads = [torch.tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])]

    replayer = SDCReplayer.Config(num_steps=1, num_replays=1).build(
        modules=[model],
        device=torch.device("cpu"),
    )

    calls = 0

    def execute() -> torch.Tensor:
        nonlocal calls
        calls += 1
        # Perturb one row's sparse gradient on replay while keeping loss and
        # dense grads bit-identical, matching upstream #6412 digest semantics.
        sparse_grad = grads[0].clone()
        if calls == 2:
            sparse_grad[0, 0] += 0.125
        model.table.accumulate_sparse_gradient(rows[0], sparse_grad)
        out = model.proj(grads[0]).sum()
        out.backward()
        return out.detach()

    with pytest.raises(SDCReplayMismatch, match=r"buffer:0:table\._pending_sparse_grad"):
        replayer.run_fwd_bwd(execute, step=1, get_loss=lambda v: v)


@pytest.mark.parametrize("corrupt", [False, True], ids=["restore-ga2", "detect-row-swap"])
def test_graph_root_sdc_preserves_registered_sparse_accumulation_across_microbatches(monkeypatch, corrupt):
    model = tiny_graph_v41_model(monkeypatch)
    engram = model.layers["1"].engram
    engram.table.enable_graph_training()
    weight = engram.gate.wkv.weight
    with torch.no_grad():
        weight[0, 0] = 0.25
    rows = [torch.tensor([1, 3, 1]), torch.tensor([3, 7])]
    values = [
        torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.5, 1.5, 2.5, 3.5], [0.25, 0.5, 0.75, 1.0]]),
        torch.tensor([[2.0, 1.0, 0.5, 0.25], [3.0, 2.0, 1.0, 0.5]]),
    ]

    def joint(gradient_rows):
        current_weight = engram.gate.wkv.weight
        loss = current_weight[0, 0] * gradient_rows.sum()
        return loss, torch.autograd.grad(loss, current_weight)[0]

    replay = run_traced(minimal_fx_tracer(joint, module=model)(values[0]), module=model, _validate_runtime=True)
    replayer = SDCReplayer.Config(num_steps=1, num_replays=2).build(modules=[model], device=torch.device("cpu"))
    calls = 0

    def execute():
        nonlocal calls
        calls += 1
        loss = torch.zeros(())
        for index, (row, value) in enumerate(zip(rows, values, strict=True)):
            sparse_value = value.flip(0) if corrupt and calls == 2 and index == 1 else value
            engram.table.accumulate_sparse_gradient(row, sparse_value)
            micro_loss, gradient = replay(value)
            accumulate_param_grads_([weight], [gradient])
            loss += micro_loss
        return loss

    if corrupt:
        with pytest.raises(SDCReplayMismatch, match=r"buffer:0:layers\.1\.engram\.table\._pending_sparse_grad"):
            replayer.run_fwd_bwd(execute, step=1, get_loss=lambda value: value)
        return

    loss = replayer.run_fwd_bwd(execute, step=1, get_loss=lambda value: value)
    assert calls == 3
    torch.testing.assert_close(loss, torch.tensor(7.6875), rtol=0, atol=0)
    expected_gradient = torch.zeros_like(weight)
    expected_gradient[0, 0] = 30.75
    torch.testing.assert_close(weight.grad, expected_gradient, rtol=0, atol=0)
    sparse = engram.table.pending_sparse_grad()
    assert sparse is engram.table._buffers["_pending_sparse_grad"]
    assert "layers.1.engram.table._pending_sparse_grad" not in dict(model.named_buffers())
    torch.testing.assert_close(sparse.indices(), torch.tensor([[1, 3, 7]]), rtol=0, atol=0)
    torch.testing.assert_close(
        sparse.values(),
        torch.tensor([[1.25, 2.5, 3.75, 5.0], [2.5, 2.5, 3.0, 3.75], [3.0, 2.0, 1.0, 0.5]]),
        rtol=0,
        atol=0,
    )
