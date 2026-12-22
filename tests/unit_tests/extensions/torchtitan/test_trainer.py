# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import sys
import types
from typing import Any

import pytest
import torch
from torchtitan.distributed import utils as dist_utils

from torchtitan_npu.extensions.torchtitan import trainer as trainer_module


@pytest.mark.parametrize(
    "allow_hf32",
    [False, True],
    ids=("disabled", "enabled"),
)
def test_set_allow_hf32_updates_all_backends(monkeypatch, allow_hf32):
    fake_torch_npu = types.SimpleNamespace(
        npu=types.SimpleNamespace(
            matmul=types.SimpleNamespace(allow_hf32=None),
            conv=types.SimpleNamespace(allow_hf32=None),
            aclnn=types.SimpleNamespace(allow_hf32=None),
        )
    )
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)

    trainer_module.set_allow_hf32(allow_hf32)

    assert fake_torch_npu.npu.matmul.allow_hf32 is allow_hf32
    assert fake_torch_npu.npu.conv.allow_hf32 is allow_hf32
    assert fake_torch_npu.npu.aclnn.allow_hf32 is allow_hf32


@pytest.mark.parametrize("num_local_documents", [8, 128])
def test_document_flops_dp_reduction_does_not_overflow(monkeypatch, num_local_documents):
    sequence_length = 1_048_576
    flops_per_document = 88_127_871_029_084_160
    dp_degree = 16
    mesh = object()
    reduced = []

    def sum_over_dp(totals, batch_mesh, extra_pg=None):
        assert batch_mesh is mesh
        assert extra_pg is None
        assert totals.dtype == torch.int64
        reduced.append(totals * dp_degree)
        return reduced[-1]

    monkeypatch.setattr(dist_utils, "dist_sum_tensor", sum_over_dp)
    trainer: Any = object.__new__(trainer_module.TrainerEx)
    trainer.config = types.SimpleNamespace(training=types.SimpleNamespace(seq_len=sequence_length))
    trainer.model_config = types.SimpleNamespace(
        attention_flops_for_documents=lambda lengths: len(lengths) * flops_per_document
    )
    trainer.metrics_processor = types.SimpleNamespace(
        time_last_log=0.0,
        should_log=lambda step: True,
        num_flops_per_token=100 + flops_per_document // sequence_length,
    )
    trainer.parallel_dims = types.SimpleNamespace(dp_enabled=True, get_mesh={"batch": mesh}.__getitem__)
    trainer.gradient_accumulation_steps = num_local_documents
    trainer.num_pipeline_parallel_microbatches = trainer.step = 1
    trainer.device = "cpu"
    trainer._window_attention_flops = trainer._window_flops_tokens = 0
    trainer._flops_window_started_at = trainer.metrics_processor.time_last_log
    trainer._parameter_flops_per_token = None

    labels = torch.empty((1, sequence_length), device="meta")
    for _, actual_labels in trainer.step_batches(iter([({}, labels)] * num_local_documents)):
        assert actual_labels is labels

    assert len(reduced) == 1
    assert dp_degree * num_local_documents * flops_per_document > torch.iinfo(torch.int64).max
    expected_flops_per_token = 100 + flops_per_document // sequence_length
    assert 0 <= expected_flops_per_token - trainer.metrics_processor.num_flops_per_token <= 1


def test_trainer_counts_packed_flops_in_the_current_dp_window(monkeypatch):
    cost = 10**17

    def estimate_attention(document_lengths):
        return sum(length * (length + 1) // 2 for length in document_lengths) * cost

    mesh = object()
    reductions = []

    def sum_over_dp(totals, mesh_arg, extra_pg=None):
        assert mesh_arg is mesh and extra_pg is None
        assert totals.dtype == torch.int64
        reductions.append(totals)
        return totals * 8

    monkeypatch.setattr(dist_utils, "dist_sum_tensor", sum_over_dp)
    trainer: Any = object.__new__(trainer_module.TrainerEx)
    trainer.metrics_processor = types.SimpleNamespace(time_last_log=0.0, should_log=lambda step: step % 6 == 0)
    trainer.model_config = types.SimpleNamespace(attention_flops_for_documents=estimate_attention)
    trainer.parallel_dims = types.SimpleNamespace(dp_enabled=True, get_mesh={"batch": mesh}.__getitem__)
    trainer.device = "cpu"
    trainer.gradient_accumulation_steps = trainer.num_pipeline_parallel_microbatches = 1
    trainer._flops_window_started_at = 0.0
    trainer._window_attention_flops = trainer._window_flops_tokens = 0
    trainer._parameter_flops_per_token = 100

    def consume(step, positions):
        trainer.step = step
        labels = torch.zeros((1, 6), dtype=torch.long)
        inputs = {"positions": torch.tensor([positions])}
        actual_inputs, actual_labels = next(trainer.step_batches(iter([(inputs, labels)])))
        assert actual_inputs is inputs
        assert actual_labels is labels

    consume(4, [0, 1, 2, 3, 4, 5])
    # Validation closes the earlier window before step 5.
    trainer.metrics_processor.time_last_log = 1.0
    consume(5, [0, 1, 2, 0, 1, 2])
    assert not reductions
    consume(6, [0, 1, 2, 3, 4, 5])
    assert len(reductions) == 1
    assert 8 * (12 + 21) * cost > torch.iinfo(torch.int64).max
    assert trainer.metrics_processor.num_flops_per_token == 100 + (12 + 21) * cost // 12


def test_trainer_fsdp_keep_unsharded_across_ga_and_generic_root(monkeypatch):
    from torch.distributed.fsdp import FSDPModule

    from torchtitan_npu.config.configs import TrainingConfig

    class _FakeFSDP(torch.nn.Module, FSDPModule):
        def __new__(cls, *args: Any, **kwargs: Any):
            return object.__new__(cls)

        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name
            self.calls: list[bool] = []

        def set_reshard_after_backward(self, reshard_after_backward: bool) -> None:
            self.calls.append(reshard_after_backward)

    block0, block1, emb = _FakeFSDP("b0"), _FakeFSDP("b1"), _FakeFSDP("emb")
    child_fsdp = _FakeFSDP("b0_child")
    block0.child = child_fsdp
    emb_child = _FakeFSDP("emb_child")
    emb.child = emb_child
    transformer_model = types.SimpleNamespace(layers={"0": block0, "1": block1}, tok_embeddings=emb)
    root_fsdp_model = _FakeFSDP("root")

    trainer: Any = object.__new__(trainer_module.TrainerEx)
    trainer.config = types.SimpleNamespace(
        training=TrainingConfig(fsdp_keep_unsharded_across_ga=True, skip_guard_eval_after_step=0)
    )
    trainer.model_parts = [transformer_model, root_fsdp_model]
    trainer.gradient_accumulation_steps = 3
    trainer.anticipatory_schedule = None
    trainer.activation_offload = None
    trainer._sdc = types.SimpleNamespace(finalize_sdc_step=lambda: None)
    trainer._ga_mb_idx = 0

    monkeypatch.setattr(trainer_module.Trainer, "forward_backward_step", lambda self, *a, **kw: "ok")
    for _ in range(3):
        assert trainer.forward_backward_step() == "ok"

    assert block0.calls == [False, False, True]
    assert child_fsdp.calls == [False, False, True]
    assert block1.calls == [False, False, True]
    assert emb.calls == [False, False, True]
    assert emb_child.calls == []
    assert root_fsdp_model.calls == [False, False, True]
    assert trainer._ga_mb_idx == 0


def test_trainer_skip_guard_eval_after_step_scopes_train_step(monkeypatch):
    from torchtitan_npu.config.configs import TrainingConfig

    with pytest.raises(ValueError, match="skip_guard_eval_after_step must be >= 0"):
        TrainingConfig(skip_guard_eval_after_step=-1)

    events: list[str] = []

    class _FakeStance:
        def __init__(self, stance: str, *, skip_guard_eval_unsafe: bool = False) -> None:
            events.append(f"init:{stance}:{skip_guard_eval_unsafe}")

        def __enter__(self) -> None:
            events.append("enter")

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            events.append("exit")

    should_fail = {"flag": False}

    def _fake_train_step(self, batches):
        events.append("train_step")
        if should_fail["flag"]:
            raise RuntimeError("boom")
        return "step_done"

    monkeypatch.setattr(torch.compiler, "set_stance", _FakeStance)
    monkeypatch.setattr(trainer_module.Trainer, "train_step", _fake_train_step)

    trainer: Any = object.__new__(trainer_module.TrainerEx)
    trainer.config = types.SimpleNamespace(training=TrainingConfig(skip_guard_eval_after_step=2))
    trainer.anticipatory_schedule = None
    trainer.model_config = None
    trainer._ga_mb_idx = 1
    trainer._completed_train_steps = 0
    trainer._guard_skip_logged = False

    # Steps 1 and 2 run without skip_guard_eval_unsafe.
    trainer._run_upstream_train_step(iter(()))
    assert trainer._ga_mb_idx == 0
    trainer._run_upstream_train_step(iter(()))
    assert events == ["train_step", "train_step"]

    # Step 3 scopes set_stance strictly around train_step and restores on exit.
    events.clear()
    trainer._run_upstream_train_step(iter(()))
    assert events == ["init:default:True", "enter", "train_step", "exit"]

    # Exceptions inside train_step still exit the stance context cleanly.
    events.clear()
    should_fail["flag"] = True
    with pytest.raises(RuntimeError, match="boom"):
        trainer._run_upstream_train_step(iter(()))
    assert events == ["init:default:True", "enter", "train_step", "exit"]
    assert trainer._completed_train_steps == 3


def test_trainer_hooks_tolerate_missing_config_on_partial_instance(monkeypatch):
    trainer: Any = object.__new__(trainer_module.TrainerEx)
    trainer.anticipatory_schedule = None
    trainer.activation_offload = None
    trainer._sdc = types.SimpleNamespace(finalize_sdc_step=lambda: None)
    monkeypatch.setattr(trainer_module.Trainer, "forward_backward_step", lambda self, *a, **kw: "ok")
    monkeypatch.setattr(trainer_module.Trainer, "train_step", lambda self, batches: "step_done")

    assert trainer.forward_backward_step() == "ok"
    assert trainer._run_upstream_train_step(iter(())) == "step_done"
