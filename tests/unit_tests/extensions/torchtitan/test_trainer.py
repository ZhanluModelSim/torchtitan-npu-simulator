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
