# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in LICENSE.

import subprocess
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch


def test_ft_trainer_config_and_npu_lifecycle():
    program = """
from unittest.mock import Mock, patch
import torch
from torchtitan.config import ConfigManager

from torchtitan_npu.extensions.torchtitan.experiments.torchft import trainer as module
from torchtitan_npu.extensions.torchtitan import trainer as npu_trainer
from torchtitan_npu.models.deepseek_v4.config_registry import deepseek_v4_flash, deepseek_v4_flash_8p_torchft

def make_config():
    return ConfigManager().parse_args([
        '--module', 'torchtitan_npu.models.deepseek_v4',
        '--config', 'deepseek_v4_flash_8p_torchft',
        '--fault-tolerance.group-size', '2',
        '--fault-tolerance.min-replica-size', '2',
        '--fault-tolerance.replica-id', '0',
        '--fault-tolerance.process-group-timeout-ms', '123456',
    ])

config = make_config()
assert isinstance(config, module.FaultTolerantTrainerEx.Config)
assert config.fault_tolerance.group_size == 2
assert config.fault_tolerance.min_replica_size == 2
assert config.fault_tolerance.replica_id == 0
assert config.fault_tolerance.process_group_timeout_ms == 123456
assert config.checkpoint.enable and config.checkpoint.enable_ft_dataloader_checkpoints
assert config.model_spec.model.n_layers == 4
assert config.parallelism.expert_parallel_degree == 4
assert config.parallelism.data_parallel_shard_degree == 4
assert isinstance(config.profiler, npu_trainer.CANNProfiler.Config)

full_config = ConfigManager().parse_args([
    '--module', 'torchtitan_npu.models.deepseek_v4',
    '--config', 'deepseek_v4_flash_torchft',
])
assert isinstance(full_config, module.FaultTolerantTrainerEx.Config)
assert full_config.model_spec.model.n_layers == 43
assert full_config.model_spec.model.layers[2].moe.num_experts == 256
assert full_config.parallelism.data_parallel_shard_degree == 64
assert full_config.parallelism.expert_parallel_degree == 64
assert full_config.checkpoint.enable_ft_dataloader_checkpoints
base_config = deepseek_v4_flash()
assert full_config.optimizer.param_groups == base_config.optimizer.param_groups
module.FaultTolerantTrainerEx._validate_supported_config(full_config)

small_expert_config = ConfigManager().parse_args([
    '--module', 'torchtitan_npu.models.deepseek_v4',
    '--config', 'deepseek_v4_flash_43layers_16experts_torchft',
])
assert isinstance(small_expert_config, module.FaultTolerantTrainerEx.Config)
assert small_expert_config.model_spec.model.layers[2].moe.num_experts == 16
assert small_expert_config.parallelism.expert_parallel_degree == 16
module.FaultTolerantTrainerEx._validate_supported_config(small_expert_config)

hsdp_config = ConfigManager().parse_args([
    '--module', 'torchtitan_npu.models.deepseek_v4',
    '--config', 'deepseek_v4_flash_43layers_16experts_torchft',
    '--parallelism.data-parallel-shard-degree', '4',
    '--parallelism.data-parallel-replicate-degree', '2',
    '--parallelism.expert-parallel-degree', '4',
    '--parallelism.extensions.disable-expert-replication',
])
assert isinstance(hsdp_config, module.FaultTolerantTrainerEx.Config)
assert hsdp_config.parallelism.extensions.disable_expert_replication
module.FaultTolerantTrainerEx._validate_supported_config(hsdp_config)

def set_path(root, path, value):
    target = root
    parts = path.split('.')
    for part in parts[:-1]:
        target = getattr(target, part)
    setattr(target, parts[-1], value)

unsupported = (
    ('checkpoint.enable', False, 'requires checkpoint'),
    ('checkpoint.enable_ft_dataloader_checkpoints', False, 'requires checkpoint'),
    ('model_spec.flavor', 'deepseek_v4_dense', 'DeepSeek-V4 Flash'),
    ('parallelism.data_parallel_replicate_degree', 2, 'disable_expert_replication is enabled'),
    ('parallelism.data_parallel_shard_degree', 1, 'requires both FSDP'),
    ('parallelism.expert_parallel_degree', 1, 'requires both FSDP'),
    ('parallelism.tensor_parallel_degree', 2, 'FSDP+EP only'),
)
for path, value, message in unsupported:
    candidate = deepseek_v4_flash_8p_torchft()
    set_path(candidate, path, value)
    with patch.object(module.TrainerEx, '__init__') as initialize:
        try:
            module.FaultTolerantTrainerEx(candidate)
        except ValueError as error:
            assert message in str(error)
        else:
            raise AssertionError(f'accepted unsupported TorchFT configuration: {path}={value!r}')
        initialize.assert_not_called()

initialize_ft = Mock()
def initialize_once(trainer, cfg):
    initialize_ft(cfg)
    trainer.model_parts = []
    trainer.loss_fn = None
    trainer.gradient_accumulation_steps = 1
    trainer.ft_manager = Mock(
        spec=module.FTManagerEx,
        process_group=Mock(recovery=object()),
        manager=Mock(spec=module.ManagerEx),
    )
    trainer.lr_schedulers = Mock()

with patch.object(module.FaultTolerantTrainer, '__init__', initialize_once), \\
     patch.object(npu_trainer, 'set_allow_hf32') as set_hf32, \\
     patch.object(type(config.sdc), 'build') as build_sdc, \\
     patch.object(module, 'StepRecovery') as recovery:
    trainer = module.FaultTolerantTrainerEx(config)
    initialize_ft.assert_called_once_with(config)
    set_hf32.assert_called_once_with(config.training.extension.allow_hf32)
    build_sdc.assert_called_once_with(
        trainer_config=config, model_parts=[], gradient_accumulation_steps=1
    )
    assert trainer._sdc is build_sdc.return_value
    recovery.assert_called_once()

    for ft_manager, message in (
        (Mock(), 'requires FTManagerEx'),
        (Mock(spec=module.FTManagerEx, manager=Mock()), 'requires ManagerEx'),
    ):
        def initialize_wrong_manager(trainer, cfg):
            initialize_once(trainer, cfg)
            trainer.ft_manager = ft_manager

        recovery.reset_mock()
        with patch.object(module.FaultTolerantTrainer, '__init__', initialize_wrong_manager):
            try:
                module.FaultTolerantTrainerEx(config)
            except TypeError as error:
                assert message in str(error)
            else:
                raise AssertionError('accepted incompatible TorchFT manager')
        recovery.assert_not_called()

from torchtitan_npu.patches.torchtitan.models.common.aux_loss import AuxLoss

auxiliary = AuxLoss(AuxLoss.Config(coeff=1.0))
auxiliary.instance_acc.fill_(3.0)
AuxLoss.group_acc[('batch', auxiliary.metric_name)] = torch.tensor(3.0)
module.FaultTolerantTrainerEx._reset_auxiliary_state(Mock(model_parts=[auxiliary]))
assert auxiliary.instance_acc.item() == 0
assert AuxLoss.group_acc == {}
"""
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


def test_ft_train_step_normalizes_auxiliary_gradients_by_all_valid_tokens():
    program = """
from types import SimpleNamespace
from unittest.mock import Mock, patch
import torch
from torchtitan_npu.extensions.torchtitan.experiments.torchft import trainer as module
from torchtitan_npu.patches.torchtitan.models.common.aux_loss import AuxLoss

auxiliary = AuxLoss(AuxLoss.Config(coeff=1.0))
AuxLoss._step_denominator = None
observed = []
def forward_backward(**kwargs):
    raw = torch.tensor(2.0, requires_grad=True)
    carrier = torch.tensor(0.0, requires_grad=True)
    auxiliary.inject(raw, carrier=carrier).backward()
    observed.append(raw.grad.item())

trainer = object.__new__(module.FaultTolerantTrainerEx)
trainer.__dict__.update(
    optimizers=Mock(), lr_schedulers=SimpleNamespace(schedulers=[Mock(get_last_lr=lambda: [0.1])]),
    metrics_processor=SimpleNamespace(
        should_log=lambda _: False, time_last_log=0.0, ntokens_since_last_log=0, data_loading_times=[]
    ), step=1,
    model_config=SimpleNamespace(attention_flops_for_documents=lambda lengths: 0),
    _flops_window_started_at=None, _window_attention_flops=0, _window_flops_tokens=0,
    config=SimpleNamespace(training=SimpleNamespace(disable_cuda_graphs=True, max_norm=1.0)),
    parallel_dims=Mock(dp_enabled=True, pp_enabled=False, ep_enabled=False),
    gradient_accumulation_steps=2, num_pipeline_parallel_microbatches=1,
    device=torch.device('cpu'), forward_backward_step=forward_backward,
    model_parts=[], checkpointer=Mock(), _step_optimizer_and_scheduler=Mock(),
)
# Two accumulation microbatches have 2 + 1 valid tokens. A peer contributes
# another 3, then 5 on the next step; every local aux gradient must use 6, then 8.
for peer_tokens, expected in [(3, 1 / 6), (5, 1 / 8)]:
    batches = iter([({}, torch.tensor([1, 2, -100])), ({}, torch.tensor([3, -100, -100]))])
    def sum_tokens(local, mesh):
        assert local.item() == 3
        return local + peer_tokens
    with patch.object(module.dist_utils, 'dist_sum_tensor', side_effect=sum_tokens), \\
         patch.object(module.dist_utils, 'clip_grad_norm_'):
        trainer._train_step(batches)
    torch.testing.assert_close(torch.tensor(observed[-2:]), torch.tensor([expected, expected]))
assert trainer._step_optimizer_and_scheduler.call_count == 2
"""
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


def test_ft_document_flops_exclude_interrupted_batch_and_reduce_before_commit(monkeypatch):
    from torchtitan_npu.extensions.torchtitan.experiments.torchft import trainer as module

    monkeypatch.setattr(module.AuxLoss, "_step_denominator", None)
    trainer: Any = object.__new__(module.FaultTolerantTrainerEx)
    trainer.last_words = None
    trainer.config = SimpleNamespace(training=SimpleNamespace(disable_cuda_graphs=False, seq_len=4, max_norm=1.0))
    trainer.model_config = SimpleNamespace(
        attention_flops_for_documents=lambda lengths: sum(length * (length + 1) // 2 for length in lengths) * 10**6
    )
    trainer.metrics_processor = SimpleNamespace(
        time_last_log=1.0,
        ntokens_since_last_log=0,
        data_loading_times=[],
        should_log=lambda step: step == 3,
        num_flops_per_token=2_500_100,
        log=Mock(),
    )
    trainer._flops_window_started_at = trainer._parameter_flops_per_token = None
    trainer._window_attention_flops = trainer._window_flops_tokens = 0
    trainer.gradient_accumulation_steps = trainer.num_pipeline_parallel_microbatches = 1
    trainer.device = "cpu"
    trainer.model_parts = []
    trainer.ntokens_seen = 0
    trainer.checkpointer = Mock()
    trainer.optimizers = Mock()
    trainer.lr_schedulers = Mock(schedulers=[Mock(**{"get_last_lr.return_value": [0.1]})])
    trainer.forward_backward_step = Mock(return_value=torch.tensor(1.0))
    replica_pg = Mock()
    replica_pg.size.return_value = 2
    mesh = object()
    trainer.ft_manager = SimpleNamespace(loss_sync_pg=replica_pg)
    trainer.parallel_dims = SimpleNamespace(
        dp_enabled=True,
        dp_cp_enabled=True,
        pp_enabled=False,
        ep_enabled=True,
        get_mesh={"batch": mesh}.__getitem__,
        get_optional_mesh=lambda name: None,
    )
    monkeypatch.setattr(module.dist_utils, "dist_sum", lambda *args: 2.0)
    monkeypatch.setattr(module.dist_utils, "dist_max", lambda *args: 1.0)
    monkeypatch.setattr(module.dist_utils, "clip_grad_norm_", lambda *args, **kwargs: torch.tensor(1.0))

    def reduce(totals, batch_mesh, extra_pg=None):
        assert batch_mesh is mesh
        if extra_pg is None:
            return totals
        assert extra_pg is replica_pg
        assert trainer.optimizers.step.call_count == 1
        assert totals.tolist() == [16, 8]
        return totals + torch.tensor([32, 8])

    monkeypatch.setattr(module.dist_utils, "dist_sum_tensor", reduce)

    def batch(positions):
        trainer.metrics_processor.ntokens_since_last_log += 4
        trainer.metrics_processor.data_loading_times.append(0.1)
        yield {"positions": torch.tensor([positions])}, torch.ones(1, 4, dtype=torch.long)

    trainer.step = 1
    trainer._train_step(batch([0, 1, 2, 3]))
    trainer.step = 2
    trainer.forward_backward_step.side_effect = RuntimeError("interrupted attempt")
    with pytest.raises(RuntimeError, match="interrupted attempt"):
        trainer._train_step(batch([0, 1, 2, 3]))
    assert trainer.metrics_processor.ntokens_since_last_log == 4
    assert trainer.metrics_processor.data_loading_times == [0.1]
    assert trainer._window_attention_flops == 10_000_000
    assert trainer._window_flops_tokens == 4

    trainer.step = 3
    trainer.forward_backward_step.side_effect = None
    trainer._train_step(batch([0, 1, 0, 1]))
    assert trainer.optimizers.step.call_count == 2
    assert trainer.metrics_processor.log.call_count == 1
    assert trainer.metrics_processor.ntokens_since_last_log == 8
    assert trainer.metrics_processor.num_flops_per_token == 3_000_100
    assert trainer._window_flops_tokens == 0
