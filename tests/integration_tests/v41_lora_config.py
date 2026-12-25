# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.components.optim import AdamW
from torchtitan.config import derive
from torchtitan.config.parallelism import ParallelismConfig

from tests.integration_tests.lora_config import LoRATrainer, _cpu_tensor
from torchtitan_npu.config import OptimizerConfig
from torchtitan_npu.models.common.alignment import compression_alignment
from torchtitan_npu.models.deepseek_v4.lora import is_lora_parameter
from torchtitan_npu.models.deepseek_v4_1.checkpoint import DeepSeekV41LoRACheckpointManager
from torchtitan_npu.models.deepseek_v4_1.engram.host import HostEngramTable
from torchtitan_npu.models.deepseek_v4_1.trainer import DeepSeekV41Trainer
from torchtitan_npu_recipes.tests.models.deepseek_v4_1 import (
    _apply_lora,
    _make_trainer_config,
    _v41_optimizer_config,
)

logger = logging.getLogger(__name__)


class V41LoRATrainer(LoRATrainer, DeepSeekV41Trainer):
    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV41Trainer.Config):
        check_resume_state: bool = False

    def __init__(self, config):
        if config.checkpointer.periodic_save_adapter_only:
            config.checkpointer.initial_load_path = str(Path(config.dump_folder) / "fixed_base")
        super().__init__(config)
        if config.checkpointer.periodic_save_adapter_only:
            base = Path(self.engine.checkpointer.initial_load_path)
            if not (base / ".metadata").exists():
                # All ranks save the initialized, sharded base once; resumed runs reuse it.
                dcp.save(
                    {
                        name: value
                        for name, value in self.engine.model_parts[0].state_dict().items()
                        if not is_lora_parameter(name)
                    },
                    checkpoint_id=base,
                )

    def train(self):
        super().train()
        if self.engine.checkpointer.periodic_save_adapter_only:
            path = Path(self.engine.checkpointer.folder) / f"step-{self.config.checkpointer.interval}"
            keys = dcp.FileSystemReader(path).read_metadata().state_dict_metadata
            model = self.engine.model_parts[0]
            assert any(is_lora_parameter(name) for name in keys)
            assert any(name.startswith("optimizer.") for name in keys)
            buffers = {canonical_fqn(name) for name, _ in model.named_buffers()}
            frozen = {name for name in model.state_dict() if not is_lora_parameter(name) and name not in buffers}
            assert any(".engram." in name for name in frozen)
            assert not frozen.intersection(keys)

    def _check_resume_state(self, step):
        optimizer = self.engine.optim.optimizers.state_dict()
        tensors = {
            "adapters": {
                name: _cpu_tensor(value)
                for name, value in self.engine.model_parts[0].named_parameters()
                if is_lora_parameter(name)
            },
            "optimizer": {
                name: _cpu_tensor(value) for name, value in optimizer.items() if isinstance(value, torch.Tensor)
            },
        }
        assert tensors["adapters"] and tensors["optimizer"]
        metadata = {name: value for name, value in optimizer.items() if not isinstance(value, torch.Tensor)}
        path = Path(self.config.dump_folder) / f"resume_state_step{step}_rank{dist.get_rank()}.pt"
        if self.config.checkpointer.load_step > 0:
            expected = torch.load(path, map_location="cpu", weights_only=True)
            torch.testing.assert_close(tensors, expected["tensors"], rtol=0, atol=0)
            assert metadata == expected["metadata"]
            logger.info(f"V4.1 exact adapter/optimizer resume state match: step={step}, rank={dist.get_rank()}")
        else:
            # Only the uninterrupted phase writes the comparison baseline.
            with path.open("xb") as stream:
                torch.save({"tensors": tensors, "metadata": metadata}, stream)

    def train_step(self, data_iterator):
        checkpoint = self.config.checkpointer
        load_step = checkpoint.load_step
        if self.config.check_resume_state and load_step > 0 and self.engine.num_completed_steps == load_step:
            self._check_resume_state(load_step)
        tables = [m for m in self.engine.model_parts[0].modules() if isinstance(m, HostEngramTable)]
        assert len(tables) == 2
        super().train_step(data_iterator)
        assert all(table.pending_sparse_grad() is None for table in tables)
        assert all(not table.weight.requires_grad for table in tables)
        step = self.engine.num_completed_steps
        if self.config.check_resume_state and step >= checkpoint.interval:
            self._check_resume_state(step)


def deepseek_v4_1_lora_training():
    config = _make_trainer_config("deepseek_v4_1_debugmodel_text")
    config.optim.optimizer = OptimizerConfig(optimizers=[AdamW.Config(pattern=r".*", lr=1e-5, eps=1e-6)])
    config = _apply_lora(config)
    config.checkpointer = DeepSeekV41LoRACheckpointManager.Config(periodic_save_adapter_only=False)
    return derive(config, V41LoRATrainer.Config)


def deepseek_v4_1_lora_quantized_training():
    config = deepseek_v4_1_lora_training()
    config.extension.quantization.enable_quantized_training = True
    config.extension.quantization.recipe = "all_block_fp8"
    config.extension.quantization.enable_fsdp_prequantize = False
    return config


def deepseek_v4_1_lora_adapter_only_training():
    config = deepseek_v4_1_lora_training()
    config.check_resume_state = True
    config.checkpointer.periodic_save_adapter_only = True
    return config


def _lora_adamw_recipe(*, resume: bool):
    config = _make_trainer_config(
        "deepseek_v4_1_debugmodel_text",
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=2,
            expert_parallel_degree=2,
            fsdp_reshard_after_forward="always",
        ),
        seq_len=128,
        hf_assets_path="tests/assets/deepseek_v3",
    )
    config.optim.optimizer = OptimizerConfig(optimizers=[AdamW.Config(pattern=r".*", lr=1e-5, eps=1e-6)])
    config = _apply_lora(config)
    config.checkpointer = DeepSeekV41LoRACheckpointManager.Config(periodic_save_adapter_only=resume)
    config = derive(config, V41LoRATrainer.Config)
    config.check_resume_state = resume
    if resume:
        config.checkpointer.interval = 2
    config.checkpointer.keep_latest_k = 0
    config.debug.seed = 42
    config.debug.deterministic = True
    config.training.steps = 4 if resume else 2
    config.training.num_tokens_per_train_step = 256
    config.metrics.enable_tensorboard = True
    config.metrics.log_freq = 1
    config.metrics.save_tb_folder = f"tb_phase_{os.environ.get('TT_NPU_INTEGRATION_PHASE', '0')}"
    config.override.imports = ["torchtitan_npu_recipes.tests.ci.deepseek_v4_1.lora_rope_workaround"]
    return config


def deepseek_v4_1_lora_adamw_training():
    return _lora_adamw_recipe(resume=False)


def deepseek_v4_1_lora_adamw_resume():
    return _lora_adamw_recipe(resume=True)


def deepseek_v4_1_lora_multimodal_training():
    from torchtitan_npu_recipes.tests.models.deepseek_v4_1 import _vision_dataloader_config

    config = _make_trainer_config(
        "deepseek_v4_1_debugmodel",
        parallelism=ParallelismConfig(data_parallel_shard_degree=2, expert_parallel_degree=2),
        seq_len=512,
        hf_assets_path="tests/assets/deepseek_v3",
    )
    config.optim.optimizer = OptimizerConfig(optimizers=[AdamW.Config(pattern=r".*", lr=1e-5, eps=1e-6)])
    config = _apply_lora(config)
    config.dataloader = _vision_dataloader_config(
        dataset_path="tests/assets/cc12m_test",
        num_packing_bins=0,
        per_doc_alignment=compression_alignment(config.model.compress_ratios),
    )
    config.checkpointer = DeepSeekV41LoRACheckpointManager.Config(
        periodic_save_adapter_only=False,
        keep_latest_k=0,
        last_save_model_only=False,
    )
    config.training.steps = 2
    config.training.num_tokens_per_train_step = 1024
    config.debug.seed = 42
    config.debug.deterministic = True
    config.metrics.enable_tensorboard = True
    config.metrics.log_freq = 1
    config.metrics.save_tb_folder = f"tb_phase_{os.environ.get('TT_NPU_INTEGRATION_PHASE', '0')}"
    config.override.imports = ["torchtitan_npu_recipes.tests.ci.deepseek_v4_1.lora_rope_workaround"]
    return derive(config, V41LoRATrainer.Config)


def _lora_resume_recipe(*, optimizer: str, adapter_only: bool = False, steps: int = 4, interval: int = 2):
    config = _lora_adamw_recipe(resume=True)
    if optimizer == "Muon":
        config.optim.optimizer = _v41_optimizer_config(config.model, include_engram_table=False)
    config.training.steps = steps
    config.checkpointer.interval = interval
    config.checkpointer.periodic_save_adapter_only = adapter_only
    config.check_resume_state = adapter_only
    return config


def deepseek_v4_1_lora_muon_resume():
    return _lora_resume_recipe(optimizer="Muon")


def deepseek_v4_1_lora_muon_adapter_only_resume():
    return _lora_resume_recipe(optimizer="Muon", adapter_only=True, steps=10, interval=5)


def _quantized_lora_resume(*, optimizer: str):
    config = _lora_resume_recipe(optimizer=optimizer)
    config.extension.quantization.enable_quantized_training = True
    config.extension.quantization.recipe = "all_block_fp8"
    config.extension.quantization.enable_fsdp_prequantize = False
    return config


def deepseek_v4_1_lora_adamw_quantized_resume():
    return _quantized_lora_resume(optimizer="AdamW")


def deepseek_v4_1_lora_muon_quantized_resume():
    return _quantized_lora_resume(optimizer="Muon")
