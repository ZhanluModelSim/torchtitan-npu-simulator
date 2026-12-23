# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Training recipes for the DeepSeek-V4.1 integration suites."""

import os
from dataclasses import replace

from torchtitan.components.optim import AdamW
from torchtitan.config import ParallelismConfig, override
from torchtitan.distributed.activation_remat import FullActivationRematConfig

from torchtitan_npu.models.common.alignment import compression_alignment
from torchtitan_npu.models.deepseek_v4_1.model import DeepSeekV41Model
from torchtitan_npu.models.deepseek_v4_1.optimizer import EngramTableOptimizerConfig
from torchtitan_npu.models.deepseek_v4_1.trainer import DeepSeekV41Trainer
from torchtitan_npu.override.common.rope import WorkaroundComplexRoPE, workaround
from torchtitan_npu.patches.torchtitan.models.common.rope import SplitComplexRoPEConfig
from torchtitan_npu_recipes.tests.models import deepseek_v4_1 as model_recipes


@override(target=SplitComplexRoPEConfig)
def lora_rope_workaround(cfg: SplitComplexRoPEConfig) -> WorkaroundComplexRoPE.Config:
    # LoRA wraps the config in a frozen subclass, so the exact-type override skips it.
    # This RoPE module has buffers only.
    return workaround(cfg)


def deepseek_v4_1_debugmodel_text_hmc_megamoe():
    config = model_recipes.deepseek_v4_1_debugmodel_text_hmc_megamoe()
    config.hf_assets_path = "tests/assets/deepseek_v3"
    config.training.steps = 3
    config.metrics.enable_tensorboard = True
    config.metrics.save_tb_folder = f"tb_phase_{os.environ.get('TT_NPU_INTEGRATION_PHASE', '0')}"
    return config


def deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_local_compile():
    config = model_recipes.deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_local_compile()
    config.metrics.enable_tensorboard = True
    config.metrics.log_freq = 1
    config.metrics.save_tb_folder = f"tb_phase_{os.environ.get('TT_NPU_INTEGRATION_PHASE', '0')}"
    return config


def _reference_text(*, ngpu: int, sequence_length: int, steps: int) -> DeepSeekV41Trainer.Config:
    config = model_recipes.deepseek_v4_1_debugmodel_text(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=ngpu,
            expert_parallel_degree=ngpu,
            context_parallel_load_balancer=None,
        ),
        seq_len=sequence_length,
    )
    config.training.steps = steps
    config.training.disable_cuda_graphs = True
    config.training.num_tokens_per_microbatch_per_dp_rank = sequence_length
    config.training.num_tokens_per_train_step = sequence_length * ngpu
    config.metrics.enable_tensorboard = True
    config.metrics.log_freq = 1
    config.metrics.save_tb_folder = f"tb_phase_{os.environ.get('TT_NPU_INTEGRATION_PHASE', '0')}"
    config.debug.deterministic = True
    config.debug.seed = 42
    optimizer = config.optim.optimizer
    optimizer.optimizers = [
        *(group for group in optimizer.optimizers if isinstance(group, EngramTableOptimizerConfig)),
        AdamW.Config(pattern=r".*", lr=1e-5, eps=1e-6),
    ]
    config.override.imports = [
        "torchtitan_npu_recipes.tests.ci.deepseek_v4_1.lora_rope_workaround",
        "torchtitan_npu.override.common.optimizer.virtual",
    ]
    return config


def dsv41_text_no_engram_adamw_1p() -> DeepSeekV41Trainer.Config:
    config = _reference_text(ngpu=1, sequence_length=128, steps=3)
    config.override.imports = ["torchtitan_npu_recipes.tests.ci.deepseek_v4_1.lora_rope_workaround"]
    return replace(config, engram_enabled=False)


def dsv41_text_engram_adamw_1p() -> DeepSeekV41Trainer.Config:
    return replace(_reference_text(ngpu=1, sequence_length=128, steps=3))


def dsv41_text_engram_adamw_ep2_fsdp2_noac() -> DeepSeekV41Trainer.Config:
    return replace(_reference_text(ngpu=2, sequence_length=128, steps=3))


def dsv41_text_engram_adamw_ep2_fsdp2() -> DeepSeekV41Trainer.Config:
    config = _reference_text(ngpu=2, sequence_length=128, steps=3)
    return replace(config, activation_remat=FullActivationRematConfig())


def dsv41_golden_2p_ep2_fsdp2() -> DeepSeekV41Trainer.Config:
    config = _reference_text(ngpu=2, sequence_length=512, steps=30)
    # The 30 training steps must be a prefix of the recorded 40-step schedule.
    config.optim.lr_scheduler.warmup_steps = 25
    config.optim.lr_scheduler.total_steps = 40
    config.optim.lr_scheduler.decay_type = "cosine"
    config.optim.lr_scheduler.decay_ratio = 1.0
    config.optim.lr_scheduler.min_lr_factor = 0.01
    config.metrics.disable_color_printing = True
    config.metrics.save_tb_folder = "tb"
    return replace(config)


def deepseek_v4_1_debugmodel_multimodal(*, parallelism: ParallelismConfig | None = None) -> DeepSeekV41Trainer.Config:
    from torchtitan_npu.models.deepseek_v4_1.vision.dataloader import caption_dataloader_config

    config = model_recipes._make_trainer_config(
        "deepseek_v4_1_debugmodel",
        parallelism=parallelism,
        seq_len=512,
        hf_assets_path="tests/assets/deepseek_v3",
    )
    assert isinstance(config.model, DeepSeekV41Model.Config)
    config.dataloader = caption_dataloader_config(
        dataset_path="tests/assets/cc12m_test",
        num_packing_bins=4,
        per_doc_alignment=compression_alignment(config.model.compress_ratios),
    )
    return config


def deepseek_v4_1_debugmodel_multimodal_sft():
    return model_recipes.deepseek_v4_1_debugmodel_multimodal_sft(dataset_path=os.environ["DSV41_SFT_FIXTURE_PATH"])


def _multimodal_integration_settings(config: DeepSeekV41Trainer.Config, *, steps: int) -> DeepSeekV41Trainer.Config:
    config.training.steps = steps
    config.training.disable_cuda_graphs = True
    config.training.num_tokens_per_microbatch_per_dp_rank = 512
    config.training.num_tokens_per_train_step = 1024
    config.training.max_context_length = 512
    config.debug.seed = 42
    config.debug.deterministic = True
    config.metrics.enable_tensorboard = True
    config.metrics.log_freq = 1
    config.metrics.save_tb_folder = f"tb_phase_{os.environ.get('TT_NPU_INTEGRATION_PHASE', '0')}"
    return config


def dsv41_multimodal_muon_2p() -> DeepSeekV41Trainer.Config:
    config = deepseek_v4_1_debugmodel_multimodal(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=2,
            data_parallel_replicate_degree=1,
            expert_parallel_degree=2,
            tensor_parallel_degree=1,
            context_parallel_degree=1,
            pipeline_parallel_degree=1,
        ),
    )
    return _multimodal_integration_settings(config, steps=2)


def _reference_multimodal(*, sft: bool) -> DeepSeekV41Trainer.Config:
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=2,
        data_parallel_replicate_degree=1,
        expert_parallel_degree=2,
        tensor_parallel_degree=1,
        context_parallel_degree=1,
        pipeline_parallel_degree=1,
        context_parallel_load_balancer=None,
    )
    if sft:
        config = model_recipes._make_trainer_config(
            "deepseek_v4_1_debugmodel",
            seq_len=512,
            parallelism=parallelism,
            hf_assets_path=os.environ["HF_ASSETS_PATH"],
        )
        config.dataloader = model_recipes._vision_sft_dataloader_config(
            config.model,
            dataset_path=os.environ["DSV41_SFT_FIXTURE_PATH"],
        )
    else:
        config = deepseek_v4_1_debugmodel_multimodal(parallelism=parallelism)
    config = _multimodal_integration_settings(config, steps=3)
    config.override.imports = [
        "torchtitan_npu_recipes.tests.ci.deepseek_v4_1.lora_rope_workaround",
        "torchtitan_npu.override.common.optimizer.virtual",
    ]
    optimizer = config.optim.optimizer
    optimizer.optimizers = [
        *(group for group in optimizer.optimizers if isinstance(group, EngramTableOptimizerConfig)),
        AdamW.Config(pattern=r".*", lr=1e-5, eps=1e-6),
    ]
    config.compile = None
    config.checkpointer = None
    return config


def dsv41_multimodal_cpt_reference_ep2_fsdp2() -> DeepSeekV41Trainer.Config:
    return _reference_multimodal(sft=False)


def dsv41_multimodal_sft_reference_ep2_fsdp2() -> DeepSeekV41Trainer.Config:
    return _reference_multimodal(sft=True)
