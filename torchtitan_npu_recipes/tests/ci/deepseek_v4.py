# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from torchtitan.components.data import (
    FirstFitPackingConfig,
    GrainDataLoader,
    HuggingFaceRandomAccessSource,
    SingleDatasetConfig,
)
from torchtitan.components.optim import AdamW
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig

from torchtitan_npu.config import OptimizerConfig
from torchtitan_npu.extensions.torchtitan.components.checkpoint import CheckpointManager
from torchtitan_npu.models.common.alignment import compression_alignment
from torchtitan_npu.models.deepseek_v4 import build_model_config
from torchtitan_npu.models.deepseek_v4.chat_encoder import DSV4EncoderConfig
from torchtitan_npu.models.deepseek_v4.chat_processor import DeepSeekV4ChatProcessor
from torchtitan_npu.models.deepseek_v4.model import DeepSeekV4Model
from torchtitan_npu_recipes.models.deepseek_v4 import _flash_config, _trainer_config
from torchtitan_npu_recipes.tests.models.deepseek_v4 import deepseek_v4_debugmodel

if TYPE_CHECKING:
    from torchtitan.config.transform import ModelConfigConverter

    from torchtitan_npu.extensions.torchtitan.trainer import TrainerEx


def _megamoe_smoke(override: str) -> TrainerEx.Config:
    config = deepseek_v4_debugmodel(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=2,
            expert_parallel_degree=2,
            fsdp_reshard_after_forward="always",
        ),
        seq_len=512,
    )
    config.override.imports.append(override)
    config.activation_remat = FullActivationRematConfig()
    config.training.steps = 3
    config.metrics.enable_tensorboard = True
    config.metrics.save_tb_folder = f"tb_phase_{os.environ.get('TT_NPU_INTEGRATION_PHASE', '0')}"
    return config


def dsv4_hmc_megamoe_ep2_fsdp2() -> TrainerEx.Config:
    """Run eager MegaMoE with FSDP2, EP2, and full activation recomputation."""
    return _megamoe_smoke("torchtitan_npu.override.common.hmc_megamoe.bf16")


def dsv4_hmc_megamoe_ep2_graph_trainer() -> TrainerEx.Config:
    """Run MegaMoE in a GraphTrainer joint FX graph with full recomputation."""
    from torchtitan_npu_recipes.graph_trainer.deepseek_v4 import _to_graph_config

    config = _megamoe_smoke("torchtitan_npu.override.common.hmc_megamoe.bf16_graph")
    return _to_graph_config(config, enable_ep_overlap=False)


def deepseek_v4_flash(
    *,
    num_mtp_layers: int = 0,
    converters: list[ModelConfigConverter.Config] | None = None,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 4096,
    hf_assets_path: str | None = None,
    data_files: str = "tests/assets/c4_test/data.json",
    per_doc_alignment: int | None = None,
) -> TrainerEx.Config:
    parallelism = parallelism or ParallelismConfig(expert_parallel_degree=1, fsdp_reshard_after_forward="always")
    return _flash_config(
        "deepseek_v4_flash",
        parallelism=parallelism,
        seq_len=seq_len,
        num_mtp_layers=num_mtp_layers,
        converters=converters,
        hf_assets_path=hf_assets_path,
        data_files=data_files,
        per_doc_alignment=per_doc_alignment,
    )


def deepseek_v4_pro(
    *,
    flavor: str = "deepseek_v4_pro",
    num_mtp_layers: int = 0,
    converters: list[ModelConfigConverter.Config] | None = None,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 4096,
    hf_assets_path: str | None = None,
    data_files: str = "tests/assets/c4_test/data.json",
    per_doc_alignment: int | None = None,
) -> TrainerEx.Config:
    parallelism = parallelism or ParallelismConfig(expert_parallel_degree=1, fsdp_reshard_after_forward="always")
    return _trainer_config(
        build_model_config(
            flavor,
            parallelism=parallelism,
            seq_len=seq_len,
            num_mtp_layers=num_mtp_layers,
            converters=converters,
        ),
        num_mtp_layers=num_mtp_layers,
        parallelism=parallelism,
        hf_assets_path=hf_assets_path,
        data_files=data_files,
        per_doc_alignment=per_doc_alignment,
    )


def deepseek_v4_flash_lora(
    *,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 4096,
    hf_assets_path: str | None = None,
) -> TrainerEx.Config:
    from torchtitan.config.transform import apply_transforms

    from torchtitan_npu.models.deepseek_v4.lora import deepseek_v4_lora_transform
    from torchtitan_npu.models.deepseek_v4.peft import DeepSeekV4PEFTCheckpointManager

    config = apply_transforms(
        deepseek_v4_flash(
            parallelism=parallelism,
            seq_len=seq_len,
            hf_assets_path=hf_assets_path,
            per_doc_alignment=int(os.environ.get("DSV4_PER_DOC_ALIGNMENT", 128)),
        ),
        [deepseek_v4_lora_transform()],
    )
    assert isinstance(config.model, DeepSeekV4Model.Config)
    assert isinstance(config.optim.optimizer, OptimizerConfig)
    config.optim.optimizer = OptimizerConfig(optimizers=[AdamW.Config(pattern=r".*", lr=1e-5, eps=1e-6)])
    config.checkpointer = DeepSeekV4PEFTCheckpointManager.Config()
    return config


def deepseek_v4_flash_cp(
    *,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 4096,
    hf_assets_path: str | None = None,
) -> TrainerEx.Config:
    raise NotImplementedError("Context parallelism is deferred in the v0.4 eager upgrade.")


def deepseek_v4_flash_sft(
    *,
    dataset_path: str | None = None,
    flavor: str = "deepseek_v4_flash",
    seq_len: int = 4096,
    num_packing_bins: int = 1,
    chat_encoder: DSV4EncoderConfig | None = None,
    num_mtp_layers: int = 0,
    converters: list[ModelConfigConverter.Config] | None = None,
    parallelism: ParallelismConfig | None = None,
    hf_assets_path: str | None = None,
) -> TrainerEx.Config:
    parallelism = parallelism or ParallelismConfig(expert_parallel_degree=1, fsdp_reshard_after_forward="always")
    if dataset_path is None:
        dataset_path = os.environ.get("DSV4_SFT_DATASET", "/path/to/train.jsonl")
    if not dataset_path:
        raise ValueError("SFT requires a non-empty dataset_path")
    config = _trainer_config(
        build_model_config(
            flavor,
            parallelism=parallelism,
            seq_len=seq_len,
            num_mtp_layers=num_mtp_layers,
            converters=converters,
        ),
        num_mtp_layers=num_mtp_layers,
        parallelism=parallelism,
        hf_assets_path=hf_assets_path,
    )
    assert isinstance(config.model, DeepSeekV4Model.Config)
    config.dataloader = GrainDataLoader.Config(
        dataset=FirstFitPackingConfig(
            dataset=SingleDatasetConfig(
                source=HuggingFaceRandomAccessSource.Config(
                    path="json", split="train", load_dataset_kwargs={"data_files": dataset_path}
                ),
                processor=DeepSeekV4ChatProcessor.Config(
                    per_doc_alignment=int(
                        os.environ.get("DSV4_PER_DOC_ALIGNMENT", compression_alignment(config.model.compress_ratios))
                    ),
                    chat_encoder=DSV4EncoderConfig() if chat_encoder is None else chat_encoder,
                ),
                post_filters=(lambda sample: sample is not None,),
            ),
            num_packing_bins=num_packing_bins,
        ),
    )
    return config


def deepseek_v4_debugmodel_sft(
    *,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 2048,
    hf_assets_path: str | None = None,
) -> TrainerEx.Config:
    return deepseek_v4_flash_sft(
        flavor="debugmodel",
        seq_len=seq_len,
        parallelism=parallelism,
        hf_assets_path=hf_assets_path,
    )


def deepseek_v4_flash_43layers_16experts_sft(
    *,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 4096,
    hf_assets_path: str | None = None,
) -> TrainerEx.Config:
    return deepseek_v4_flash_sft(
        flavor="deepseek_v4_flash_43layers_16experts",
        parallelism=parallelism,
        seq_len=seq_len,
        hf_assets_path=hf_assets_path,
    )


def deepseek_v4_flash_cpt(
    *,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 4096,
    hf_assets_path: str | None = None,
) -> TrainerEx.Config:
    """Build the Flash pretraining recipe with a load-only checkpoint."""
    config = deepseek_v4_flash(
        parallelism=parallelism,
        seq_len=seq_len,
        hf_assets_path=hf_assets_path,
        per_doc_alignment=int(os.environ.get("DSV4_PER_DOC_ALIGNMENT", 128)),
    )
    config.checkpointer = CheckpointManager.Config(load_only=True)
    return config


def deepseek_v4_flash_cp_cpt(
    *,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 4096,
    hf_assets_path: str | None = None,
) -> TrainerEx.Config:
    """Launch recipe with explicit compilation and checkpoint policy."""
    config = deepseek_v4_flash_cp(
        parallelism=parallelism,
        seq_len=seq_len,
        hf_assets_path=hf_assets_path,
    )
    config.checkpointer = CheckpointManager.Config(load_only=True)
    return config


def deepseek_v4_pro_61layers_32experts_cpt(
    *,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 4096,
    hf_assets_path: str | None = None,
) -> TrainerEx.Config:
    """[TODO] [not verified] Launch recipe with explicit compilation and checkpoint policy."""
    config = deepseek_v4_pro(
        flavor="deepseek_v4_pro_61layers_32experts",
        parallelism=parallelism,
        seq_len=seq_len,
        hf_assets_path=hf_assets_path,
        per_doc_alignment=int(os.environ.get("DSV4_PER_DOC_ALIGNMENT", 128)),
    )
    config.checkpointer = CheckpointManager.Config(load_only=True)
    return config


def deepseek_v4_pro_61layers_12experts_cpt(
    *,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 4096,
    hf_assets_path: str | None = None,
) -> TrainerEx.Config:
    """Launch recipe with explicit compilation and checkpoint policy."""
    config = deepseek_v4_pro(
        flavor="deepseek_v4_pro_61layers_12experts",
        parallelism=parallelism,
        seq_len=seq_len,
        hf_assets_path=hf_assets_path,
        per_doc_alignment=int(os.environ.get("DSV4_PER_DOC_ALIGNMENT", 128)),
    )
    config.checkpointer = CheckpointManager.Config(load_only=True)
    return config
