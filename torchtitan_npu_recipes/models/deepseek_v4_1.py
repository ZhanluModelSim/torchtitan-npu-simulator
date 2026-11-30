# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Public DeepSeek V4.1 training recipes."""

from typing import cast

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import (
    ConcatThenSplitPackingConfig,
    GrainDataLoader,
    HuggingFaceRandomAccessSource,
    SingleDatasetConfig,
)
from torchtitan.components.optim import AdamW, LRSchedulersContainer
from torchtitan.config import OverrideConfig, apply_overrides, derive
from torchtitan.config.override import OverrideImport
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms

from torchtitan_npu.config import CompileConfig, ModelCompileConfig, OptimizerConfig
from torchtitan_npu.extensions.torchtitan.components.checkpoint import CheckpointManager as NPUCheckpointManager
from torchtitan_npu.extensions.torchtitan.trainer import TrainerEx
from torchtitan_npu.models.common.alignment import AlignedTextProcessor
from torchtitan_npu.models.common.deepseek_lora import deepseek_v4_lora_transform
from torchtitan_npu.models.deepseek_v4_1.checkpoint import DeepSeekV41LoRACheckpointManager
from torchtitan_npu.models.deepseek_v4_1.model import DeepSeekV41Model
from torchtitan_npu_recipes.tests.models.deepseek_v4_1 import (
    _A5_PREQUANTIZE_FQNS_FULL,
    _DEFAULT_TEXT_DATA_FILES,
    _apply_lora,
    _flash_overrides,
    _make_trainer_config,
    _v41_optimizer_config,
    _vision_sft_dataloader_config,
)


def deepseek_v4_1_flash_cpt_4k_a3() -> TrainerEx.Config:
    """Build 128-rank Flash CPT on A3 at 4K context."""
    config = _make_trainer_config(
        "deepseek_v4_1_flash",
        seq_len=4096,
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=128,
            data_parallel_replicate_degree=1,
            expert_parallel_degree=128,
            context_parallel_degree=1,
            tensor_parallel_degree=1,
            pipeline_parallel_degree=1,
            fsdp_reshard_after_forward="always",
            enable_sequence_parallel=True,
        ),
    )
    config.training.num_tokens_per_train_step = 4194304
    config.debug.print_config = True
    config.compile = CompileConfig(components=[], model=ModelCompileConfig())
    config.checkpointer = CheckpointManager.Config(
        folder="/path/to/save_ckpt",
        initial_load_path="/path/to/init_load_ckpt",
        initial_load_in_hf=True,
        load_only=True,
    )
    config.override.imports = _flash_overrides(a5=False, fused_attention=False)
    config.extension.quantization.enable_quantized_training = False
    config.extension.quantization.recipe = "all_block_fp8"
    return config


def deepseek_v4_1_flash_cpt_4k_a5() -> TrainerEx.Config:
    """Build 128-rank Flash CPT on A5 at 4K context with block-FP8 training."""
    config = deepseek_v4_1_flash_cpt_4k_a3()
    config.override.imports = _flash_overrides(a5=True, fused_attention=True)
    config.extension.quantization.enable_quantized_training = True
    config.extension.quantization.enable_fsdp_prequantize = True
    config.extension.quantization.fsdp_prequantize_fqns = list(_A5_PREQUANTIZE_FQNS_FULL)
    return config


def deepseek_v4_1_flash_qat_4k_a5() -> TrainerEx.Config:
    """Build 128-rank Flash QAT on A5 with MXFP4 and quantized sparse attention."""
    config = deepseek_v4_1_flash_cpt_4k_a5()
    config.override.imports = _flash_overrides(a5=True, fused_attention=True, qat=True)
    config.extension.quantization.enable_mxfp4_qat = True
    config.extension.quantization.li_quantization = "mxfp4"
    config.extension.quantization.enable_sparse_attention_quantization = True
    return config


def deepseek_v4_1_flash_lora_4k_a3() -> TrainerEx.Config:
    """Build 128-rank Flash LoRA on A3 at 4K context."""
    config = deepseek_v4_1_flash_cpt_4k_a3()
    # The LoRA transform revalidates the trainer and requires eager mode.
    config.compile = None
    config.checkpointer = None
    config.optim.optimizer = OptimizerConfig(optimizers=[AdamW.Config(pattern=r".*", lr=1e-5, eps=1e-6)])
    config = _apply_lora(config)
    assert isinstance(config.model, DeepSeekV41Model.Config)
    config.optim.optimizer = _v41_optimizer_config(config.model, include_engram_table=False)
    config.checkpointer = DeepSeekV41LoRACheckpointManager.Config(
        folder="/path/to/save_ckpt",
        initial_load_path="/path/to/init_load_ckpt",
        initial_load_in_hf=True,
        load_only=False,
    )
    config.override.imports = _flash_overrides(a5=False, fused_attention=False, swap_optimizer=False)
    return config


def deepseek_v4_1_flash_sft_4k_a3() -> TrainerEx.Config:
    """Build 128-rank multimodal Flash SFT on A3 at 4K context."""
    config = deepseek_v4_1_flash_cpt_4k_a3()
    assert isinstance(config.model, DeepSeekV41Model.Config)
    config.dataloader = _vision_sft_dataloader_config(config.model)
    assert config.checkpointer is not None
    config.checkpointer = derive(config.checkpointer, NPUCheckpointManager.Config)
    return config


def deepseek_v4_1_flash_sft_4k_a5() -> TrainerEx.Config:
    """Build 128-rank multimodal Flash SFT on A5 at 4K context with block-FP8 training."""
    config = deepseek_v4_1_flash_cpt_4k_a5()
    assert isinstance(config.model, DeepSeekV41Model.Config)
    config.dataloader = _vision_sft_dataloader_config(config.model)
    assert config.checkpointer is not None
    config.checkpointer = derive(config.checkpointer, NPUCheckpointManager.Config)
    return config


def deepseek_v4_1_flash_cpt_1m_a5() -> TrainerEx.Config:
    """Build BF16 Flash CPT with full activation recomputation and CP128."""
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=1,
        data_parallel_replicate_degree=1,
        expert_parallel_degree=128,
        context_parallel_degree=128,
        tensor_parallel_degree=1,
        pipeline_parallel_degree=1,
        fsdp_reshard_after_forward="always",
        enable_sequence_parallel=True,
    )
    config = _make_trainer_config(
        "deepseek_v4_1_flash_text",
        parallelism=parallelism,
        seq_len=1048576,
        engram_enabled=False,
    )
    config.training.num_tokens_per_train_step = 1048576
    config.debug.print_config = True
    assert isinstance(config.dataloader, GrainDataLoader.Config)
    packed = config.dataloader.dataset
    assert isinstance(packed, ConcatThenSplitPackingConfig)
    dataset = packed.dataset
    assert isinstance(dataset, SingleDatasetConfig)
    assert isinstance(dataset.source, HuggingFaceRandomAccessSource.Config)
    assert isinstance(dataset.processor, AlignedTextProcessor.Config)
    dataset.source.load_dataset_kwargs["data_files"] = _DEFAULT_TEXT_DATA_FILES
    config.override.imports = _flash_overrides(a5=True, fused_attention=True, vision_rope=False)
    return config


def _make_packed_lora_config(*, parallelism, seq_len, hf_assets_path, engram, model_overrides, target_modules=None):
    from torchtitan_npu.extensions.experiment.moe_offload.packed_experts import configure_packed_projections

    config = _make_trainer_config(
        "deepseek_v4_1_flash_text",
        parallelism=parallelism,
        seq_len=seq_len,
        hf_assets_path=hf_assets_path,
        engram=engram,
    )
    if model_overrides:
        # Exact-target overrides must see the projections before LoRA freezes their base weights.
        apply_overrides(OverrideConfig(imports=list(model_overrides)), config.model)
    config.optim.optimizer = OptimizerConfig(optimizers=[AdamW.Config(pattern=r".*", lr=1e-5, eps=1e-6)])
    transform = deepseek_v4_lora_transform(rank=64, alpha=128)
    if target_modules is not None:
        transform.target_modules = target_modules
    config = apply_transforms(config, [transform])
    configure_packed_projections(config)
    return config


def deepseek_v4_1_flash_text_lora_packed(
    *,
    parallelism=None,
    seq_len=None,
    hf_assets_path=None,
    engram=None,
    model_overrides: tuple[OverrideImport, ...] = (),
):
    """A3 eager text LoRA with frozen routed experts stored as MXFP4."""
    from torchtitan_npu.models.deepseek_v4_1.packed_checkpoint import PackedExpertCheckpoint

    config = _make_packed_lora_config(
        parallelism=parallelism,
        seq_len=seq_len,
        hf_assets_path=hf_assets_path,
        engram=engram,
        model_overrides=model_overrides,
    )
    config.checkpointer = PackedExpertCheckpoint.Config(
        initial_load_path=config.hf_assets_path, initial_load_in_hf=True, initial_load_in_hf_quantized=True
    )
    return config


def deepseek_v4_1_flash_text_lora_legacy_packed(
    *,
    parallelism=None,
    seq_len=None,
    hf_assets_path=None,
    engram=None,
    dataloader=None,
    dataloader_document_alignment=None,
    model_overrides: tuple[OverrideImport, ...] = (),
):
    """Continue packed Flash LoRA with the independent shared-expert factors of the earlier recipe."""
    from torchtitan_npu.extensions.experiment.moe_offload.legacy_adapter import configure_independent_gate_up
    from torchtitan_npu.models.deepseek_v4_1.legacy_packed_checkpoint import LegacyPackedCheckpoint

    targets = ["attention." + key for key in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")]
    targets.extend(
        "feed_forward." + kind + "." + key for kind in ("shared_experts", "routed_experts") for key in ("w13", "w2")
    )
    config = _make_packed_lora_config(
        parallelism=parallelism,
        seq_len=seq_len,
        hf_assets_path=hf_assets_path,
        engram=engram,
        target_modules=targets,
        model_overrides=model_overrides,
    )
    if dataloader is not None:
        from torchtitan_npu.override.deepseek_v4.cp_metadata import document_alignment

        model = cast("DeepSeekV41Model.Config", config.model)
        required = document_alignment(model.compress_ratios, config.parallelism)
        dataset = getattr(getattr(dataloader, "dataset", None), "dataset", None)
        processor = getattr(dataset, "processor", None)
        alignment = getattr(processor, "per_doc_alignment", dataloader_document_alignment)
        if not isinstance(alignment, int) or alignment <= 0 or alignment % required:
            raise ValueError(f"Legacy dataloader_document_alignment must be a positive multiple of {required}")
        config.dataloader = dataloader
    config.training.dtype = "bfloat16"
    cast("AdamW.Config", config.optim.optimizer.optimizers[0]).lr = 1e-7
    config.optim.lr_scheduler = LRSchedulersContainer.Config(warmup_steps=0, total_steps=1041, min_lr_factor=1.0)
    configure_independent_gate_up(config)
    config.checkpointer = LegacyPackedCheckpoint.Config(
        initial_load_path=config.hf_assets_path, initial_load_in_hf=True, initial_load_in_hf_quantized=True
    )
    config.override.imports.append("torchtitan_npu.override.common.fp32_master_adamw.novaswap")
    return config
