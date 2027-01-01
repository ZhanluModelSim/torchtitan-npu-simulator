# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4.1 training recipes and shared configuration helpers."""

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import torch
from torchtitan.components.data import (
    ConcatThenSplitPackingConfig,
    GrainDataLoader,
    HuggingFaceRandomAccessSource,
    SingleDatasetConfig,
)
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optim import AdamW, LRSchedulersContainer
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config import CommConfig, OverrideConfig, derive
from torchtitan.config.override import OverrideImport
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import ActivationRematConfig, FullActivationRematConfig
from torchtitan.distributed.flex_shard import BlockShard, BucketConfig, ComputeLayout
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.observability.metrics import MetricsProcessor

from torchtitan_npu.config import (
    ModelCompileConfig,
    MuonOptimizerProfile,
    OptimConfig,
    OptimizerConfig,
    TrainingConfig,
)
from torchtitan_npu.config.configs import ProfilerExtensionConfig
from torchtitan_npu.extensions.torchtitan.components.optimizer.muon import DistMuon
from torchtitan_npu.extensions.torchtitan.components.optimizer.optimizer import HostSparseOptimizersContainer
from torchtitan_npu.extensions.torchtitan.tools.profiler import CANNProfiler
from torchtitan_npu.extensions.torchtitan.trainer import TrainerEx
from torchtitan_npu.models.common.alignment import AlignedTextProcessor, compression_alignment
from torchtitan_npu.models.common.chunked_loss import FP32HeadGradChunkedLoss
from torchtitan_npu.models.common.cross_entropy import FusionLimitedCrossEntropyLoss
from torchtitan_npu.models.common.moe import dispatcher_capacity
from torchtitan_npu.models.common.muon import make_expert_layout, make_owned_layout, with_lora_compute_layouts
from torchtitan_npu.models.deepseek_v4_1 import (
    DEEPSEEK_V4_1_SPECIAL_TOKENS,
    EngramArgs,
    build_model_config,
)
from torchtitan_npu.models.deepseek_v4_1.checkpoint import DeepSeekV41LoRACheckpointManager
from torchtitan_npu.models.deepseek_v4_1.model import DeepSeekV41Model, DeepSeekV41MultimodalModel
from torchtitan_npu.models.deepseek_v4_1.optimizer import EngramTableOptimizerConfig
from torchtitan_npu.models.deepseek_v4_1.trainer import DeepSeekV41Trainer
from torchtitan_npu_recipes.tests._mega_moe import with_hmc_megamoe

if TYPE_CHECKING:
    from torchtitan.components.optim.optimizer import BaseOptimizer


_DEFAULT_HF_ASSETS_PATH = "/path/to/DeepSeekV41_tokenizer"
_DEFAULT_TEXT_DATA_FILES = "tests/assets/c4_test/data.json"
_DEFAULT_SFT_DATASET = "/path/to/train.jsonl"

# The SFT factories stay registered so callers get this error instead of a stale import.
_VISION_SFT_DEFERRED_MESSAGE = (
    "V4.1 multimodal SFT dataloader is deferred to the follow-up PR; "
    "the legacy SFT dataset path was removed with the canonical vision migration."
)

_A5_TEXT_PREQUANTIZE_FQNS = [
    ".attention.wq_b",
    ".attention.wkv",
    ".attention.wo_a",
    ".attention.wo_b",
    ".attention.indexer.wq_b",
    ".feed_forward.shared_experts.w2",
]
_A5_PREQUANTIZE_FQNS = [*_A5_TEXT_PREQUANTIZE_FQNS, ".engram.gate.wkv"]

# The 128-rank full recipe uses this.
_A5_PREQUANTIZE_FQNS_FULL = [
    ".attention.wq_b",
    ".attention.wo_a",
    ".feed_forward.routed_experts.w13",
    ".feed_forward.routed_experts.w2",
]


def _v41_muon_profile(model: DeepSeekV41Model.Config) -> MuonOptimizerProfile:
    """Build the V4.1-owned parameter and FlexShard policy for Muon.

    Same sharding policy as the DSV4 profile where the parameter spaces
    overlap (per-head ``wq_b``/``wo_a`` BlockShard, expert-sharded routed
    GEMMs, Owned for the rest).  V4.1 differences: no MTP depths, no
    ``hc_head``, no compressor APE.  The indexer parameters do receive LI
    gradients on the new baseline, but they stay on the AdamW fallback group
    together with the vision tower and every 1-D parameter — this profile
    does not change the parameter policy the verified stacks ran with.
    """
    model_config = model
    # FSDP folds the (dp_shard, cp) storage mesh into the single
    # ``dp_shard_cp`` axis when context parallelism is enabled.  ComputeLayout
    # resolution filters declarations by the parameter's actual storage mesh,
    # so keep every axis name to cover CP/non-CP, eager and GraphTrainer runs.
    dense_dp_axes = (
        MeshAxisName.DP_SHARD.value,
        f"{MeshAxisName.DP_SHARD.value}_{MeshAxisName.CP.value}",
        "fsdp",
    )
    owned = make_owned_layout(dense_dp_axes)
    owned_attention_projections = {"wq_a": owned, "wkv": owned, "wo_b": owned}
    attention_projections = (*owned_attention_projections, "wq_b", "wo_a")
    expert_projections = ("w13", "w2")
    routed_expert_projections = ("w13.weight", "w2.weight")
    compressor_projections = ("wkv", "wgate")
    hc_pre_modules = ("hc_attn_pre", "hc_ffn_pre")
    expert_sharding = make_expert_layout(dense_dp_axes)

    compute_sharding_by_fqn: dict[str, ComputeLayout] = {}
    bucket_configs: list[BucketConfig] = []
    common_patterns: list[str] = []
    routed_patterns: list[str] = []
    for layer_id, layer_config in enumerate(model_config.layers):
        attention = layer_config.attention
        attention_shardings = {
            f"layers.{layer_id}.attention.{projection}.weight": compute_sharding
            for projection, compute_sharding in owned_attention_projections.items()
        }
        # ``wq_b`` stores one [head_dim, q_lora_rank] matrix per head and
        # ``wo_a`` one [o_lora_rank, per_group_in] matrix per group, both
        # flattened on dim 0; BlockShard computes Muon per matrix.
        attention_shardings[f"layers.{layer_id}.attention.wq_b.weight"] = ComputeLayout(
            shardings_by_mesh_axis={
                axis: BlockShard(dim=0, block_sizes=(attention.head_dim,)) for axis in dense_dp_axes
            },
            compute_dtype=torch.bfloat16,
        )
        attention_shardings[f"layers.{layer_id}.attention.wo_a.weight"] = ComputeLayout(
            shardings_by_mesh_axis={
                axis: BlockShard(dim=0, block_sizes=(attention.wo_a.out_features,)) for axis in dense_dp_axes
            },
            compute_dtype=torch.bfloat16,
        )
        # Every layer carries a compressor; only the sources own weights.
        for projection in compressor_projections:
            if getattr(attention.compressor, projection, None) is not None:
                attention_shardings[f"layers.{layer_id}.attention.compressor.{projection}.weight"] = owned
        attention_shardings[f"layers.{layer_id}.hc_attn_pre.hc_fn"] = owned
        dense_shardings = {
            f"layers.{layer_id}.feed_forward.shared_experts.{projection}.weight": owned
            for projection in expert_projections
        }
        dense_shardings[f"layers.{layer_id}.feed_forward.router.gate.weight"] = owned
        dense_shardings[f"layers.{layer_id}.hc_ffn_pre.hc_fn"] = owned
        if layer_config.engram is not None:
            # q_weight/k_weight are normalization scales, not projections.
            dense_shardings[f"layers.{layer_id}.engram.gate.wkv.weight"] = owned
        routed_shardings = {
            f"layers.{layer_id}.feed_forward.routed_experts.{projection}": expert_sharding
            for projection in routed_expert_projections
        }
        compute_sharding_by_fqn.update(attention_shardings)
        compute_sharding_by_fqn.update(dense_shardings)
        compute_sharding_by_fqn.update(routed_shardings)
        common_patterns.extend((*attention_shardings, *dense_shardings))
        routed_patterns.extend(routed_shardings)
        # Pair layers to expose more independent Owned work, but keep routed
        # experts separate to bound redistribution buffers.
        if layer_id % 2 == 1 or layer_id == len(model_config.layers) - 1:
            name = f"layers.{layer_id - layer_id % 2}-{layer_id}"
            bucket_configs.append(BucketConfig(name=f"{name}.common", patterns=tuple(common_patterns)))
            bucket_configs.append(BucketConfig(name=f"{name}.routed", patterns=tuple(routed_patterns)))
            common_patterns.clear()
            routed_patterns.clear()

    muon_pattern = (
        r"(?:"
        rf"attention\.(?:{'|'.join(attention_projections)})\.weight|"
        rf"attention\.compressor\.(?:{'|'.join(compressor_projections)})\.weight|"
        rf"feed_forward\.shared_experts\.(?:{'|'.join(expert_projections)})\.weight|"
        rf"feed_forward\.routed_experts\.(?:{'|'.join(routed_expert_projections)})|"
        r"feed_forward\.router\.gate\.weight|"
        r"engram\.gate\.wkv\.weight|"
        rf"(?:{'|'.join(hc_pre_modules)})\.hc_fn" + r")$"
    )
    profile = MuonOptimizerProfile(
        muon_pattern=muon_pattern,
        compute_sharding_by_fqn=compute_sharding_by_fqn,
        bucket_configs=tuple(bucket_configs),
    )
    return with_lora_compute_layouts(model, profile)


def _v41_optimizer_config(model: DeepSeekV41Model.Config, *, include_engram_table: bool = True) -> OptimizerConfig:
    has_engram = any(layer.engram is not None for layer in model.layers)
    profile = _v41_muon_profile(model)
    optimizers: list[BaseOptimizer.Config] = [
        DistMuon.Config(
            pattern=profile.muon_pattern,
            compute_sharding_by_fqn=profile.compute_sharding_by_fqn,
            bucket_configs=profile.bucket_configs,
            lr=1e-5,
            ns_steps=10,
            adjust_lr_fn="match_rms_adamw",
        ),
        AdamW.Config(pattern=r".*", lr=1e-5, eps=1e-8, fused=True, foreach=False),
    ]
    # LoRA freezes the host table.  Omitting its sparse group avoids the empty
    # parameter-group error while preserving the Muon/AdamW split for every
    # remaining trainable parameter.  CPT/SFT retain the table group.
    if has_engram and include_engram_table:
        optimizers.insert(
            0,
            EngramTableOptimizerConfig(pattern=r".*\.engram\.table\.weight$", lr=5e-5, betas=(0.9, 0.95), eps=1e-6),
        )
    if has_engram:
        return HostSparseOptimizersContainer.Config(optimizers=optimizers)
    return OptimizerConfig(optimizers=optimizers)


def _vision_dataloader_config(
    *,
    dataset: str = "cc12m-test",
    dataset_path: str | None = None,
    num_packing_bins: int = 0,
    per_doc_alignment: int = 1,
    max_num_documents: int | None = None,
    seed: int = 42,
    shuffle: bool = True,
    repeat: bool = True,
):
    """The multimodal CPT loader, for a multimodal model only.

    Imported here rather than at module scope: the multimodal dataset stack pulls in the
    image-preprocessing dependencies, and a text-only run must not need them.
    """
    from torchtitan_npu.models.deepseek_v4_1.vision.data import vision_dataloader_config

    return vision_dataloader_config(
        dataset=dataset,
        dataset_path=dataset_path,
        num_packing_bins=num_packing_bins,
        per_doc_alignment=per_doc_alignment,
        max_num_documents=max_num_documents,
        seed=seed,
        shuffle=shuffle,
        repeat=repeat,
    )


def _vision_sft_dataloader_config(
    model: DeepSeekV41Model.Config,
    *,
    dataset_path: str = _DEFAULT_SFT_DATASET,
    image_root: str = "",
    thinking_mode: str = "chat",
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    reasoning_effort: str | None = None,
) -> GrainDataLoader.Config:
    """Raise until the V4.1 multimodal SFT dataloader returns in the follow-up PR."""
    raise NotImplementedError(_VISION_SFT_DEFERRED_MESSAGE)


def _flash_overrides(
    *,
    a5: bool,
    fused_attention: bool,
    dispatcher: Literal["asc", "asc_deepep", "asc_moonep"] = "asc",
    swap_optimizer: bool = True,
    qat: bool = False,
) -> list[OverrideImport]:
    """Build the Flash override list for the selected hardware and training path."""
    result: list[OverrideImport] = ["torchtitan_npu.override.common.rms_norm.asc"]
    result.append("torchtitan_npu.override.deepseek_v4_1.mhc.asc_hc_post")
    if swap_optimizer:
        result.append("torchtitan_npu.override.common.optimizer.swap_optimizer")
    result.append(f"torchtitan_npu.override.common.rope.{'asc_partial' if a5 else 'asc_complex'}")
    if a5:
        result.append("torchtitan_npu.override.common.swiglu_group.asc")
        result.append("torchtitan_npu.override.common.swiglu_group.asc_shared_experts")
    if fused_attention:
        result.extend(
            [
                "torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc",
                "torchtitan_npu.override.deepseek_v4_1.lightning_indexer.asc",
            ]
        )
    if a5 and not qat:
        result.append("torchtitan_npu.override.deepseek_v4_1.mhc.asc_hc_premix")
    result.append(f"torchtitan_npu.override.common.token_dispatcher.{dispatcher}")
    return result


def _apply_dispatcher_transforms(
    config: TrainerEx.Config,
    *,
    dispatcher: Literal["asc", "asc_deepep", "asc_moonep"],
) -> TrainerEx.Config:
    """Apply the selected EP dispatcher and, for MoonEP, the experts config."""
    if dispatcher == "asc":
        return config
    from torchtitan.config.transform import ModelConfigTransform, TokenDispatcherTransform, apply_transforms
    from torchtitan.models.common.moe.token_dispatcher import DeepEPTokenDispatcher

    capacity = dispatcher_capacity(
        num_tokens=config.training.num_tokens_per_microbatch_per_dp_rank,
        parallelism=config.parallelism,
    )
    transforms: list[ModelConfigTransform] = [
        TokenDispatcherTransform(
            dispatcher=DeepEPTokenDispatcher,
            num_max_tokens_per_rank=capacity,
            kwargs={"absorb_router_scores": True},
        )
    ]
    if dispatcher == "asc_moonep":
        from torchtitan_npu.override.common.moonep import MoonEPExpertsTransform

        transforms.append(MoonEPExpertsTransform())
    return apply_transforms(config, transforms)


def _make_trainer_config(
    flavor: str,
    *,
    seq_len: int | None = None,
    converters=None,
    parallelism: ParallelismConfig | None = None,
    hf_assets_path: str | None = None,
    num_tokens_per_microbatch: int | None = None,
    engram: EngramArgs | None = None,
    engram_enabled: bool = True,
) -> DeepSeekV41Trainer.Config:
    """Assemble the base V4.1 model and trainer configuration."""
    if seq_len is None:
        seq_len = 512 if "debugmodel" in flavor else 4096
    parallelism = parallelism or ParallelismConfig()
    hf_assets_path = hf_assets_path or os.environ.get("HF_ASSETS_PATH") or _DEFAULT_HF_ASSETS_PATH
    num_tokens = num_tokens_per_microbatch if num_tokens_per_microbatch is not None else seq_len
    model = build_model_config(
        flavor,
        converters=converters,
        parallelism=parallelism,
        seq_len=seq_len,
        tokenizer_path=f"{hf_assets_path.rstrip('/')}/tokenizer.json",
        engram=engram,
    )
    model = derive(
        model,
        type(model),
        fp32_param_patterns=(
            "layers.*.hc_attn_pre.*",
            "layers.*.hc_ffn_pre.*",
            "layers.*.attention.attn_sink",
        ),
        local_compile_regions=[],
    )
    if not engram_enabled:
        for layer in model.layers:
            layer.engram = None
    if parallelism.context_parallel_degree > 1:
        from torchtitan_npu.override.deepseek_v4.context_parallel import configure_context_parallel
        from torchtitan_npu.override.deepseek_v4.cp_metadata import document_alignment

        model = configure_context_parallel(model, parallelism)
        per_doc_alignment = document_alignment(model.compress_ratios, parallelism)
    else:
        per_doc_alignment = compression_alignment(model.compress_ratios)

    if isinstance(model, DeepSeekV41MultimodalModel.Config):
        dataloader = _vision_dataloader_config(per_doc_alignment=per_doc_alignment)
    else:
        dataloader = GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(
                dataset=SingleDatasetConfig(
                    source=HuggingFaceRandomAccessSource.Config(
                        path="json",
                        split="train",
                        load_dataset_kwargs={"data_files": _DEFAULT_TEXT_DATA_FILES},
                    ),
                    processor=AlignedTextProcessor.Config(per_doc_alignment=per_doc_alignment),
                    post_filters=(lambda sample: sample is not None,),
                ),
            ),
        )

    if isinstance(model, DeepSeekV41MultimodalModel.Config):
        # Imported locally: the vision data module pulls in the image-preprocessing
        # dependencies, which a text-only run must not need.
        from torchtitan_npu.models.deepseek_v4_1.vision.data import DeepSeekMultiModalTokenizer

        tokenizer = DeepSeekMultiModalTokenizer.Config(**DEEPSEEK_V4_1_SPECIAL_TOKENS)
    else:
        tokenizer = HuggingFaceTokenizer.Config()

    return DeepSeekV41Trainer.Config(
        engram_enabled=engram_enabled,
        hf_assets_path=hf_assets_path,
        tokenizer=tokenizer,
        dataloader=dataloader,
        model=model,
        parallelism=parallelism,
        training=TrainingConfig(
            disable_cuda_graphs=True,
            num_tokens_per_microbatch_per_dp_rank=num_tokens,
            max_context_length=seq_len,
            steps=100,
        ),
        loss=FP32HeadGradChunkedLoss.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model),
            ),
        ),
        optim=OptimConfig(
            optimizer=_v41_optimizer_config(model),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=20,
                decay_type="cosine",
                min_lr_factor=0.01,
            ),
        ),
        override=OverrideConfig(imports=["torchtitan_npu.override.common.rope.workaround"]),
        activation_remat=FullActivationRematConfig(),
        metrics=MetricsProcessor.Config(log_freq=1),
        comm=CommConfig(init_timeout_seconds=7200, train_timeout_seconds=600),
        checkpointer=None,
        profiler=CANNProfiler.Config(
            enable_profiling=False,
            save_traces_folder="profiling_path",
            extension=ProfilerExtensionConfig(
                enable_online_parse=False, profiler_start=6, profiler_end=7, profile_ranks=[0]
            ),
        ),
    )


def deepseek_v4_1_flash_4layers_24experts_text_a5(
    *, parallelism: ParallelismConfig, block_fp8: bool = False
) -> DeepSeekV41Trainer.Config:
    """Run the first four Flash layers with the A5 fused text operators and DeepEP."""
    config = _make_trainer_config(
        "deepseek_v4_1_flash_40layers_24experts_text",
        seq_len=512,
        parallelism=parallelism,
        hf_assets_path="tests/assets/deepseek_v3",
        engram_enabled=False,
    )
    # Retain the V4.1 A5 Muon swap path in both precisions, without the vision tower.
    config.override.imports = _flash_overrides(
        a5=True, fused_attention=True, dispatcher="asc_deepep", swap_optimizer=True
    )
    config = _apply_dispatcher_transforms(config, dispatcher="asc_deepep")
    model = config.model
    model.layers = model.layers[:4]
    model.n_layers = len(model.layers)
    model.compress_ratios = model.compress_ratios[: model.n_layers]
    model.kv_source_layers = tuple(i for i in model.kv_source_layers if i < model.n_layers)
    model.index_source_layers = tuple(i for i in model.index_source_layers if i < model.n_layers)
    # The candidate pool starts at layer 20, outside this prefix.
    model.candidate_source_layer = -1
    config.optim.optimizer = _v41_optimizer_config(model)
    if block_fp8:
        quantization = config.extension.quantization
        quantization.enable_quantized_training = True
        quantization.recipe = "all_block_fp8"
        quantization.enable_fsdp_prequantize = True
        quantization.fsdp_prequantize_fqns = list(_A5_TEXT_PREQUANTIZE_FQNS)
    return config


def _apply_lora(config: TrainerEx.Config) -> TrainerEx.Config:
    from torchtitan.config.transform import apply_transforms

    from torchtitan_npu.models.common.deepseek_lora import deepseek_v4_lora_transform

    return apply_transforms(config, [deepseek_v4_lora_transform()])


def deepseek_v4_1_debugmodel_text(
    *, parallelism: ParallelismConfig | None = None, seq_len: int | None = None
) -> DeepSeekV41Trainer.Config:
    return _make_trainer_config(
        "deepseek_v4_1_debugmodel_text",
        parallelism=parallelism,
        seq_len=seq_len,
        hf_assets_path="tests/assets/deepseek_v3",
    )


def deepseek_v4_1_debugmodel_multimodal(
    *, parallelism: ParallelismConfig | None = None, hf_assets_path: str | None = None
) -> DeepSeekV41Trainer.Config:
    """Build the multimodal debug model for image-caption pretraining."""
    return _make_trainer_config("deepseek_v4_1_debugmodel", parallelism=parallelism, hf_assets_path=hf_assets_path)


def deepseek_v4_1_debugmodel_text_hmc_megamoe() -> TrainerEx.Config:
    """Build the eager BF16 text recipe for four A3 ranks with FSDP2 and EP4."""
    config = deepseek_v4_1_debugmodel_text(
        parallelism=ParallelismConfig(data_parallel_shard_degree=4, expert_parallel_degree=4),
    )
    return with_hmc_megamoe(config)


def deepseek_v4_1_debugmodel_multimodal_sft(
    *,
    dataset_path: str = "/path/to/train.jsonl",
    thinking_mode: str = "chat",
) -> TrainerEx.Config:
    """Deferred: the V4.1 multimodal SFT dataloader is not available in this release."""
    raise NotImplementedError(_VISION_SFT_DEFERRED_MESSAGE)


def deepseek_v4_1_flash_40layers_16experts_text(
    *, parallelism: ParallelismConfig | None = None, a5: bool = False
) -> TrainerEx.Config:
    """Build the 16-expert text pretraining recipe for eight ranks at 2K context."""
    config = _make_trainer_config(
        "deepseek_v4_1_flash_40layers_16experts_text",
        seq_len=2048,
        parallelism=parallelism or ParallelismConfig(data_parallel_shard_degree=8, expert_parallel_degree=8),
    )
    config.override.imports = _flash_overrides(a5=a5, fused_attention=True)
    return config


def deepseek_v4_1_flash_40layers_16experts_text_mega_moe() -> TrainerEx.Config:
    """Build the 8-rank A3 text recipe with CANN MegaMoE."""
    config = deepseek_v4_1_flash_40layers_16experts_text()
    capacity = dispatcher_capacity(
        num_tokens=config.training.num_tokens_per_microbatch_per_dp_rank,
        parallelism=config.parallelism,
    )
    # MegaMoE does its own dispatch; the entry replaces the token dispatcher
    # override, which claims a nested config node.
    dispatcher_override = "torchtitan_npu.override.common.token_dispatcher.asc"
    config.override.imports = [entry for entry in config.override.imports if entry != dispatcher_override]
    config.override.imports.append(
        ("torchtitan_npu.override.common.mega_moe.asc", {"num_max_tokens_per_rank": capacity})
    )
    return config


def deepseek_v4_1_flash_40layers_16experts_text_hmc_megamoe() -> TrainerEx.Config:
    """Use HyperMulticore routed experts in the eight-rank A3 Flash text eager recipe."""
    return with_hmc_megamoe(deepseek_v4_1_flash_40layers_16experts_text())


def deepseek_v4_1_flash_40layers_24experts_multimodal_mega_moe_block_fp8(
    *,
    steps: int | None = None,
    compile_model: bool = True,
) -> TrainerEx.Config:
    """Build the 8-rank A5 multimodal block-FP8 recipe with the fused A8W8 training pair."""
    config = deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8()
    model = config.model
    assert isinstance(model, DeepSeekV41Model.Config)
    if compile_model:
        model.block_compile = ModelCompileConfig()
    config.activation_remat = ActivationRematConfig(save_regions=list(_A5_BLOCK_FP8_SELECTIVE_SAVE_REGIONS))
    config.training.enable_activation_offload = True
    config.training.activation_offload_block_input = True
    config.training.activation_offload_regions = []
    config.training.activation_offload_keep_last_n_blocks = 1
    tokens = 2 * config.training.max_context_length
    config.training.num_tokens_per_microbatch_per_dp_rank = tokens
    config.training.steps = 40 if steps is None else steps
    config.optim.lr_scheduler.total_steps = config.training.steps
    config.optim.lr_scheduler.warmup_steps = 2
    config.optim.lr_scheduler.decay_ratio = 1.0
    # MegaMoE owns the expert FFN and its fused SwiGLU, so the token-dispatcher
    # and swiglu_group overrides (which claim nested config nodes) must go.
    config.override.imports = [
        entry
        for entry in config.override.imports
        if not (isinstance(entry, str) and ("token_dispatcher" in entry or "swiglu_group" in entry))
    ]
    # The base installs the DeepEP dispatcher; the fused op does its own dispatch
    # and only borrows the dispatcher's dedicated EP mesh.
    from torchtitan_npu.patches.torchtitan.models.common.token_dispatcher import (
        AllToAllTokenDispatcher,
        DeepEPTokenDispatcher,
    )

    for _, experts, _, _ in config.model.traverse(RoutedExperts.Config):
        if isinstance(experts.token_dispatcher, DeepEPTokenDispatcher.Config):
            experts.token_dispatcher = AllToAllTokenDispatcher.Config(
                num_experts=experts.token_dispatcher.num_experts,
                top_k=experts.token_dispatcher.top_k,
                absorb_router_scores=experts.token_dispatcher.absorb_router_scores,
            )
    capacity = dispatcher_capacity(
        num_tokens=config.training.num_tokens_per_microbatch_per_dp_rank,
        parallelism=config.parallelism,
    )
    config.override.imports.append(
        ("torchtitan_npu.extensions.adaptor.torchao.mx_mega_moe.asc", {"num_max_tokens_per_rank": capacity})
    )
    return config


def deepseek_v4_1_flash_40layers_16experts_multimodal(
    *, parallelism: ParallelismConfig | None = None
) -> TrainerEx.Config:
    """Build the 16-expert multimodal pretraining recipe for eight A3 ranks at 2K context."""
    config = _make_trainer_config(
        "deepseek_v4_1_flash_40layers_16experts_vision",
        seq_len=2048,
        parallelism=parallelism or ParallelismConfig(data_parallel_shard_degree=8, expert_parallel_degree=8),
    )
    config.override.imports = _flash_overrides(a5=False, fused_attention=True)
    return config


def deepseek_v4_1_flash_40layers_16experts_multimodal_hmc_megamoe() -> TrainerEx.Config:
    """Use MegaMoE routed experts in the eight-rank A3 Flash multimodal eager recipe."""
    return with_hmc_megamoe(deepseek_v4_1_flash_40layers_16experts_multimodal())


def deepseek_v4_1_flash_40layers_16experts_multimodal_sft() -> TrainerEx.Config:
    """Deferred: the V4.1 multimodal SFT dataloader is not available in this release."""
    raise NotImplementedError(_VISION_SFT_DEFERRED_MESSAGE)


def deepseek_v4_1_flash_40layers_16experts_text_lora() -> TrainerEx.Config:
    """Build the 16-expert text LoRA recipe for eight ranks at 2K context."""
    config = _make_trainer_config(
        "deepseek_v4_1_flash_40layers_16experts_text",
        seq_len=2048,
        parallelism=ParallelismConfig(data_parallel_shard_degree=8, expert_parallel_degree=8),
    )
    config.optim.optimizer = OptimizerConfig(optimizers=[AdamW.Config(pattern=r".*", lr=1e-5, eps=1e-6)])
    config = _apply_lora(config)
    config.checkpointer = DeepSeekV41LoRACheckpointManager.Config(periodic_save_adapter_only=False)
    return config


def deepseek_v4_1_flash_40layers_24experts_multimodal_bf16() -> TrainerEx.Config:
    """Build the 24-expert multimodal BF16 recipe with the DeepEP dispatcher."""
    return _flash_40layers_24experts_bf16_a5(multimodal=True, dispatcher="asc_deepep")


def deepseek_v4_1_flash_40layers_24experts_multimodal_bf16_moonep() -> TrainerEx.Config:
    """Build the 24-expert multimodal BF16 recipe with the MoonEP dispatcher."""
    return _flash_40layers_24experts_bf16_a5(multimodal=True, dispatcher="asc_moonep")


def deepseek_v4_1_flash_40layers_24experts_multimodal_bf16_moonep_compile() -> TrainerEx.Config:
    """Compile the 8-rank BF16 MoonEP recipe using transformer block compilation."""
    config = deepseek_v4_1_flash_40layers_24experts_multimodal_bf16_moonep()
    assert isinstance(config.model, DeepSeekV41Model.Config)
    config.model.block_compile = ModelCompileConfig()
    # Keep a padding slot even when the caption fills the entire context.
    config.dataloader.max_num_documents = 1
    config.training.steps = 10
    config.optim.lr_scheduler.warmup_steps = 2
    return config


def _flash_40layers_24experts_bf16_a5(
    *, multimodal: bool, dispatcher: Literal["asc", "asc_deepep", "asc_moonep"] = "asc_deepep"
) -> TrainerEx.Config:
    flavor = "deepseek_v4_1_flash_40layers_24experts_" + ("multimodal" if multimodal else "text")
    config = _make_trainer_config(
        flavor,
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=8,
            expert_parallel_degree=8,
            fsdp_reshard_after_forward="always",
        ),
    )
    config.override.imports = _flash_overrides(a5=True, fused_attention=True, dispatcher=dispatcher)
    return _apply_dispatcher_transforms(config, dispatcher=dispatcher)


def deepseek_v4_1_flash_40layers_24experts_text_bf16_a5_hmc_megamoe() -> TrainerEx.Config:
    """Build the eight-rank A5 text eager recipe with BF16 MegaMoE."""
    return with_hmc_megamoe(_flash_40layers_24experts_bf16_a5(multimodal=False, dispatcher="asc"))


def deepseek_v4_1_flash_40layers_24experts_multimodal_bf16_a5_hmc_megamoe() -> TrainerEx.Config:
    """Build the eight-rank A5 multimodal eager recipe with BF16 MegaMoE."""
    return with_hmc_megamoe(_flash_40layers_24experts_bf16_a5(multimodal=True, dispatcher="asc"))


def _multimodal_block_fp8_a5(*, dispatcher: Literal["asc", "asc_deepep"]) -> TrainerEx.Config:
    config = _flash_40layers_24experts_bf16_a5(multimodal=True, dispatcher=dispatcher)
    config.training.num_tokens_per_train_step = 64 * config.training.max_context_length
    quantization = config.extension.quantization
    quantization.enable_quantized_training = True
    quantization.recipe = "all_block_fp8"
    quantization.enable_fsdp_prequantize = True
    quantization.fsdp_prequantize_fqns = list(_A5_PREQUANTIZE_FQNS)
    # Prefer the meshconcur algorithm for allgather.
    if not os.environ.get("HCCL_ALGO"):
        os.environ["HCCL_ALGO"] = "allgather:sole{level0=meshconcur}"
    return config


def deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8() -> TrainerEx.Config:
    """Build the 8-rank multimodal case with the A5 block-FP8 policy."""
    return _multimodal_block_fp8_a5(dispatcher="asc_deepep")


def deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_hmc_megamoe() -> TrainerEx.Config:
    """Use HMC in place of DeepEP and the routed grouped linears."""
    return with_hmc_megamoe(_multimodal_block_fp8_a5(dispatcher="asc"))


# High-ROI light projections + shared experts + 8-layer indexer retained on HBM across all 40
# layers (uniform single compiled graph), paired with async CPU offload of block inputs (L0..38).
_A5_BLOCK_FP8_SELECTIVE_SAVE_REGIONS = (
    "*attention.wo_b.*",
    "*attention.wq_a.*",
    "*attention.wkv.*",
    "*attention.compressor.*",
    "*attention.indexer.*",
    "*engram.gate.wkv.*",
    "*shared_experts.w13.*",
    "*shared_experts.w2.*",
)


def _a5_block_fp8_round_robin(*, dispatcher: Literal["asc", "asc_deepep"] = "asc_deepep") -> TrainerEx.Config:
    config = _multimodal_block_fp8_a5(dispatcher=dispatcher)
    _configure_round_robin_batch(config)
    config.training.steps = 40
    config.optim.lr_scheduler.total_steps = 40
    config.optim.lr_scheduler.warmup_steps = 2
    config.optim.lr_scheduler.decay_ratio = 1.0
    return config


def _configure_round_robin_batch(config: TrainerEx.Config) -> None:
    from torchtitan_npu.models.deepseek_v4_1.moe import RoundRobinDeepSeekV41Router

    model = config.model
    assert isinstance(model, DeepSeekV41Model.Config)
    tokens = 2 * config.training.max_context_length
    config.training.num_tokens_per_microbatch_per_dp_rank = tokens
    for layer in model.layers:
        moe = layer.feed_forward
        # For MoE load balance
        moe.router = derive(moe.router, RoundRobinDeepSeekV41Router.Config)
        if hasattr(moe.routed_experts.token_dispatcher, "num_max_tokens_per_rank"):
            moe.routed_experts.token_dispatcher.num_max_tokens_per_rank = tokens


def _configure_a5_block_fp8_compile(
    config: TrainerEx.Config,
    *,
    save_regions: Sequence[str] = _A5_BLOCK_FP8_SELECTIVE_SAVE_REGIONS,
) -> TrainerEx.Config:
    assert isinstance(config.model, DeepSeekV41Model.Config)
    config.model.block_compile = ModelCompileConfig()
    # Each unpacked row has one caption document. Padding segments have separate slots.
    config.dataloader.max_num_documents = 1
    config.activation_remat = ActivationRematConfig(save_regions=list(save_regions))
    config.training.enable_activation_offload = True
    config.training.activation_offload_block_input = True
    config.training.activation_offload_regions = []
    config.training.activation_offload_keep_last_n_blocks = 1
    return config


def deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_compile() -> TrainerEx.Config:
    """Build the 8-rank A5 multimodal block-FP8 compiled recipe with selective remat and block-input offload."""
    return _configure_a5_block_fp8_compile(_a5_block_fp8_round_robin())


def deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_compile_hmc_megamoe() -> TrainerEx.Config:
    """Build the 8-rank A5 multimodal block-FP8 compiled recipe with HyperMulticore MegaMoE."""
    # Keep MegaMoE's selective checkpoint (up + route state, ~16 GiB) resident on
    # HBM in place of the ~19.3 GiB dense save regions, while retaining the base
    # recipe's block-input CPU offload without adding region-level offload traffic.
    config = _configure_a5_block_fp8_compile(
        _a5_block_fp8_round_robin(dispatcher="asc"),
        save_regions=("*megamoe*",),
    )
    return with_hmc_megamoe(
        config,
        use_fx=True,
        forward_dispatch_dtype="mxfp8",
        token_reduction="default",
    )


def deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_compile_no_load_balance() -> TrainerEx.Config:
    """Keep the compiled Block FP8 recipe and restore the model's learned routing."""
    from torchtitan_npu.models.deepseek_v4_1.moe import DeepSeekV41Router

    config = deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_compile()
    assert isinstance(config.model, DeepSeekV41Model.Config)
    for layer in config.model.layers:
        moe = layer.feed_forward
        moe.router = derive(moe.router, DeepSeekV41Router.Config)
    return config


def _block_fp8_moonep_compile(*, transport: Literal["bf16", "mxfp8"]) -> TrainerEx.Config:
    from torchtitan.config.transform import apply_transforms

    from torchtitan_npu.override.common.moonep import MoonEPExpertsTransform

    config = deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_compile_no_load_balance()
    # The base recipe already set the token dispatcher capacity and score handling.
    imports = config.override.imports
    index = imports.index("torchtitan_npu.override.common.token_dispatcher.asc_deepep")
    imports[index] = "torchtitan_npu.override.common.token_dispatcher.asc_moonep"
    config.extension.quantization.all_to_all_quant_format = "mxfp8" if transport == "mxfp8" else None
    return apply_transforms(config, [MoonEPExpertsTransform()])


def deepseek_v4_1_flash_40layers_24experts_multimodal_all_block_fp8_moonep_all_to_all_compile() -> TrainerEx.Config:
    return _block_fp8_moonep_compile(transport="mxfp8")


def deepseek_v4_1_flash_40layers_24experts_multimodal_all_block_fp8_moonep_no_all_to_all_compile() -> TrainerEx.Config:
    return _block_fp8_moonep_compile(transport="bf16")


def deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_local_compile() -> TrainerEx.Config:
    """Use localcompile with the block recipe's round-robin routing and 40-step schedule."""
    config = _a5_block_fp8_round_robin()
    assert isinstance(config.model, DeepSeekV41Model.Config)
    config.extension.quantization.skip_w2_gemm_replay = True
    config.model.local_compile_regions = [
        "deepseek_v41_engram",
        "deepseek_v41_qkv_projection",
        "deepseek_v41_output_projection",
        "sparse_indexer_aux_kl",
        "moe_pre_w2_weighting",
        "deepseek_v41_final_collapse",
        "fusion_limited_cross_entropy",
    ]
    config.loss.loss_fn = derive(config.loss.loss_fn, FusionLimitedCrossEntropyLoss.Config)
    return config


def deepseek_v4_1_flash_40layers_24experts_multimodal_qat() -> TrainerEx.Config:
    """Build the 8-rank A5 multimodal QAT case with MXFP4 and quantized sparse attention."""
    config = deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8()
    config.override.imports = _flash_overrides(a5=True, fused_attention=True, dispatcher="asc_deepep", qat=True)
    quantization = config.extension.quantization
    quantization.enable_mxfp4_qat = True
    quantization.li_quantization = "mxfp4"
    quantization.enable_sparse_attention_quantization = True
    return config


def deepseek_v4_1_flash_40layers_24experts_multimodal_sft() -> TrainerEx.Config:
    """Deferred: the V4.1 multimodal SFT dataloader is not available in this release."""
    raise NotImplementedError(_VISION_SFT_DEFERRED_MESSAGE)


def deepseek_v4_1_flash_40layers_24experts_multimodal_lora() -> TrainerEx.Config:
    """Build the 24-expert multimodal LoRA recipe for eight ranks."""
    config = _make_trainer_config(
        "deepseek_v4_1_flash_40layers_24experts_multimodal",
        seq_len=4096,
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=8,
            expert_parallel_degree=8,
            fsdp_reshard_after_forward="always",
        ),
    )
    config.optim.optimizer = OptimizerConfig(optimizers=[AdamW.Config(pattern=r".*", lr=1e-5, eps=1e-6)])
    config = _apply_lora(config)
    config.checkpointer = DeepSeekV41LoRACheckpointManager.Config(
        periodic_save_adapter_only=False,
        last_save_in_peft=False,
    )
    return config
