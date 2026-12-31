# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek V4 debug and reduced-model training configurations."""

import os
from typing import Literal

from torchtitan.config import derive
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import ModelConfigConverter
from torchtitan.distributed.activation_remat import ActivationRematConfig, FullActivationRematConfig
from torchtitan.models.common.moe import RoutedExperts

from torchtitan_npu.config import ModelCompileConfig, OptimizerConfig
from torchtitan_npu.config.configs import KVNormQuantizationConfig
from torchtitan_npu.extensions.torchtitan.trainer import TrainerEx
from torchtitan_npu.models.common.moe import dispatcher_capacity
from torchtitan_npu.models.deepseek_v4 import build_model_config
from torchtitan_npu.models.deepseek_v4.model import DeepSeekV4Model
from torchtitan_npu_recipes.models.deepseek_v4 import _A5_PREQUANTIZE_FQNS, _dsv4_optimizer_config, _trainer_config
from torchtitan_npu_recipes.tests._mega_moe import with_hmc_megamoe


def _eager_observability(config: TrainerEx.Config) -> None:
    config.debug.print_config = True
    config.profiler.enable_profiling = False
    config.profiler.save_traces_folder = "profiling_path"
    config.profiler.extension.enable_online_parse = False
    config.profiler.extension.profiler_start = 6
    config.profiler.extension.profiler_end = 7
    config.profiler.extension.profile_ranks = [0]
    config.comm.init_timeout_seconds = 7200
    config.comm.train_timeout_seconds = 600


def _eager_optimizer(model: DeepSeekV4Model.Config, *, name: Literal["AdamW", "Muon"] = "Muon") -> OptimizerConfig:
    if name == "AdamW":
        from torchtitan.components.optim import AdamW

        return OptimizerConfig(
            optimizers=[
                AdamW.Config(
                    pattern=r".*",
                    lr=1e-5,
                    betas=(0.9, 0.95),
                    eps=1e-8,
                    weight_decay=0.1,
                    fused=True,
                    foreach=False,
                )
            ]
        )
    return _dsv4_optimizer_config(model, lr=1e-5)


def deepseek_v4_debugmodel(
    *,
    num_mtp_layers: int = 0,
    converters: list[ModelConfigConverter.Config] | None = None,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 2048,
    hf_assets_path: str | None = None,
    data_files: str = "tests/assets/c4_test/data.json",
    per_doc_alignment: int | None = None,
) -> TrainerEx.Config:
    parallelism = parallelism or ParallelismConfig(expert_parallel_degree=1, fsdp_reshard_after_forward="always")
    config = _trainer_config(
        build_model_config(
            "debugmodel",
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
    config.hf_assets_path = hf_assets_path or "tests/assets/deepseek_v3"
    return config


def deepseek_v4_flash_43layers_16experts_eager_bf16(
    *,
    num_mtp_layers: int = 0,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 4096,
    hf_assets_path: str = "/path/to/DeepSeekV4_tokenizer",
    data_files: str = "tests/assets/c4_test/data.json",
    per_doc_alignment: int = 128,
) -> TrainerEx.Config:
    """Build 8-rank Flash eager BF16 CPT on A3 with EP8/FSDP8, Muon and fused ops."""
    parallelism = parallelism or ParallelismConfig(
        expert_parallel_degree=8,
        data_parallel_shard_degree=8,
        data_parallel_replicate_degree=1,
        tensor_parallel_degree=1,
        pipeline_parallel_degree=1,
        context_parallel_degree=1,
        fsdp_reshard_after_forward="always",
    )
    config = _trainer_config(
        build_model_config(
            "deepseek_v4_flash_43layers_16experts",
            parallelism=parallelism,
            seq_len=seq_len,
            num_mtp_layers=num_mtp_layers,
            converters=None,
        ),
        num_mtp_layers=num_mtp_layers,
        parallelism=parallelism,
        hf_assets_path=hf_assets_path,
        data_files=data_files,
        per_doc_alignment=per_doc_alignment,
    )
    config.training.num_tokens_per_microbatch_per_dp_rank = seq_len
    config.training.num_tokens_per_train_step = 64 * seq_len
    config.training.steps = 100
    config.optim.optimizer = _eager_optimizer(config.model)
    config.activation_remat = FullActivationRematConfig()
    _eager_observability(config)
    config.override.imports = [
        "torchtitan_npu.override.common.rms_norm.asc",
        "torchtitan_npu.override.deepseek_v4.lightning_indexer.asc",
        "torchtitan_npu.override.deepseek_v4.sparse_attn.asc",
        "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_pre",
        "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_post",
        "torchtitan_npu.override.common.optimizer.swap_optimizer",
        "torchtitan_npu.override.common.rope.asc_complex",
        "torchtitan_npu.override.common.token_dispatcher.asc",
    ]
    return config


def deepseek_v4_flash_43layers_16experts_mega_moe_bf16(
    *,
    num_mtp_layers: int = 0,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 4096,
    hf_assets_path: str = "/path/to/DeepSeekV4_tokenizer",
    data_files: str = "tests/assets/c4_test/data.json",
    per_doc_alignment: int = 128,
) -> TrainerEx.Config:
    """Build the 8-rank A3 Flash eager BF16 recipe with CANN MegaMoE."""
    config = deepseek_v4_flash_43layers_16experts_eager_bf16(
        num_mtp_layers=num_mtp_layers,
        parallelism=parallelism,
        seq_len=seq_len,
        hf_assets_path=hf_assets_path,
        data_files=data_files,
        per_doc_alignment=per_doc_alignment,
    )
    capacity = dispatcher_capacity(
        num_tokens=config.training.num_tokens_per_microbatch_per_dp_rank,
        parallelism=config.parallelism,
    )
    # MegaMoE replaces the token dispatcher and the expert FFN with one fused op,
    # so its override entry substitutes ``token_dispatcher.asc``; the two claim
    # nested config nodes and the override loader rejects enabling them together.
    dispatcher_override = "torchtitan_npu.override.common.token_dispatcher.asc"
    config.override.imports = [entry for entry in config.override.imports if entry != dispatcher_override]
    config.override.imports.append(
        ("torchtitan_npu.override.common.mega_moe.asc", {"num_max_tokens_per_rank": capacity})
    )
    return config


def deepseek_v4_flash_43layers_16experts_eager_bf16_hmc_megamoe(
    *,
    num_mtp_layers: int = 0,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 4096,
    hf_assets_path: str | None = None,
    data_files: str = "tests/assets/c4_test/data.json",
    per_doc_alignment: int = 128,
) -> TrainerEx.Config:
    """Build the A3 Flash eager BF16 recipe with HyperMulticore routed experts."""
    config = deepseek_v4_flash_43layers_16experts_eager_bf16(
        num_mtp_layers=num_mtp_layers,
        parallelism=parallelism,
        seq_len=seq_len,
        hf_assets_path=hf_assets_path,
        data_files=data_files,
        per_doc_alignment=per_doc_alignment,
    )
    return with_hmc_megamoe(config)


def deepseek_v4_flash_43layers_16experts_mega_moe_block_fp8_compile(
    *,
    num_mtp_layers: int = 0,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 4096,
    hf_assets_path: str | None = None,
    data_files: str = "tests/assets/c4_test/data.json",
    per_doc_alignment: int | None = None,
    steps: int | None = None,
    compile_model: bool = True,
) -> TrainerEx.Config:
    """Build the 8-rank A5 FP8 Flash recipe with the fused A8W8 training pair."""
    config = deepseek_v4_flash_43layers_16experts_eager_fp8(
        num_mtp_layers=num_mtp_layers,
        parallelism=parallelism,
        seq_len=seq_len,
        hf_assets_path=hf_assets_path or os.environ.get("HF_ASSETS_PATH"),
        data_files=data_files,
        per_doc_alignment=per_doc_alignment,
        # The fused op does its own dispatch and requires the stock dispatcher.
        use_deepep=False,
    )
    model = config.model
    assert isinstance(model, DeepSeekV4Model.Config)
    if compile_model:
        model.block_compile = ModelCompileConfig()
    # Save small dense Linears and routed_experts.w2 while recomputing the
    # three largest activation projections (wq_b, wo_a, routed_experts.w13).
    config.activation_remat = ActivationRematConfig(
        save_regions=["*"],
        recompute_regions=[
            "*attention.wq_b*",
            "*attention.wo_a*",
            "*routed_experts.w13*",
        ],
    )
    if steps is not None:
        config.training.steps = steps

    # MegaMoE replaces the token dispatcher and the expert FFN (including its
    # SwiGLU), so the overrides claiming those nested config nodes must go.
    config.override.imports = [
        entry
        for entry in config.override.imports
        if not (isinstance(entry, str) and ("token_dispatcher" in entry or "swiglu_group" in entry))
    ]
    capacity = dispatcher_capacity(
        num_tokens=config.training.num_tokens_per_microbatch_per_dp_rank,
        parallelism=config.parallelism,
    )
    config.override.imports.append(
        ("torchtitan_npu.extensions.adaptor.torchao.mx_mega_moe.asc", {"num_max_tokens_per_rank": capacity})
    )
    return config


def deepseek_v4_flash_43layers_16experts_eager_fp8(
    *,
    num_mtp_layers: int = 0,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 4096,
    hf_assets_path: str | None = None,
    data_files: str = "tests/assets/c4_test/data.json",
    per_doc_alignment: int | None = None,
    use_deepep: bool | None = None,
) -> TrainerEx.Config:
    """Build 8-rank Flash eager block-FP8 configuration on A5."""
    config = deepseek_v4_flash_43layers_16experts_eager_bf16(
        num_mtp_layers=num_mtp_layers,
        parallelism=parallelism,
        seq_len=seq_len,
        hf_assets_path=hf_assets_path,
        data_files=data_files,
        per_doc_alignment=128 if per_doc_alignment is None else per_doc_alignment,
    )
    assert config.model is not None
    assert config.parallelism is not None
    if use_deepep is None:
        use_deepep = config.parallelism.expert_parallel_degree > 1
    if use_deepep:
        if config.parallelism.expert_parallel_degree <= 1:
            raise ValueError("DeepEP requires expert_parallel_degree > 1.")
        from torchtitan_npu.patches.torchtitan.models.common.token_dispatcher import DeepEPTokenDispatcher

        for _, experts, _, _ in config.model.traverse(RoutedExperts.Config):
            dispatcher = experts.token_dispatcher
            experts.token_dispatcher = DeepEPTokenDispatcher.Config(
                num_experts=dispatcher.num_experts,
                top_k=dispatcher.top_k,
                hidden_dim=experts.w13.in_features,
                num_max_tokens_per_rank=2 * seq_len,
                absorb_router_scores=True,
            )
    # Fused A5 overrides matching the production A5 recipe without swap_optimizer.
    config.override.imports = [
        "torchtitan_npu.override.deepseek_v4.common.rms_norm",
        "torchtitan_npu.override.deepseek_v4.lightning_indexer.asc",
        "torchtitan_npu.override.deepseek_v4.sparse_attn.asc",
        "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_pre",
        "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_post",
        "torchtitan_npu.override.deepseek_v4.common.rope_partial",
        "torchtitan_npu.override.deepseek_v4.compressor.asc",
        "torchtitan_npu.override.common.swiglu_group.asc",
        "torchtitan_npu.override.common.swiglu_group.asc_shared_experts",
        *(
            ["torchtitan_npu.override.common.token_dispatcher.asc_deepep"]
            if use_deepep
            else ["torchtitan_npu.override.common.token_dispatcher.asc"]
        ),
    ]
    config.training.num_tokens_per_microbatch_per_dp_rank = 2 * seq_len
    quantization = config.extension.quantization
    quantization.enable_quantized_training = True
    quantization.recipe = "all_block_fp8"
    quantization.enable_fsdp_prequantize = True
    quantization.fsdp_prequantize_fqns = list(_A5_PREQUANTIZE_FQNS)
    quantization.li_quantization = "fp8"
    quantization.kv_norm_quantization = KVNormQuantizationConfig(
        format="mxfp8",
        fqns=[".attention.kv_norm", ".attention.compressor.norm", ".attention.compressor_128.norm"],
        block_size=64,
    )
    # Prefer the meshconcur algorithm for allgather.
    if not os.environ.get("HCCL_ALGO"):
        os.environ["HCCL_ALGO"] = "allgather:sole{level0=meshconcur}"
    return config


def deepseek_v4_flash_43layers_16experts_block_fp8_compile(
    *,
    num_mtp_layers: int = 0,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 4096,
    hf_assets_path: str | None = None,
    data_files: str = "tests/assets/c4_test/data.json",
    per_doc_alignment: int | None = None,
) -> TrainerEx.Config:
    """Build 8-rank A5 block-FP8 compiled recipe with round-robin routing and selective GEMM remat."""
    from torchtitan_npu.models.deepseek_v4.moe import RoundRobinDeepSeekV4Router

    config = deepseek_v4_flash_43layers_16experts_eager_fp8(
        num_mtp_layers=num_mtp_layers,
        parallelism=parallelism,
        seq_len=seq_len,
        hf_assets_path=hf_assets_path or os.environ.get("HF_ASSETS_PATH"),
        data_files=data_files,
        per_doc_alignment=per_doc_alignment,
    )
    model = config.model
    assert isinstance(model, DeepSeekV4Model.Config)
    model.block_compile = ModelCompileConfig()
    for layer in (*model.layers, *(model.mtp_layers or ())):
        moe = layer.feed_forward
        moe.router = derive(moe.router, RoundRobinDeepSeekV4Router.Config)
    # Save small dense Linears and routed_experts.w2 while recomputing the
    # three largest activation projections (wq_b, wo_a, routed_experts.w13).
    config.activation_remat = ActivationRematConfig(
        save_regions=["*"],
        recompute_regions=[
            "*attention.wq_b*",
            "*attention.wo_a*",
            "*routed_experts.w13*",
        ],
    )
    return config


def deepseek_v4_flash_43layers_16experts_eager_block_fp8_hmc_megamoe(
    *,
    seq_len: int = 4096,
    hf_assets_path: str | None = None,
    data_files: str = "tests/assets/c4_test/data.json",
) -> TrainerEx.Config:
    """Use A5 block FP8 with Block FP8 routed experts."""
    config = deepseek_v4_flash_43layers_16experts_eager_fp8(
        seq_len=seq_len,
        hf_assets_path=hf_assets_path or os.environ.get("HF_ASSETS_PATH") or "tests/assets/deepseek_v3",
        data_files=data_files,
    )
    return with_hmc_megamoe(config)


def deepseek_v4_flash_43layers_16experts_eager_fp8_qat(
    *,
    num_mtp_layers: int = 0,
    parallelism: ParallelismConfig | None = None,
    seq_len: int = 4096,
    hf_assets_path: str | None = None,
    data_files: str = "tests/assets/c4_test/data.json",
    per_doc_alignment: int | None = None,
) -> TrainerEx.Config:
    """Build 8-rank Flash eager block-FP8 with MXFP4 QAT on A5."""
    config = deepseek_v4_flash_43layers_16experts_eager_fp8(
        num_mtp_layers=num_mtp_layers,
        parallelism=parallelism,
        seq_len=seq_len,
        hf_assets_path=hf_assets_path or os.environ.get("HF_ASSETS_PATH"),
        data_files=data_files,
        per_doc_alignment=per_doc_alignment,
    )
    config.extension.quantization.enable_mxfp4_qat = True
    config.extension.quantization.li_quantization = "mxfp4"
    return config


def _flash_43layers_16experts_bf16_a5(
    *,
    hf_assets_path: str = "tests/assets/deepseek_v3",
    data_files: str = "tests/assets/c4_test/data.json",
) -> TrainerEx.Config:
    config = deepseek_v4_flash_43layers_16experts_eager_bf16(
        hf_assets_path=hf_assets_path,
        data_files=data_files,
    )
    config.override.imports.remove("torchtitan_npu.override.common.optimizer.swap_optimizer")
    config.training.num_tokens_per_microbatch_per_dp_rank = 2 * config.training.max_context_length
    config.training.steps = 5
    config.debug.seed = 42
    return config


def deepseek_v4_flash_43layers_16experts_local_compile_bf16_a5(
    *,
    hf_assets_path: str = "tests/assets/deepseek_v3",
    data_files: str = "tests/assets/c4_test/data.json",
) -> TrainerEx.Config:
    """Build a five-step 8-rank A5 Flash example with BF16, Full AC and local compilation."""
    config = _flash_43layers_16experts_bf16_a5(hf_assets_path=hf_assets_path, data_files=data_files)
    config.model.local_compile_regions = ["loss", "fp32_to_bf16_split", "rope"]
    return config


def deepseek_v4_flash_43layers_16experts_local_compile_bf16_a5_hmc_megamoe(
    *,
    hf_assets_path: str = "tests/assets/deepseek_v3",
    data_files: str = "tests/assets/c4_test/data.json",
) -> TrainerEx.Config:
    """Build the 8-rank A5 Flash BF16 recipe with MegaMoE, Full AC and local compilation."""
    config = deepseek_v4_flash_43layers_16experts_local_compile_bf16_a5(
        hf_assets_path=hf_assets_path, data_files=data_files
    )
    return with_hmc_megamoe(config)


def deepseek_v4_flash_1p_2k(
    *,
    hf_assets_path: str = "/path/to/DeepSeekV4_tokenizer",
    data_files: str = "tests/assets/c4_test/data.json",
    per_doc_alignment: int = 128,
    parallelism: ParallelismConfig | None = None,
    steps: int = 100,
) -> TrainerEx.Config:
    parallelism = parallelism or ParallelismConfig(
        fsdp_reshard_after_forward="always",
        expert_parallel_degree=1,
        data_parallel_shard_degree=1,
        data_parallel_replicate_degree=1,
    )
    config = deepseek_v4_debugmodel(
        parallelism=parallelism,
        seq_len=2048,
        hf_assets_path=hf_assets_path,
        data_files=data_files,
        per_doc_alignment=per_doc_alignment,
    )
    config.training.num_tokens_per_microbatch_per_dp_rank = 2048
    config.training.num_tokens_per_train_step = -1
    config.training.steps = steps
    config.optim.optimizer = _eager_optimizer(config.model)
    _eager_observability(config)
    config.override.imports = [
        "torchtitan_npu.override.common.rms_norm.asc",
        "torchtitan_npu.override.common.rope.asc_complex",
        "torchtitan_npu.override.deepseek_v4.lightning_indexer.asc",
        (
            "torchtitan_npu.override.deepseek_v4.sparse_attn.asc",
            {"num_heads": 16, "index_num_heads": 8},
        ),
        "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_pre",
        "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_post",
        "torchtitan_npu.override.common.token_dispatcher.asc",
    ]
    config.override.imports.append("torchtitan_npu.override.common.optimizer.swap_optimizer")
    return config
