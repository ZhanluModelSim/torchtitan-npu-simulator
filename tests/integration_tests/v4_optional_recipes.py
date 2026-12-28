# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native configurations for optional DeepSeek-V4 integration suites."""

import os

from torchtitan.components.optim import EMA
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import TokenDispatcherTransform, transform_model_config_

from torchtitan_npu.config import QuantizationExtensionConfig
from torchtitan_npu.extensions.torchtitan.components.checkpoint import CheckpointManager
from torchtitan_npu.patches.torchtitan.models.common.token_dispatcher import DeepEPTokenDispatcher
from torchtitan_npu_recipes.tests.ci.deepseek_v4 import deepseek_v4_debugmodel_sft
from torchtitan_npu_recipes.tests.models.deepseek_v4 import (
    deepseek_v4_debugmodel,
    deepseek_v4_flash_43layers_16experts_eager_fp8,
)
from torchtitan_npu_recipes.tests.models.deepseek_v4_1 import deepseek_v4_1_flash_4layers_24experts_text_a5


def _integration_run(config):
    config.training.steps = 2
    config.training.disable_cuda_graphs = True
    config.metrics.enable_tensorboard = True
    config.metrics.log_freq = 1
    config.metrics.save_tb_folder = f"tb_phase_{os.environ.get('TT_NPU_INTEGRATION_PHASE', '0')}"
    return config


def _a5_four_cards():
    return ParallelismConfig(
        data_parallel_shard_degree=4,
        expert_parallel_degree=4,
        fsdp_reshard_after_forward="always",
    )


def _a5_flash_run(config):
    seq_len = config.training.max_context_length
    config.training.num_tokens_per_microbatch_per_dp_rank = seq_len
    config.training.num_tokens_per_train_step = 4 * seq_len
    config.debug.seed = 42
    return _integration_run(config)


def _a5_v4_flash(seq_len=512):
    config = deepseek_v4_flash_43layers_16experts_eager_fp8(
        parallelism=_a5_four_cards(),
        hf_assets_path="tests/assets/deepseek_v3",
        seq_len=seq_len,
    )
    transform_model_config_(
        config.model,
        [
            TokenDispatcherTransform(
                dispatcher=DeepEPTokenDispatcher,
                num_max_tokens_per_rank=seq_len,
                kwargs={"absorb_router_scores": True},
            )
        ],
    )
    # Match the A5 CPT fused operators. The V4-specific norm and RoPE entries
    # exclude compressor subtrees, which the compressor override owns.
    config.override.imports = [
        "torchtitan_npu.override.deepseek_v4.common.rms_norm",
        "torchtitan_npu.override.deepseek_v4.lightning_indexer.asc",
        "torchtitan_npu.override.deepseek_v4.sparse_attn.asc",
        "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_pre",
        "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_post",
        "torchtitan_npu.override.deepseek_v4.common.rope",
        "torchtitan_npu.override.deepseek_v4.compressor.asc",
        "torchtitan_npu.override.common.swiglu_group.asc",
        "torchtitan_npu.override.common.swiglu_group.asc_shared_experts",
        "torchtitan_npu.override.common.token_dispatcher.asc_deepep",
    ]
    return _a5_flash_run(config)


def dsv4_flash_a5_4p_ep4_eager():
    return _a5_v4_flash()


def dsv4_flash_a5_4p_ep4_eager_bf16():
    config = _a5_v4_flash()
    # Same A5 fused operators as the FP8 case; only the precision differs.
    config.extension.quantization = QuantizationExtensionConfig()
    return config


def dsv41_flash_a5_4p_ep4_eager_bf16():
    return _a5_flash_run(deepseek_v4_1_flash_4layers_24experts_text_a5(parallelism=_a5_four_cards()))


def dsv41_flash_a5_4p_ep4_eager_block_fp8():
    config = deepseek_v4_1_flash_4layers_24experts_text_a5(parallelism=_a5_four_cards(), block_fp8=True)
    return _a5_flash_run(config)


def dsv4_prequantize_fallback_fsdp4():
    config = deepseek_v4_debugmodel(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=4,
            expert_parallel_degree=1,
            fsdp_reshard_after_forward="always",
        ),
        seq_len=256,
    )
    # FSDP4 splits wq_a into [32, 256] (fallback) but wq_b into [2048, 128] (FP8).
    config.extension.quantization = QuantizationExtensionConfig(
        enable_quantized_training=True,
        recipe="all_block_fp8",
        enable_fsdp_prequantize=True,
        fsdp_prequantize_fqns=[".attention.wq_a", ".attention.wq_b", ".invalid.module", "lm_head"],
    )
    return _a5_flash_run(config)


def dsv4_mxfp4_communication_fsdp2():
    config = deepseek_v4_debugmodel(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=2,
            expert_parallel_degree=1,
            fsdp_reshard_after_forward="always",
        ),
        hf_assets_path="tests/assets/deepseek_v3",
        seq_len=256,
    )
    config.training.num_tokens_per_microbatch_per_dp_rank = 256
    config.training.num_tokens_per_train_step = 512
    quantization = config.extension.quantization
    quantization.enable_quantized_training = True
    quantization.recipe = "all_block_fp8"
    quantization.enable_mxfp4_qat = True
    quantization.enable_fsdp_prequantize = True
    quantization.fsdp_prequantize_dtype = "mxfp4"
    return _integration_run(config)


def dsv4_mxfp8_standard_alltoall_ep2():
    config = deepseek_v4_debugmodel(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=2,
            expert_parallel_degree=2,
            fsdp_reshard_after_forward="always",
        ),
        hf_assets_path="tests/assets/deepseek_v3",
        seq_len=256,
    )
    config.training.num_tokens_per_microbatch_per_dp_rank = 256
    config.training.num_tokens_per_train_step = 512
    config.extension.quantization.enable_quantized_training = True
    config.extension.quantization.recipe = "all_block_fp8"
    config.extension.quantization.all_to_all_quant_format = "mxfp8"
    return _integration_run(config)


def dsv4_grain_sft():
    assets = os.environ.get("DSV4_SFT_ASSETS")
    if not assets or not os.environ.get("DSV4_SFT_DATASET"):
        raise ValueError("DSV4_SFT_ASSETS and DSV4_SFT_DATASET are required for the Grain SFT case")
    config = deepseek_v4_debugmodel_sft(
        parallelism=ParallelismConfig(data_parallel_shard_degree=1, expert_parallel_degree=1),
        hf_assets_path=assets,
        seq_len=512,
    )
    config.training.num_tokens_per_microbatch_per_dp_rank = 512
    config.training.num_tokens_per_train_step = 512
    return _integration_run(config)


def dsv4_ema_ep2_fsdp2():
    config = deepseek_v4_debugmodel(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=2,
            expert_parallel_degree=2,
            fsdp_reshard_after_forward="always",
        ),
        hf_assets_path="tests/assets/deepseek_v3",
    )
    config.training.num_tokens_per_train_step = 4096
    config.optim.ema = EMA.Config(decays=[0.5], offload_to_cpu=True)
    config.checkpointer = CheckpointManager.Config(interval=1, last_save_model_only=False)
    return _integration_run(config)
