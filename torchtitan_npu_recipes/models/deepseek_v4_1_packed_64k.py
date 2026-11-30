# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Paired 64K text LoRA recipes for 16 logical A3 devices."""

import json
import os
from pathlib import Path

from torchtitan.components.optim import LRSchedulersContainer
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig

from torchtitan_npu.extensions.experiment.moe_offload.replica_routing import configure_replica_placement
from torchtitan_npu_recipes.models import deepseek_v4_1

_MODEL_OVERRIDES = (
    "torchtitan_npu.override.common.rope.asc_complex",
    "torchtitan_npu.override.common.rms_norm.asc",
    ("torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc", {"a3_csa_reference": True, "a3_query_tile": 128}),
    "torchtitan_npu.override.deepseek_v4_1.lightning_indexer.asc",
    "torchtitan_npu.override.deepseek_v4_1.mhc.asc_hc_post",
    "torchtitan_npu.override.common.token_dispatcher.asc",
)


def _training_config(recipe, *, dataloader=None, load_only=True):
    if "WORLD_SIZE" in os.environ:
        world_size = int(os.environ["WORLD_SIZE"])
    else:
        nodes = len([address for address in os.getenv("NODE_IPS", "").split(",") if address.strip()]) or 1
        world_size = int(os.getenv("NGPU", "16")) * int(os.getenv("NNODES", str(nodes)))
    if world_size != 16:
        raise ValueError("The A3 64K comparison requires 16 logical devices")
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=2,
        data_parallel_replicate_degree=1,
        expert_parallel_degree=16,
        context_parallel_degree=8,
        tensor_parallel_degree=1,
        pipeline_parallel_degree=1,
        fsdp_reshard_after_forward="always",
        enable_sequence_parallel=True,
    )
    model_path = os.environ["HF_ASSETS_PATH"]
    config = recipe(parallelism=parallelism, seq_len=65536, hf_assets_path=model_path, model_overrides=_MODEL_OVERRIDES)
    if dataloader is not None:
        config.dataloader = dataloader
    elif data_files := os.getenv("TRAIN_DATA_FILES"):
        config.dataloader.dataset.dataset.source.load_dataset_kwargs["data_files"] = data_files
    else:
        raise ValueError("Provide a training dataloader or set TRAIN_DATA_FILES for the 64K recipe")
    steps = int(os.getenv("STEPS", "1041"))
    if config.model.max_context_length != 65536:
        raise ValueError("The packed model must be configured for 65536 tokens")
    config.training.num_tokens_per_microbatch_per_dp_rank = 65536
    config.training.num_tokens_per_train_step = 8 * 65536
    config.training.steps = steps
    config.training.disable_cuda_graphs = True
    config.metrics.log_freq = 1
    config.training.dtype = "bfloat16"
    config.activation_remat = FullActivationRematConfig()
    config.training.enable_activation_offload = True
    config.loss.num_chunks = 8
    config.debug.seed = 42
    for group in config.optim.optimizer.optimizers:
        group.lr = 1e-7
    config.optim.lr_scheduler = LRSchedulersContainer.Config(warmup_steps=0, total_steps=steps, min_lr_factor=1.0)
    config.checkpointer.initial_load_path = model_path
    config.checkpointer.initial_load_in_hf = True
    config.checkpointer.initial_load_in_hf_quantized = True
    config.checkpointer.initial_load_model_only = True
    config.checkpointer.folder = os.getenv("CKPT_SAVE_LOAD_PATH", "checkpoint")
    config.checkpointer.load_only = load_only
    config.comm.init_timeout_seconds = 1800
    config.comm.train_timeout_seconds = 1800
    config.override.imports = ["torchtitan_npu.override.common.fp32_master_adamw.novaswap"]
    return config


def owner(*, dataloader=None, load_only=True):
    """Run all routed experts on their owners."""
    recipe = getattr(deepseek_v4_1, "deepseek_v4_1_flash_text_lora_packed", None)
    if recipe is None:
        raise RuntimeError("The A3 64K recipe requires the DeepSeek V4.1 packed LoRA recipe")
    return _training_config(recipe, dataloader=dataloader, load_only=load_only)


def _five_replica_placements():
    placements = json.loads(Path(os.environ["EXPERT_PLACEMENT_PATH"]).read_text())
    if any(len(slots) != 5 for layer in placements for slots in layer):
        raise ValueError("Expected five replica slots per rank")
    if not any(expert >= 0 for layer in placements for slots in layer for expert in slots):
        raise ValueError("Expected at least one enabled replica")
    return placements


def _add_five_replicas(config, placements=None):
    if placements is None:
        placements = _five_replica_placements()
    configure_replica_placement(config, placements, min_transfer=512, max_active=26)
    return config


def five_replicas(*, dataloader=None, load_only=True):
    """Use the same configuration with five physical replica slots per EP rank."""
    placements = _five_replica_placements()
    return _add_five_replicas(owner(dataloader=dataloader, load_only=load_only), placements)
