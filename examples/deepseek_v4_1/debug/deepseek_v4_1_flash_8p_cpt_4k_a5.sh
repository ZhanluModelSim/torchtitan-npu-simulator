#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# A5 wrapper around the common DeepSeek-V4.1 Flash CPT launcher (natural MoE
# routing, 24 experts, 1M/head Host Engram matching 128P 16M 1:1 per card,
# Block-FP8 + MXFP8 MoonEP, MBS=2, SelectiveAC with NovaSwap activation offload,
# keep-unsharded-across-GA FSDP, and DistMuon swap; <= 80 GiB/card host RAM).
# Append CLI arguments to override the defaults below:
#   ./examples/deepseek_v4_1/debug/deepseek_v4_1_flash_8p_cpt_4k_a5.sh --training.steps 20

set -euo pipefail

# Prefer the meshconcur algorithm for allgather.
export HCCL_ALGO="${HCCL_ALGO:-"allgather:sole{level0=meshconcur}"}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# A5 dispatches MoE through DeepEP/MoonEP by default; USE_GOLDEN=1 keeps the
# reference recipe on the standard dispatcher (both inherit the 1M/head Host
# Engram default from deepseek_v4_1_flash_8p_cpt_4k_a3.sh).
if [[ "${USE_GOLDEN:-0}" == "1" ]]; then
    export CONFIG="${CONFIG:-deepseek_v4_1_flash_40layers_24experts_multimodal}"
    QUANTIZATION_ARGS=(
        --extension.quantization.enable-quantized-training
        --extension.quantization.recipe all_block_fp8
        --extension.quantization.enable-fsdp-prequantize
        --extension.quantization.fsdp-prequantize-fqns .attention.wq_b,.attention.wo_a,.attention.wkv,.attention.wo_b,.attention.indexer.wq_b,.moe.shared_experts.w2,.engram.gate.wkv
    )
    exec bash "${SCRIPT_DIR}/deepseek_v4_1_flash_8p_cpt_4k_a3.sh" \
        "${QUANTIZATION_ARGS[@]}" \
        "$@"
fi

export CONFIG="${CONFIG:-deepseek_v4_1_flash_40layers_24experts_multimodal_deepep}"

# Multi-stream memory reuse and FSDP compute-stream allocation
export TORCHTITAN_NPU_FSDP_AG_ALLOC_ON_COMPUTE_STREAM="${TORCHTITAN_NPU_FSDP_AG_ALLOC_ON_COMPUTE_STREAM:-1}"
export TORCHTITAN_NPU_FSDP_RS_ALLOC_ON_COMPUTE_STREAM="${TORCHTITAN_NPU_FSDP_RS_ALLOC_ON_COMPUTE_STREAM:-1}"
export MULTI_STREAM_MEMORY_REUSE="${MULTI_STREAM_MEMORY_REUSE:-2}"

export MBS="${MBS:-2}"

# Offload DistMuon states with 2 resident groups (512 MiB cap)
MUON_SWAP_RESIDENT_GROUPS="${MUON_SWAP_RESIDENT_GROUPS:-2}"
MUON_SWAP_GROUP_MAX_MB="${MUON_SWAP_GROUP_MAX_MB:-512}"
DEFAULT_OPTIMIZER_OVERRIDES="torchtitan_npu.override.common.optimizer.swap_optimizer={\"muon_swap_resident_groups\":${MUON_SWAP_RESIDENT_GROUPS},\"muon_swap_group_max_mb\":${MUON_SWAP_GROUP_MAX_MB}}"
export OPTIMIZER_OVERRIDES="${OPTIMIZER_OVERRIDES-${DEFAULT_OPTIMIZER_OVERRIDES}}"

# Activation Checkpoint strategy (allowed: selective | full | memory-budget | none).
AC_MODE="${AC_MODE:-selective}"

SAC_SAVE_OP_EDITS=(
    -torch.ops.aten.mm.default
    -torch.ops.aten.linear.default
    -torch.ops.aten.addmm.default
    -torch.ops.aten._scaled_mm.default
    -torch.ops.aten.bmm.default
    +torch.ops.torchtitan_npu.moonep_plan.default
    +torch.ops.torchtitan_npu.moonep_dispatch.default
    +torch.ops.torchtitan_npu.moonep_dispatch_quantized.default
    +torch.ops.torchtitan_npu.moonep_combine.default
    +torch.ops.torchtitan_npu.host_engram_lookup.default
    +torch.ops.cann_ops_transformer.lightning_indexer.default
)
SAC_SAVE_MM_FQNS=(
    attention.wo_b
    attention.wq_a
    attention.wkv
    moe.shared_experts.w1
    moe.shared_experts.w3
)
SAC_EDITS_JOINED="$(IFS=,; printf %s "${SAC_SAVE_OP_EDITS[*]}")"
SAC_MM_FQNS_JOINED="$(IFS=,; printf %s "${SAC_SAVE_MM_FQNS[*]}")"
SAC_DEFAULT_OVERRIDE="torchtitan_npu.override.common.activation_checkpoint.update_save_ops={\"edits\":\"${SAC_EDITS_JOINED}\",\"save_mm_shapes_by_fqns\":\"${SAC_MM_FQNS_JOINED}\"}"

# A5 fused ops with MoonEP for natural-routing hot-expert balancing.
# USE_TILELANG=1 swaps mHC pre/post to the TileLang overrides.
if [[ -z "${CLI_OVERRIDES:-}" ]]; then
    if [[ "${USE_TILELANG:-0}" == "1" ]]; then
        export MHC_POST_OVERRIDE=torchtitan_npu.override.deepseek_v4_1.tilelang.tilelang_hc_post
        MHC_PRE_OVERRIDE="torchtitan_npu.override.deepseek_v4_1.tilelang.tilelang_hc_pre"
    else
        MHC_PRE_OVERRIDE="torchtitan_npu.override.deepseek_v4_1.mhc.asc_hc_premix"
    fi
    CLI_OVERRIDES="torchtitan_npu.override.common.rope.asc_partial \
                   torchtitan_npu.override.common.swiglu_group.asc \
                   torchtitan_npu.override.common.swiglu_group.asc_shared_experts \
                   torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc \
                   torchtitan_npu.override.deepseek_v4_1.lightning_indexer.asc \
                   ${MHC_PRE_OVERRIDE} \
                   torchtitan_npu.override.common.token_dispatcher.asc_moonep"
    if [[ "${AC_MODE}" == "selective" ]]; then
        CLI_OVERRIDES+=" ${SAC_OVERRIDE:-${SAC_DEFAULT_OVERRIDE}}"
    fi
    export CLI_OVERRIDES
fi

# Block-FP8 FSDP prequantization selects 64-aligned dense shards at DP_SHARD=8
# (routed experts excluded at EFSDP=1). MXFP8 all-to-all handles token/replica transport.
# After changing CONFIG or DP_SHARD, check for high-precision all-gather fallback warnings.
QUANTIZATION_ARGS=(
    --extension.quantization.enable-quantized-training
    --extension.quantization.recipe all_block_fp8
    --extension.quantization.enable-fsdp-prequantize
    --extension.quantization.fsdp-prequantize-fqns .attention.wq_b,.attention.wo_a,.attention.wkv,.attention.wo_b,.attention.indexer.wq_b,.moe.shared_experts.w2,.engram.gate.wkv
    --extension.quantization.all-to-all-quant-format mxfp8
)

DATALOADER_ARGS=(
    --dataloader.num-workers 1
    --dataloader.prefetch-factor 8
    --dataloader.pin-memory
)

TRAINING_ARGS=(
    --parallelism.fsdp-reshard-after-forward never
    --training.fsdp-keep-unsharded-across-ga
    --training.enable-activation-offload
    --training.activation-offload-skip-last-layers 2
    --training.activation-offload-min-bytes 209715200
    --training.activation-offload-prefetch-depth 2
    --training.novaswap-pinned-cache-gb 52
)

# Tyro treats activation-checkpoint:<mode> (AC_MODE) as a subcommand: it must
# follow all regular options and override targets.
exec bash "${SCRIPT_DIR}/deepseek_v4_1_flash_8p_cpt_4k_a3.sh" \
    "${QUANTIZATION_ARGS[@]}" \
    "${DATALOADER_ARGS[@]}" \
    "${TRAINING_ARGS[@]}" \
    "$@" \
    activation-checkpoint:"${AC_MODE}"
