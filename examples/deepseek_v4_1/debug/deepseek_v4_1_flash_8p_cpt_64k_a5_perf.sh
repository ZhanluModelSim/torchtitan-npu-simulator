#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Single-node 8-card A5 performance-optimized equivalent of
# ../deepseek_v4_1_flash_cpt_1m_a5.sh:
# scales 128-card (384 experts, EP=128, CP=128, SEQ_LEN=1M -> 8192 tokens/card,
# 3 experts/card) down by 16x to 8 cards (24 experts, EP=8, CP=8, SEQ_LEN=64K
# -> 8192 tokens/card, 3 experts/card) while keeping strict BF16, torch.compile,
# GA=8, Muon/AdamW/SparseAdam hyperparameters, and 5-digit Eager accuracy parity.
# Append CLI arguments to override the defaults below:
#   ./examples/deepseek_v4_1/debug/deepseek_v4_1_flash_8p_cpt_64k_a5_perf.sh --training.steps 5 --profiler.enable-profiling

set -euo pipefail

# Shrink host-side Engram tables on a single node (full 16M rows needs ~2.4TiB
# host RAM across 8 ranks; set TORCHTITAN_ENGRAM_TABLE_ROWS=1000000 for exact
# per-rank row parity with 128-card 16M).
export TORCHTITAN_ENGRAM_TABLE_ROWS="${TORCHTITAN_ENGRAM_TABLE_ROWS:-100000}"

NGPU="${NGPU:-8}"
WORLD_SIZE="${NGPU}"

# Model (40 layers, 24 experts, text-only, DeepEP -> 3 experts/card at EP=8)
MODULE="${MODULE:-torchtitan_npu.models.deepseek_v4_1}"
CONFIG="${CONFIG:-deepseek_v4_1_flash_40layers_24experts_text_deepep}"

# Dataloader & Checkpoint
DATASET="${DATASET:-c4_test}"
DATASET_PATH="${DATASET_PATH:-}" # optional; unset keeps the upstream dataset source
HF_ASSETS_PATH="${HF_ASSETS_PATH:-/path/to/tokenizer}"
CKPT_SAVE_LOAD_PATH="${CKPT_SAVE_LOAD_PATH:-/path/to/save_ckpt}"
CKPT_INIT_LOAD_PATH="${CKPT_INIT_LOAD_PATH:-/path/to/init_load_ckpt}"

# Parallelism
TP=1
PP=1
EP="${EP:-8}"
CP="${CP:-8}"
DP_SHARD="${DP_SHARD:-1}"
NUM_EXPERTS="${NUM_EXPERTS:-24}"
if (( WORLD_SIZE <= 0 || DP_SHARD <= 0 || EP <= 0 || CP <= 0 || NUM_EXPERTS <= 0 || WORLD_SIZE % DP_SHARD != 0 || WORLD_SIZE % EP != 0 || WORLD_SIZE % (DP_SHARD * CP * TP * PP) != 0 || NUM_EXPERTS % EP != 0 )); then
    echo "Invalid topology: WORLD_SIZE must divide into DP_SHARD/CP/EP groups; EP must divide NUM_EXPERTS (${NUM_EXPERTS})." >&2
    exit 1
fi
DP_REPLICATE=$((WORLD_SIZE / (DP_SHARD * CP * TP * PP)))
SPMD_BACKEND="spmd_types"

# Quantization (defaults to BF16; append --extension.quantization.enable-quantized-training
# to switch to block-FP8 training).
QUANTIZATION_ARGS=(
    --extension.quantization.no-enable-quantized-training
    --extension.quantization.recipe all_block_fp8
    --extension.quantization.enable-fsdp-prequantize
    --extension.quantization.fsdp-prequantize-fqns .attention.wq_b,.attention.wo_a,.attention.wkv,.attention.wo_b,.attention.indexer.wq_b,.moe.shared_experts.w2,.engram.gate.wkv
)

# Training (64K / CP8 = 8192 tokens/card, matching 1M / CP128)
SEQ_LEN="${SEQ_LEN:-65536}"
PER_DOC_ALIGNMENT="${PER_DOC_ALIGNMENT:-$((CP * 2))}"
MBS="${MBS:-1}"
GBS="${GBS:-8}"
STEPS="${STEPS:-40}"
ACT_OFFLOAD_MIN_BYTES="${ACT_OFFLOAD_MIN_BYTES:-33554432}"
ACT_OFFLOAD_PREFETCH_DEPTH="${ACT_OFFLOAD_PREFETCH_DEPTH:-2}"
ACT_OFFLOAD_SKIP_LAST_LAYERS="${ACT_OFFLOAD_SKIP_LAST_LAYERS:-2}"
# Peak offloaded activations on 64K CP=8 are ~46 GiB/rank; 76 GiB keeps slabs cached with zero churn.
NOVASWAP_PINNED_CACHE_GB="${NOVASWAP_PINNED_CACHE_GB:-76}"
MUON_SWAP_RESIDENT_GROUPS="${MUON_SWAP_RESIDENT_GROUPS:-6}"

# Debug
DEBUG_ARGS="
    --debug.print-config
    --debug.moe-force-load-balance
"

# HF assets
HF_ASSETS_ARGS="
    --hf-assets-path ${HF_ASSETS_PATH}
"

# Dataloader
DATALOADER_ARGS="
    --dataloader.dataset ${DATASET}
    --dataloader.per_doc_alignment ${PER_DOC_ALIGNMENT}
    --dataloader.num-workers 1
    --dataloader.prefetch-factor 8
    --dataloader.pin-memory
"
if [[ -n "${DATASET_PATH}" ]]; then
    DATALOADER_ARGS+="
    --dataloader.dataset-path ${DATASET_PATH}
"
fi

# Parallelism
PARALLELISM_ARGS="
    --parallelism.spmd-backend ${SPMD_BACKEND}
    --parallelism.data-parallel-shard-degree ${DP_SHARD}
    --parallelism.data-parallel-replicate-degree ${DP_REPLICATE}
    --parallelism.expert-parallel-degree ${EP}
    --parallelism.tensor-parallel-degree ${TP}
    --parallelism.context-parallel-degree ${CP}
    --parallelism.pipeline-parallel-degree ${PP}
    --parallelism.fsdp-reshard-after-forward default
    --parallelism.context-parallel-load-balancer doc_chunk
    --parallelism.enable-sequence-parallel
"

# Compile
COMPILE_ARGS="
    --compile.enable
    --compile.components model
    --compile.backend inductor
"

# Training
TRAINING_ARGS="
    --training.local-batch-size ${MBS}
    --training.global-batch-size ${GBS}
    --training.seq-len ${SEQ_LEN}
    --training.steps ${STEPS}
    --training.disable-cuda-graphs
    --training.enable-activation-offload
    --training.activation-offload-min-bytes ${ACT_OFFLOAD_MIN_BYTES}
    --training.activation-offload-prefetch-depth ${ACT_OFFLOAD_PREFETCH_DEPTH}
    --training.activation-offload-skip-last-layers ${ACT_OFFLOAD_SKIP_LAST_LAYERS}
    --training.novaswap-pinned-cache-gb ${NOVASWAP_PINNED_CACHE_GB}
    --metrics.log-freq 1
"

# LR scheduler
LR_SCHEDULER_ARGS="
    --lr-scheduler.warmup-steps 2
    --lr-scheduler.total-steps ${STEPS}
    --lr-scheduler.decay-ratio 1.0
    --lr-scheduler.decay-type cosine
    --lr-scheduler.min-lr-factor 0.01
"

# Checkpoint
CHECKPOINT_ARGS="
    --checkpoint.no-enable
    --checkpoint.load-only
    --checkpoint.folder ${CKPT_SAVE_LOAD_PATH}
    --checkpoint.initial-load-path ${CKPT_INIT_LOAD_PATH}
    --checkpoint.initial-load-in-hf
"

# Profiler
PROFILER_ARGS="
    --profiler.no-enable-profiling
    --profiler.save-traces-folder profiling_path_perf
    --profiler.extension.enable-online-parse
    --profiler.extension.profiler-start 6
    --profiler.extension.profiler-end 7
    --profiler.extension.profile-ranks 0
"

# Communication
COMM_ARGS="
    --comm.init-timeout-seconds 7200
    --comm.train-timeout-seconds 600
"

# Optimizer
OPTIMIZER_ARGS="
    --optimizer.name Muon
    --optimizer.lr 1.0e-5
    --optimizer.beta1 0.9
    --optimizer.beta2 0.95
    --optimizer.eps 1.0e-8
    --optimizer.weight-decay 1.0e-1
    --optimizer.muon_momentum 0.95
    --optimizer.muon_enable_nesterov
    --optimizer.muon_ns_steps 10
    --optimizer.muon_adjust_lr_fn match_rms_adamw
"
OPTIMIZER_OVERRIDES="${OPTIMIZER_OVERRIDES-torchtitan_npu.override.common.optimizer.swap_optimizer={\"muon_swap_resident_groups\":${MUON_SWAP_RESIDENT_GROUPS}}}"

# Engram CANN ElasticBuffer lookup capacity: MBS * (SEQ_LEN / CP) * 3 orders * 8 heads.
ENGRAM_MAX_TOKENS_PER_RANK="${ENGRAM_MAX_TOKENS_PER_RANK:-$((MBS * (SEQ_LEN / CP) * 24))}"

SAC_SAVE_OP_EDITS=(
    -torch.ops.aten.mm.default
    -torch.ops.aten.linear.default
    -torch.ops.aten.addmm.default
    -torch.ops.aten._scaled_mm.default
    -torch.ops.deepep.dispatch.default
    +torch.ops.aten.bmm.default
    +torch.ops._c10d_functional.all_gather_into_tensor.default
    +torch.ops.torchtitan_npu.ascendc_engram_lookup.default
    +torch.ops.cann_ops_transformer.lightning_indexer.default
)
SAC_SAVE_MM_FQNS=(
    attention.wo_b
    moe.shared_experts.w1
    moe.shared_experts.w2
    moe.shared_experts.w3
    attention.wq_a
    attention.wkv
    attention.indexer.wq_b
    engram.gate.wkv
)
SAC_EDITS_JOINED="$(IFS=,; printf '%s' "${SAC_SAVE_OP_EDITS[*]}")"
SAC_MM_FQNS_JOINED="$(IFS=,; printf '%s' "${SAC_SAVE_MM_FQNS[*]}")"
SAC_DEFAULT_OVERRIDE="torchtitan_npu.override.common.activation_checkpoint.update_save_ops={\"edits\":\"${SAC_EDITS_JOINED}\",\"save_mm_shapes_by_fqns\":\"${SAC_MM_FQNS_JOINED}\",\"save_moe_gmm_w1_w3\":true}"

# Activation Checkpoint strategy (allowed: selective | full | memory-budget | none).
AC_MODE="${AC_MODE:-selective}"

NPU_OPS_OVERRIDES=(
    torchtitan_npu.override.common.rms_norm.asc
    torchtitan_npu.override.common.rope.asc_partial
    torchtitan_npu.override.common.token_dispatcher.asc_deepep
    torchtitan_npu.override.common.swiglu_group.asc
    torchtitan_npu.override.common.swiglu_group.asc_shared_experts
    torchtitan_npu.override.deepseek_v4_1.mhc.asc_hc_premix
    torchtitan_npu.override.deepseek_v4_1.mhc.asc_hc_post
    torchtitan_npu.override.deepseek_v4_1.lightning_indexer.asc
    torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc
    "torchtitan_npu.override.deepseek_v4_1.engram.host_offload={\"num_max_tokens_per_rank\":${ENGRAM_MAX_TOKENS_PER_RANK}}"
)
if [[ "${AC_MODE}" == "selective" ]]; then
    NPU_OPS_OVERRIDES+=("${SAC_OVERRIDE:-${SAC_DEFAULT_OVERRIDE}}")
fi

# Wrapper defaults extend override.imports after the base targets.
CLI_OVERRIDES="${CLI_OVERRIDES:-}"

# To run with natural MoE routing, append --debug.no-moe-force-load-balance.
MODULE="${MODULE}" \
CONFIG="${CONFIG}" \
NGPU="${NGPU}" \
LOG_PREFIX="${LOG_PREFIX:-${CONFIG}_cp${CP}_s${SEQ_LEN}_perf}" \
bash scripts/run_train.sh \
    $COMPILE_ARGS \
    $HF_ASSETS_ARGS \
    $DATALOADER_ARGS \
    $PARALLELISM_ARGS \
    $TRAINING_ARGS \
    $DEBUG_ARGS \
    $OPTIMIZER_ARGS \
    $LR_SCHEDULER_ARGS \
    $PROFILER_ARGS \
    $COMM_ARGS \
    $CHECKPOINT_ARGS \
    "${QUANTIZATION_ARGS[@]}" \
    --override.imports "${NPU_OPS_OVERRIDES[@]}" $OPTIMIZER_OVERRIDES \
    $CLI_OVERRIDES \
    "$@" \
    activation-checkpoint:"${AC_MODE}"
