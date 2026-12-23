#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Run this script on each participating node; NODE_IPS lists all 16 node addresses
# (128 cards, CP=EP=128, 384 experts -> 8192 tokens/card and 3 experts/card).
# Defaults enable the tuned A5 1M stack: GBS=8 (GA=8), Engram enabled with
# engram.host_offload, torch.compile(inductor), fsdp-reshard-after-forward=default,
# SelectiveAC + compiled NovaSwap activation offload (pass GBS=1, --no-engram-enabled,
# --compile.no-enable, or --parallelism.fsdp-reshard-after-forward always to revert).
# Append CLI arguments to override the defaults below:
#   NODE_IPS=192.168.1.10,...,192.168.1.25 \
#     ./examples/deepseek_v4_1/deepseek_v4_1_flash_cpt_1m_a5.sh \
#     --checkpoint.initial-load-path /path/to/model_ckpt --training.steps 5
# For deterministic execution, append --debug.seed 42 --debug.deterministic to the command line.

set -euo pipefail

# Runtime defaults
export HCCL_EVENT_TIMEOUT="${HCCL_EVENT_TIMEOUT:-2147480}"
export HCCL_ASYNC_ERROR_HANDLING="${HCCL_ASYNC_ERROR_HANDLING:-0}"

NODE_IPS="${NODE_IPS:-xx.xx.xx.xx, xx.xx.xx.xx, xx.xx.xx.xx, xx.xx.xx.xx, \
                      xx.xx.xx.xx, xx.xx.xx.xx, xx.xx.xx.xx, xx.xx.xx.xx, \
                      xx.xx.xx.xx, xx.xx.xx.xx, xx.xx.xx.xx, xx.xx.xx.xx, \
                      xx.xx.xx.xx, xx.xx.xx.xx, xx.xx.xx.xx, xx.xx.xx.xx}"
NGPU="${NGPU:-8}"
NNODES=$(awk -F, '{print NF}' <<< "${NODE_IPS}")
WORLD_SIZE=$((NGPU * NNODES))

# Model
MODULE="${MODULE:-torchtitan_npu.models.deepseek_v4_1}"
CONFIG="${CONFIG:-deepseek_v4_1_flash_text_deepep}"

# Dataloader & Checkpoint
DATASET="${DATASET:-c4_test}"
DATASET_PATH="${DATASET_PATH:-}" # optional; unset keeps the upstream dataset source
HF_ASSETS_PATH="${HF_ASSETS_PATH:-/path/to/DeepSeekV41_tokenizer}" # your tokenizer path
CKPT_SAVE_LOAD_PATH="${CKPT_SAVE_LOAD_PATH:-/path/to/save_ckpt}" # your model save/load ckpt path
CKPT_INIT_LOAD_PATH="${CKPT_INIT_LOAD_PATH:-/path/to/init_load_ckpt}" # your model initial load ckpt path

# Parallelism
TP=1
PP=1
EP="${EP:-128}"
CP="${CP:-128}"
DP_SHARD="${DP_SHARD:-1}"
if (( WORLD_SIZE <= 0 || DP_SHARD <= 0 || EP <= 0 || CP <= 0 || WORLD_SIZE % DP_SHARD != 0 || WORLD_SIZE % EP != 0 || WORLD_SIZE % (DP_SHARD * CP * TP * PP) != 0 || 384 % EP != 0 )); then
    echo "Invalid topology: WORLD_SIZE must divide into DP_SHARD/CP/EP groups; EP must divide 384 experts." >&2
    exit 1
fi
DP_REPLICATE=$((WORLD_SIZE / (DP_SHARD * CP * TP * PP)))
SPMD_BACKEND="spmd_types"

# Training
SEQ_LEN="${SEQ_LEN:-1048576}"
PER_DOC_ALIGNMENT="${PER_DOC_ALIGNMENT:-$((CP * 2))}"
MBS="${MBS:-1}"
GBS="${GBS:-8}"
STEPS="${STEPS:-10}"
ACT_OFFLOAD_MIN_BYTES="${ACT_OFFLOAD_MIN_BYTES:-33554432}"
ACT_OFFLOAD_PREFETCH_DEPTH="${ACT_OFFLOAD_PREFETCH_DEPTH:-2}"
ACT_OFFLOAD_SKIP_LAST_LAYERS="${ACT_OFFLOAD_SKIP_LAST_LAYERS:-2}"
NOVASWAP_PINNED_CACHE_GB="${NOVASWAP_PINNED_CACHE_GB:-76}"
MUON_SWAP_RESIDENT_GROUPS="${MUON_SWAP_RESIDENT_GROUPS:-6}"

# Debug
DEBUG_ARGS="
    --debug.print-config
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
# `checkpoint.folder` is the output/resume root (`CKPT_SAVE_LOAD_PATH`). If it
# already contains a valid step-* checkpoint, upstream TorchTitan resumes from
# it and ignores `initial-load-path`; use a new/empty folder when cold-starting
# from `CKPT_INIT_LOAD_PATH`.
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
    --profiler.save-traces-folder profiling_path
    --profiler.extension.no-enable-online-parse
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

ENGRAM_MAX_TOKENS_PER_RANK="${ENGRAM_MAX_TOKENS_PER_RANK:-$((MBS * (SEQ_LEN / CP) * 24))}"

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

# Quantization
QUANTIZATION_ARGS=(
    --extension.quantization.no-enable-quantized-training
    --extension.quantization.recipe all_block_fp8
    --extension.quantization.enable-fsdp-prequantize
    --extension.quantization.fsdp-prequantize-fqns .attention.wq_b,.attention.wo_a
)

# Wrapper defaults extend override.imports after the base targets.
CLI_OVERRIDES="${CLI_OVERRIDES:-}"

# To check performance under load-balanced MoE routing, append --debug.moe-force-load-balance.
MODULE="${MODULE}" \
CONFIG="${CONFIG}" \
NODE_IPS="${NODE_IPS}" \
NGPU="${NGPU}" \
LOG_PREFIX="${LOG_PREFIX:-${CONFIG}}" \
bash scripts/run_train_multinodes.sh \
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
