#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Single-node 8-card A5 perf wrapper around deepseek_v4_flash_8p_cpt_4k_a5.sh
# (load-balanced MoE, MBS=2, SelectiveAC skip-last + NovaSwap offload, FSDP
# keep-unsharded-across-GA, and DistMuon swap). Use 4k_a5.sh for default training.
#
# Override defaults via appended CLI args, e.g.:
#   ./examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a5_perf.sh --training.steps 12 --lr-scheduler.total-steps 12
#
# Dirty host page cache fallback: run `sync && sysctl vm.drop_caches=3`

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Multi-stream memory reuse and FSDP compute-stream allocation
export TORCHTITAN_NPU_FSDP_AG_ALLOC_ON_COMPUTE_STREAM="${TORCHTITAN_NPU_FSDP_AG_ALLOC_ON_COMPUTE_STREAM:-1}"
export TORCHTITAN_NPU_FSDP_RS_ALLOC_ON_COMPUTE_STREAM="${TORCHTITAN_NPU_FSDP_RS_ALLOC_ON_COMPUTE_STREAM:-1}"
export MULTI_STREAM_MEMORY_REUSE="${MULTI_STREAM_MEMORY_REUSE:-2}"

export MBS="${MBS:-2}"

# Offload DistMuon states with 2 resident groups (512 MiB group cap)
MUON_SWAP_RESIDENT_GROUPS="${MUON_SWAP_RESIDENT_GROUPS:-2}"
MUON_SWAP_GROUP_MAX_MB="${MUON_SWAP_GROUP_MAX_MB:-512}"
DEFAULT_OPTIMIZER_OVERRIDES="torchtitan_npu.override.common.optimizer.swap_optimizer={\"muon_swap_resident_groups\":${MUON_SWAP_RESIDENT_GROUPS},\"muon_swap_group_max_mb\":${MUON_SWAP_GROUP_MAX_MB}}"
export OPTIMIZER_OVERRIDES="${OPTIMIZER_OVERRIDES-${DEFAULT_OPTIMIZER_OVERRIDES}}"

# Selective AC (skip recompute on last N layers) + compiled NovaSwap offload knobs
export AC_MODE="${AC_MODE:-selective}"
AC_SKIP_LAST_LAYERS="${AC_SKIP_LAST_LAYERS:-6}"
OFFLOAD_SKIP_LAST_LAYERS="${OFFLOAD_SKIP_LAST_LAYERS:-6}"
OFFLOAD_MIN_BYTES="${OFFLOAD_MIN_BYTES:-134217728}"
OFFLOAD_PREFETCH_DEPTH="${OFFLOAD_PREFETCH_DEPTH:-2}"
NOVASWAP_PINNED_CACHE_GB="${NOVASWAP_PINNED_CACHE_GB:-80}"

# Runtime optimization knobs (skip_guard_eval_after_step=2 is safe for this
# fixed-shape load-balanced static graph; set 0 for dynamic/heterogeneous graphs)
SKIP_GUARD_EVAL_AFTER_STEP="${SKIP_GUARD_EVAL_AFTER_STEP:-2}"

SAC_SAVE_OP_EDITS=(
    -torch.ops.aten.mm.default
    -torch.ops.aten.linear.default
    -torch.ops.aten.addmm.default
    -torch.ops.aten._scaled_mm.default
    -torch.ops.aten.bmm.default
    -torch.ops.deepep.dispatch.default
    +torch.ops.cann_ops_transformer.quant_lightning_indexer.default
    +torch.ops.cann_ops_transformer.mhc_pre_sinkhorn.default
    +torch.ops.cann_ops_transformer._compressor_forward_graph.default
    +torch.ops.cann_ops_transformer._compressor_forward.default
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

SAC_DEFAULT_OVERRIDE="torchtitan_npu.override.common.activation_checkpoint.update_save_ops={\"edits\":\"${SAC_EDITS_JOINED}\",\"save_mm_shapes_by_fqns\":\"${SAC_MM_FQNS_JOINED}\",\"save_moe_gmm_w1_w3\":true,\"skip_last_layers\":${AC_SKIP_LAST_LAYERS}}"

if [[ "${USE_GOLDEN:-0}" != "1" && -z "${CLI_OVERRIDES:-}" ]]; then
    CLI_OVERRIDES="torchtitan_npu.override.common.rope.asc_partial \
                   torchtitan_npu.override.deepseek_v4.compressor.asc \
                   torchtitan_npu.override.common.swiglu_group.asc \
                   torchtitan_npu.override.common.swiglu_group.asc_shared_experts \
                   torchtitan_npu.override.common.token_dispatcher.asc_deepep"
    if [[ "${AC_MODE}" == "selective" ]]; then
        CLI_OVERRIDES+=" ${SAC_OVERRIDE:-${SAC_DEFAULT_OVERRIDE}}"
    fi
    export CLI_OVERRIDES
fi

PERF_ARGS=(
    --debug.moe-force-load-balance
    --parallelism.fsdp-reshard-after-forward never
    --training.fsdp-keep-unsharded-across-ga
    --training.skip-guard-eval-after-step "${SKIP_GUARD_EVAL_AFTER_STEP}"
    --training.enable-activation-offload
    --training.activation-offload-skip-last-layers "${OFFLOAD_SKIP_LAST_LAYERS}"
    --training.activation-offload-min-bytes "${OFFLOAD_MIN_BYTES}"
    --training.activation-offload-prefetch-depth "${OFFLOAD_PREFETCH_DEPTH}"
    --training.novaswap-pinned-cache-gb "${NOVASWAP_PINNED_CACHE_GB}"
    --dataloader.num-workers 1
    --dataloader.prefetch-factor 8
    --dataloader.pin-memory
)

export LOG_PREFIX="${LOG_PREFIX:-deepseek_v4_flash_8p_cpt_4k_a5_perf}"

# deepseek_v4_flash_8p_cpt_4k_a5.sh appends activation-checkpoint:${AC_MODE}
# as the final Tyro subcommand automatically.
exec bash "${SCRIPT_DIR}/deepseek_v4_flash_8p_cpt_4k_a5.sh" \
    "${PERF_ARGS[@]}" \
    "$@"
