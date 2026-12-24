#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Single-node 8-card A5 performance-tuned wrapper around
# deepseek_v4_1_flash_8p_cpt_4k_a5.sh. Enables load-balanced MoE routing
# (fullgraph Inductor), MBS=2 (GA=4), MXFP8 DeepEP communication, fused
# mhc.asc_hc_premix, CANN Host Engram offload, pure-HBM high-ROI SelectiveAC,
# and DistMuon swap_optimizer. Use deepseek_v4_1_flash_8p_cpt_4k_a5.sh for
# normal natural-routing training and accuracy alignment.
# Append CLI arguments to override the defaults below:
#   ./examples/deepseek_v4_1/debug/deepseek_v4_1_flash_8p_cpt_4k_a5_perf.sh --training.steps 20 --lr-scheduler.total-steps 20

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export MBS="${MBS:-2}"
ENGRAM_MAX_TOKENS_PER_RANK="${ENGRAM_MAX_TOKENS_PER_RANK:-$((MBS * 4096 * 24))}"

# Offload DistMuon states with 4 resident groups
MUON_SWAP_RESIDENT_GROUPS="${MUON_SWAP_RESIDENT_GROUPS:-4}"
export OPTIMIZER_OVERRIDES="${OPTIMIZER_OVERRIDES-torchtitan_npu.override.common.optimizer.swap_optimizer={\"muon_swap_resident_groups\":${MUON_SWAP_RESIDENT_GROUPS}}}"

# Activation Checkpoint strategy (allowed: selective | full | memory-budget | none).
AC_MODE="${AC_MODE:-selective}"

SAC_SAVE_OP_EDITS=(
    -torch.ops.aten.mm.default
    -torch.ops.aten.linear.default
    -torch.ops.aten.addmm.default
    -torch.ops.aten._scaled_mm.default
    -torch.ops.aten.bmm.default
    -torch.ops.deepep.dispatch.default
    +torch.ops.torchtitan_npu.ascendc_engram_lookup.default
    +torch.ops.cann_ops_transformer.lightning_indexer.default
)
SAC_SAVE_MM_FQNS=(
    attention.wo_b
    attention.wq_a
    attention.wkv
)
SAC_EDITS_JOINED="$(IFS=,; printf '%s' "${SAC_SAVE_OP_EDITS[*]}")"
SAC_MM_FQNS_JOINED="$(IFS=,; printf '%s' "${SAC_SAVE_MM_FQNS[*]}")"
SAC_DEFAULT_OVERRIDE="torchtitan_npu.override.common.activation_checkpoint.update_save_ops={\"edits\":\"${SAC_EDITS_JOINED}\",\"save_mm_shapes_by_fqns\":\"${SAC_MM_FQNS_JOINED}\"}"

if [[ "${USE_GOLDEN:-0}" != "1" && -z "${CLI_OVERRIDES:-}" ]]; then
    if [[ "${USE_TILELANG:-0}" == "1" ]]; then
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
                   torchtitan_npu.override.common.token_dispatcher.asc_deepep \
                   torchtitan_npu.override.deepseek_v4_1.engram.host_offload={\"num_max_tokens_per_rank\":${ENGRAM_MAX_TOKENS_PER_RANK}}"
    if [[ "${AC_MODE}" == "selective" ]]; then
        CLI_OVERRIDES+=" ${SAC_OVERRIDE:-${SAC_DEFAULT_OVERRIDE}}"
    fi
    export CLI_OVERRIDES
fi

PERF_ARGS=(
    --debug.moe-force-load-balance
    --parallelism.fsdp-reshard-after-forward default
    --extension.quantization.all-to-all-quant-format mxfp8
)

export LOG_PREFIX="${LOG_PREFIX:-deepseek_v4_1_flash_8p_cpt_4k_a5_perf}"

# Tyro treats activation-checkpoint:<mode> (AC_MODE) as a subcommand: it must
# follow all regular options and override targets.
exec bash "${SCRIPT_DIR}/deepseek_v4_1_flash_8p_cpt_4k_a5.sh" \
    "${PERF_ARGS[@]}" \
    "$@" \
    activation-checkpoint:"${AC_MODE}"
