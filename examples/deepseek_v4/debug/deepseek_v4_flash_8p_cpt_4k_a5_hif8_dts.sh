#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# A5 wrapper around the common DeepSeek-V4 Flash CPT launcher, running the
# all_hif8 recipe with HiF8 delayed tensor scaling (DTS).
#
# Append CLI arguments to override the defaults:
#   ./examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a5_hif8_dts.sh --training.steps 5
#
# What DTS changes: instead of recomputing every scale from the tensor at hand
# (npu_dynamic_quant, every call), each quantization point keeps a persistent
# per-tensor scale, refreshed once every HIF8_SCALE_INTERVAL optimizer steps
# from an amax observed on an auxiliary stream, and MAX-all-reduced across
# ranks. Set HIF8_SCALE_INTERVAL=1 to get the current-scaling run back.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# A5-only fused ops; USE_GOLDEN=1 keeps the pure reference list.
if [[ "${USE_GOLDEN:-0}" != "1" ]]; then
    # An exported CLI_OVERRIDES replaces the A3 default list entry by entry, so
    # the MoE token dispatcher has to be repeated here or the run falls back to
    # the upstream pure-PyTorch reorder. AllToAll (token_dispatcher.asc), not
    # DeepEP: the CONFIG stays the A3 default, and the fused permute / reroute /
    # unpermute ops are what save-block-ops-level 1 keeps across selective AC.
    export CLI_OVERRIDES="${CLI_OVERRIDES:-torchtitan_npu.override.common.rope.asc_partial \
                                           torchtitan_npu.override.deepseek_v4.compressor.asc \
                                           torchtitan_npu.override.common.swiglu_group.asc \
                                           torchtitan_npu.override.common.swiglu_group.asc_shared_experts \
                                           torchtitan_npu.override.common.token_dispatcher.asc}"
fi

# Disable swap optimizer for better performance
export OPTIMIZER_OVERRIDES=""

# ---- HiF8 delayed tensor scaling ----
HIF8_SCALE_INTERVAL="${HIF8_SCALE_INTERVAL:-20}"
HIF8_AMAX_HISTORY_LEN="${HIF8_AMAX_HISTORY_LEN:-16}"
ENABLE_SAVE_QUANT_CODES="${ENABLE_SAVE_QUANT_CODES:-1}"
SAVE_BLOCK_OPS_LEVEL="${SAVE_BLOCK_OPS_LEVEL:-1}"

# HiF8 quantized training. Append
# --extension.quantization.no-enable-quantized-training for BF16 training.
QUANTIZATION_ARGS=(
    --extension.quantization.enable-quantized-training
    --extension.quantization.recipe all_hif8
    --extension.quantization.li-quantization hif8
    --extension.quantization.hif8-scale-interval "${HIF8_SCALE_INTERVAL}"
    --extension.quantization.hif8-amax-history-len "${HIF8_AMAX_HISTORY_LEN}"
    --extension.quantization.save-block-ops-level "${SAVE_BLOCK_OPS_LEVEL}"
)

if [[ "${ENABLE_SAVE_QUANT_CODES}" != "0" ]]; then
    QUANTIZATION_ARGS+=(--extension.quantization.enable-save-quant-codes)
fi

# Tyro treats activation-checkpoint:selective as a subcommand, so it must be
# the final token after all regular options and override targets.
bash "${SCRIPT_DIR}/deepseek_v4_flash_8p_cpt_4k_a3.sh" \
    "${QUANTIZATION_ARGS[@]}" \
    --debug.moe-force-load-balance \
    "$@" \
    activation-checkpoint:selective
