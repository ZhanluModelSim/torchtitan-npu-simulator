#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# A5 wrapper around the common DeepSeek-V4 Flash CPT launcher. Keep the shared
# model and parallelism defaults in the A3 script; this entrypoint supplies
# A5-specific runtime, quantization, batch, and recompute settings.
# Append CLI arguments to override the defaults below:
#   ./examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a5.sh --training.steps 5

set -euo pipefail

# Prefer the meshconcur algorithm for allgather.
export HCCL_ALGO="${HCCL_ALGO:-"allgather:sole{level0=meshconcur}"}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# A5 dispatches MoE through DeepEP by default; USE_GOLDEN=1 keeps the reference
# recipe (the standard dispatcher), matching the A3 script's own default config.
if [[ "${USE_GOLDEN:-0}" == "1" ]]; then
    export CONFIG="${CONFIG:-deepseek_v4_flash_43layers_16experts}"
else
    export CONFIG="${CONFIG:-deepseek_v4_flash_43layers_16experts_deepep}"
fi

# A5-only fused ops; USE_GOLDEN=1 keeps the pure reference list.
if [[ "${USE_GOLDEN:-0}" != "1" ]]; then
    export CLI_OVERRIDES="${CLI_OVERRIDES:-torchtitan_npu.override.common.rope.asc_partial \
                                           torchtitan_npu.override.deepseek_v4.compressor.asc \
                                           torchtitan_npu.override.common.swiglu_group.asc \
                                           torchtitan_npu.override.common.swiglu_group.asc_shared_experts \
                                           torchtitan_npu.override.common.token_dispatcher.asc_deepep}"
fi

# Disable swap optimizer by default
export OPTIMIZER_OVERRIDES="${OPTIMIZER_OVERRIDES-}"

# Activation Checkpoint strategy
# Allowed values: selective | full | memory-budget | none (memory-budget requires compile).
AC_MODE="${AC_MODE:-selective}"

# Default to block-FP8 quantized training (append
# --extension.quantization.no-enable-quantized-training for BF16).
# Exclude routed experts: DP_SHARD=EP=8 leaves no expert all-gather to reduce.
# At DP_SHARD=16, wkv falls back to high-precision communication (32 rows per shard).
PREQUANTIZE_FQNS=(
    .attention.wq_a
    .attention.wq_b
    .attention.wkv
    .attention.wo_a
    .attention.wo_b
    .attention.indexer.wq_b
    .moe.shared_experts.w1
    .moe.shared_experts.w2
    .moe.shared_experts.w3
)
# The CLI takes the whitelist as one comma-joined argument.
PREQUANTIZE_FQNS_JOINED="$(IFS=,; printf '%s' "${PREQUANTIZE_FQNS[*]}")"

QUANTIZATION_ARGS=(
    --extension.quantization.enable-quantized-training
    --extension.quantization.recipe all_block_fp8
    --extension.quantization.enable-fsdp-prequantize
    --extension.quantization.fsdp-prequantize-fqns "${PREQUANTIZE_FQNS_JOINED}"
    --extension.quantization.li-quantization fp8
    --extension.quantization.kv-norm-quantization.format mxfp8
    --extension.quantization.kv-norm-quantization.fqns .attention.kv_norm,.attention.compressor.norm
    --extension.quantization.kv-norm-quantization.block-size 64
)

# For load-balanced MBS=2 performance benchmarking, use deepseek_v4_flash_8p_cpt_4k_a5_perf.sh.
# Tyro treats activation-checkpoint:<mode> (AC_MODE) as a subcommand: it must
# follow all regular options and override targets.
exec bash "${SCRIPT_DIR}/deepseek_v4_flash_8p_cpt_4k_a3.sh" \
    "${QUANTIZATION_ARGS[@]}" \
    "$@" \
    activation-checkpoint:"${AC_MODE}"
