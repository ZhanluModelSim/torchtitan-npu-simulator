#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# A5 wrapper around the common DeepSeek-V4.1 Flash CPT launcher. Keep the shared
# training and parallelism defaults in the A3 script; this entrypoint selects
# 24 experts and supplies A5-specific runtime and fused-operator settings.
# Append CLI arguments to override the defaults below:
#   ./examples/deepseek_v4_1/debug/deepseek_v4_1_flash_8p_cpt_4k_a5.sh --training.steps 5

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# A5 dispatches MoE through DeepEP by default; USE_GOLDEN=1 keeps the reference
# recipe on the standard dispatcher (the A3 script's own default config).
if [[ "${USE_GOLDEN:-0}" == "1" ]]; then
    export CONFIG="${CONFIG:-deepseek_v4_1_flash_40layers_24experts_multimodal}"
else
    export CONFIG="${CONFIG:-deepseek_v4_1_flash_40layers_24experts_multimodal_deepep}"
fi

# A5-only fused ops; USE_GOLDEN=1 keeps the pure reference list.
# USE_TILELANG=1 swaps the mHC pre/post entries to the TileLang overrides
if [[ "${USE_GOLDEN:-0}" != "1" ]]; then
    if [[ "${USE_TILELANG:-0}" == "1" ]]; then
        export MHC_POST_OVERRIDE=torchtitan_npu.override.deepseek_v4_1.tilelang.tilelang_hc_post
        export CLI_OVERRIDES="${CLI_OVERRIDES:-torchtitan_npu.override.common.rope.asc_partial \
                              torchtitan_npu.override.deepseek_v4_1.tilelang.tilelang_hc_pre \
                              torchtitan_npu.override.common.swiglu_group.asc \
                              torchtitan_npu.override.common.swiglu_group.asc_shared_experts \
                              torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc \
                              torchtitan_npu.override.deepseek_v4_1.lightning_indexer.asc \
                              torchtitan_npu.override.common.token_dispatcher.asc_deepep}"
    else
        export CLI_OVERRIDES="${CLI_OVERRIDES:-torchtitan_npu.override.common.rope.asc_partial \
                                               torchtitan_npu.override.common.swiglu_group.asc \
                                               torchtitan_npu.override.common.swiglu_group.asc_shared_experts \
                                               torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc \
                                               torchtitan_npu.override.deepseek_v4_1.lightning_indexer.asc \
                                               torchtitan_npu.override.deepseek_v4_1.mhc.asc_hc_premix \
                                               torchtitan_npu.override.common.token_dispatcher.asc_deepep}"
    fi
fi

# Block-FP8 with FSDP weight pre-quantize for 64-aligned dense shards at DP_SHARD=8
# (routed experts excluded since efsdp=1). When switching CONFIG or DP_SHARD, update
# fsdp-prequantize-fqns or append --extension.quantization.no-enable-fsdp-prequantize.
QUANTIZATION_ARGS=(
    --extension.quantization.enable-quantized-training
    --extension.quantization.recipe all_block_fp8
    --extension.quantization.enable-fsdp-prequantize
    --extension.quantization.fsdp-prequantize-fqns .attention.wq_b,.attention.wo_a,.attention.wkv,.attention.wo_b,.attention.indexer.wq_b,.moe.shared_experts.w2,.engram.gate.wkv
)

# disable swap optimizer for better performance
export OPTIMIZER_OVERRIDES="${OPTIMIZER_OVERRIDES-}"

exec bash "${SCRIPT_DIR}/deepseek_v4_1_flash_8p_cpt_4k_a3.sh" \
    "${QUANTIZATION_ARGS[@]}" \
    "$@"
