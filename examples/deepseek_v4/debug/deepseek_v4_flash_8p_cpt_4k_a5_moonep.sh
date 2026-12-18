#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# A5 wrapper around the common DeepSeek-V4 Flash CPT launcher. Keep the shared
# model and parallelism defaults in the A3 script; this entrypoint supplies
# A5-specific runtime, batch, and recompute settings.
# Append CLI arguments to override the defaults below:
#   ./examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a5_moonep.sh --training.steps 5

set -euo pipefail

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
                                           torchtitan_npu.override.common.token_dispatcher.asc_moonep}"
fi

# Disable swap optimizer for better performance
export OPTIMIZER_OVERRIDES=""

# Activation Checkpoint strategy
# Allowed values: selective | full | memory-budget | none (memory-budget requires compile).
AC_MODE="${AC_MODE:-selective}"


# Cache the MoonEP plan and its MoonEP-owned dispatch/combine; let selective AC
# recompute prefetched expert weights. Dispatch/combine must be saved so
# activation recompute never re-runs token communication.
# # Drop mm and bmm from the saved op list using update_save_ops override to avoid OOM
SELECTIVE_AC_SAVE_OP_EDITS=(
    +torch.ops.torchtitan_npu.moonep_plan.default
    +torch.ops.torchtitan_npu.moonep_dispatch.default
    +torch.ops.torchtitan_npu.moonep_combine.default
    +torch.ops.torchtitan_npu.moonep_dispatch_quantized.default
    # -torch.ops.aten.bmm.default
    # -torch.ops.aten.mm.default
)
if [[ "${AC_MODE}" == "selective" && "${CLI_OVERRIDES:-}" == *"torchtitan_npu.override.common.token_dispatcher.asc_moonep"* ]]; then
    SELECTIVE_AC_OVERRIDE="torchtitan_npu.override.common.activation_checkpoint.update_save_ops"
    SELECTIVE_AC_SAVE_OP_EDITS_JOINED="$(IFS=,; printf '%s' "${SELECTIVE_AC_SAVE_OP_EDITS[*]}")"
    SELECTIVE_AC_OVERRIDE+="={\"edits\":\"${SELECTIVE_AC_SAVE_OP_EDITS_JOINED}\"}"
    CLI_OVERRIDES="${CLI_OVERRIDES:-} ${SELECTIVE_AC_OVERRIDE}"
    export CLI_OVERRIDES
fi

# export CLI_OVERRIDES="${CLI_OVERRIDES:-} --training.local-batch-size 2"


# Tyro treats activation-checkpoint:<mode> (AC_MODE) as a subcommand: it must
# follow all regular options and override targets.
exec bash "${SCRIPT_DIR}/deepseek_v4_flash_8p_cpt_4k_a3.sh" \
    "$@" \
    activation-checkpoint:"${AC_MODE}"
