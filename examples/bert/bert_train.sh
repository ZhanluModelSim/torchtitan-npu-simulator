#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

# Usage: NGPU=8 bash examples/bert/bert_train.sh \
#   /path/to/hf /path/to/dataset [extra Trainer arguments]
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 HF_ASSETS DATASET_PATH [extra Trainer arguments]" >&2
    exit 2
fi
bert_assets="$1"
bert_data="$2"
shift 2

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
export PYTHONPATH="$repo_root/experiments/torchao-npu${PYTHONPATH:+:$PYTHONPATH}"
export MODULE=torchtitan_npu_recipes.models.bert
export CONFIG="${CONFIG:-bert_base_squad_v1}"
export NGPU="${NGPU:-1}"
export HF_ASSETS_PATH="$bert_assets" DATASET_PATH="$bert_data"

launch_args=()
while (( $# )); do
    case "$1" in
        --dump-folder) launch_args+=(--output-dir "$2"); shift 2 ;;
        --training.steps) export BERT_STEPS="$2"; shift 2 ;;
        --lr-scheduler.warmup-steps) export BERT_WARMUP_STEPS="$2"; shift 2 ;;
        --validator.enable) export BERT_VALIDATION_ENABLED=1; shift ;;
        --validator.freq) export BERT_VALIDATION_FREQ="$2"; shift 2 ;;
        --validator.steps) export BERT_VALIDATION_STEPS="$2"; shift 2 ;;
        --validator.dataloader.dataset-path) export BERT_VALIDATION_PATH="$2"; shift 2 ;;
        --checkpoint.load-only) export BERT_LOAD_ONLY=1; shift ;;
        --checkpoint.resume-path)
            if [[ -n "${BERT_LOAD_MODE:-}" && "$BERT_LOAD_MODE" != resume ]]; then
                echo "--checkpoint.resume-path conflicts with BERT_LOAD_MODE=$BERT_LOAD_MODE" >&2
                exit 2
            fi
            export BERT_LOAD_MODE=resume BERT_RESUME_PATH="$2"
            shift 2 ;;
        --checkpoint.initial-load-path) export BERT_INITIAL_LOAD_PATH="$2"; shift 2 ;;
        --compile.no-enable) export BERT_EAGER=1; shift ;;
        --extension.quantization.enable-quantized-training) export BERT_QUANTIZED_TRAINING=1; shift ;;
        --extension.quantization.recipe) export BERT_QUANTIZATION_RECIPE="$2"; shift 2 ;;
        *) launch_args+=("$1"); shift ;;
    esac
done
exec bash scripts/run_train.sh "${launch_args[@]}"
