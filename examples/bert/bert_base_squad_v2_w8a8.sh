#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

# Google BERT official SQuAD v2 fine-tuning settings.
# The first two arguments are train.json and dev.json. DATASET_PATH and
# BERT_VALIDATION_PATH can be used instead.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
HF_ASSETS_PATH="${HF_ASSETS_PATH:-${REPO_ROOT}/assets/hf/bert-base-uncased}"
DATASET_PATH="${1:-${DATASET_PATH:-${REPO_ROOT}/tests/assets/squad_v2/train.json}}"
BERT_VALIDATION_PATH="${2:-${BERT_VALIDATION_PATH:-${REPO_ROOT}/tests/assets/squad_v2/dev.json}}"
NGPU="${NGPU:-4}"

if (( $# > 2 )); then
    echo "This fixed-parameter entry accepts only train.json and dev.json paths" >&2
    exit 2
fi
steps="${BERT_STEPS:-21719}"
checkpoint_interval="${BERT_CHECKPOINT_INTERVAL:-1000}"
BERT_OUTPUT_DIR="${BERT_OUTPUT_DIR:-./outputs/bert_base_squad_v2_w8a8}" \
HF_ASSETS_PATH="${HF_ASSETS_PATH}" \
DATASET_PATH="${DATASET_PATH}" \
BERT_VALIDATION_PATH="${BERT_VALIDATION_PATH}" \
CONFIG="bert_base_squad_v2" \
SQUAD_VERSION="v2" \
NGPU="${NGPU}" \
BERT_EAGER="${BERT_EAGER:-1}" \
BERT_GLOBAL_BATCH_SIZE="${BERT_GLOBAL_BATCH_SIZE:-12}" \
BERT_LR="${BERT_LR:-3e-5}" \
BERT_STEPS="${steps}" \
BERT_CHECKPOINT_INTERVAL="${checkpoint_interval}" \
BERT_QUANTIZED_TRAINING=1 \
BERT_QUANTIZATION_RECIPE=W8A8_INT \
exec bash "${SCRIPT_DIR}/bert_1p_squad.sh" "${DATASET_PATH}" "${BERT_VALIDATION_PATH}"
