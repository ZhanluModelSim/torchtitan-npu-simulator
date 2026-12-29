#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HF_ASSETS_PATH="${HF_ASSETS_PATH:-./assets/hf/bert-base-uncased}"
DATASET_PATH="${1:-${DATASET_PATH:?Set DATASET_PATH or pass the training JSON as the first argument}}"
export BERT_VALIDATION_PATH="${2:-${BERT_VALIDATION_PATH:-}}"
SQUAD_VERSION="${SQUAD_VERSION:-v1}"
export NGPU="${NGPU:-1}"
if ! [[ "$NGPU" =~ ^[1-9][0-9]*$ ]]; then
    echo "NGPU must be a positive integer, got $NGPU" >&2
    exit 2
fi
if [[ -n "${BERT_GLOBAL_BATCH_SIZE:-}" ]]; then
    if ! [[ "$BERT_GLOBAL_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || (( BERT_GLOBAL_BATCH_SIZE % NGPU )); then
        echo "BERT_GLOBAL_BATCH_SIZE must be a positive multiple of NGPU ($NGPU)" >&2
        exit 2
    fi
    export BERT_LOCAL_BATCH_SIZE="${BERT_LOCAL_BATCH_SIZE:-$(( BERT_GLOBAL_BATCH_SIZE / NGPU ))}"
    if ! [[ "$BERT_LOCAL_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || (( BERT_GLOBAL_BATCH_SIZE / NGPU % BERT_LOCAL_BATCH_SIZE )); then
        echo "BERT_LOCAL_BATCH_SIZE must be positive and divide BERT_GLOBAL_BATCH_SIZE / NGPU" >&2
        exit 2
    fi
fi
CONFIG="${CONFIG:-bert_base_squad_${SQUAD_VERSION}}" \
exec bash "${SCRIPT_DIR}/bert_train.sh" "${HF_ASSETS_PATH}" "${DATASET_PATH}" "${@:3}"
