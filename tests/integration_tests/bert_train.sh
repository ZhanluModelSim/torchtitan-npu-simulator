#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

[[ "$1" == --output-dir ]]
output_dir="$2"
shift 2
version="${CONFIG##*_}"
fixture="$(mktemp -d)"
trap 'rm -rf -- "$fixture"' EXIT

# Exercise both HF layouts. The QA model carries a trained-format head and no pooler.
kind=qa
[[ "$version" == v1 ]] && kind=encoder
python -m tests.integration_tests.bert prepare "$fixture" "$kind"
python -m tests.integration_tests.bert write-squad "$fixture/train.json" train "$version"
python -m tests.integration_tests.bert write-squad "$fixture/dev.json" dev "$version"

export HF_ASSETS_PATH="$fixture" BERT_VALIDATION_PATH="$fixture/dev.json"
export BERT_SEQ_LEN=32 BERT_GLOBAL_BATCH_SIZE=2 BERT_LOCAL_BATCH_SIZE=$((2 / NGPU))
export BERT_WARMUP_STEPS=0 BERT_VALIDATION_ENABLED=1 BERT_VALIDATION_FREQ=1
export BERT_NULL_SCORE_DIFF_THRESHOLD=-10000 BERT_CHECKPOINT_INTERVAL=1
launcher="examples/bert/${CONFIG}"
if [[ "$BERT_QUANTIZED_TRAINING" == 1 ]]; then
    launcher+="_w8a8"
fi
launcher+=".sh"
steps=1
expected=1
if [[ "$CONFIG" == bert_base_squad_v1 ]]; then
    # Compare the resumed step against continuous training bit for bit.
    export BERT_DETERMINISTIC=1
    steps=2
    expected=1,2
fi
BERT_LOAD_MODE=hf BERT_OUTPUT_DIR="$output_dir" BERT_STEPS="$steps" \
    bash "$launcher" "$fixture/train.json" "$fixture/dev.json" "$@" 2>&1 | tee "$fixture/train.log"

if [[ "$kind" == qa ]]; then
    grep -Fq 'question-answering head loaded' "$fixture/train.log"
else
    grep -Fq 'question-answering head random initialization' "$fixture/train.log"
fi
if [[ "$BERT_QUANTIZED_TRAINING" == 1 ]]; then
    grep -Fq 'Converted 24 config node(s) for torchao-npu' "$fixture/train.log"
    PYTHONPATH="$PWD/experiments/torchao-npu${PYTHONPATH:+:$PYTHONPATH}" \
        python -m tests.integration_tests.bert verify-ffn-update "$output_dir" "$fixture"
fi
python -m tests.integration_tests.bert verify "$output_dir" "$version" "$expected"

if [[ "$CONFIG" == bert_base_squad_v1 ]]; then
    mkdir -p "$fixture/interrupted/checkpoint"
    ln -s "$(realpath "$output_dir/checkpoint/step-1")" "$fixture/interrupted/checkpoint/step-1"
    BERT_OUTPUT_DIR="$output_dir-resumed" BERT_STEPS=2 \
        bash examples/bert/bert_train.sh "$fixture" "$fixture/train.json" --checkpoint.resume-path "$fixture/interrupted" "$@"
    python -m tests.integration_tests.bert verify "$output_dir-resumed" "$version" 2
    python -m tests.integration_tests.bert compare-resume "$output_dir" "$output_dir-resumed"
fi
