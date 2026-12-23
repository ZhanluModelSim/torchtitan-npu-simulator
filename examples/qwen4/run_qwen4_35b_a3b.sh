#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

python3 - "${repo_root}/torchtitan_npu/models/qwen4/README.md" <<'PYTHON'
import sys
from importlib.metadata import PackageNotFoundError, version

required_versions = {
    "flash-linear-attention": "0.6.0",
    "fla-core": "0.6.0",
    "triton": "3.6.0",
    "triton-ascend": "3.6.0.post2",
}
mismatches = []
for package, required in required_versions.items():
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "not installed"
    if installed != required:
        mismatches.append(f"  {package} requires {required}, found {installed}")

if mismatches:
    raise SystemExit(
        "\n".join([
            "Qwen4 requires the following dependency versions.",
            *mismatches,
            f"See {sys.argv[1]} for installation instructions.",
        ])
    )
PYTHON

hf_assets_path=${HF_ASSETS_PATH:-./assets/hf/Qwen4}
MODULE=torchtitan_npu.models.qwen4 CONFIG=qwen4_35b_a3b NGPU=${NGPU:-8} \
    exec bash "${repo_root}/scripts/run_train.sh" \
    --hf-assets-path "${hf_assets_path}" \
    --checkpoint.initial-load-path "${hf_assets_path}" \
    --parallelism.context-parallel-degree 2 \
    --training.steps 2 \
    --dump-folder ./outputs/qwen4 \
    "$@"
