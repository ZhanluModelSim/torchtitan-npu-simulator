#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Run the selected integration suite. Pytest smoke runs in .ci/smoke_test.sh.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/pr_filelist.sh"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/setup_torchtitan.sh"
_setup_npu_test_env

# Both Qwen GDN cases require a Triton launcher that can compile the PyTorch headers with C++20.
INTEGRATION_TESTS_START="$(date +%s)"
"${PYTHON_BIN}" -m tests.integration_tests.run_tests "${pr_args[@]}" \
    "${OUTPUT_DIR}" \
    --test_suite "${INTEGRATION_TEST_SUITE:-models}" \
    --exclude qwen3_5_debugmodel_1rank,qwen3_5_packed_sft_cp2 \
    --module "${MODULE}" \
    --config "${CONFIG}" \
    --ngpu "${NGPU}" "$@"
INTEGRATION_TESTS_END="$(date +%s)"

echo "tests.integration_tests finished in $((INTEGRATION_TESTS_END - INTEGRATION_TESTS_START))s"
echo "integration test passed."
