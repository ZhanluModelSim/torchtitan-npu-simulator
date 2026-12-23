# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -e

source "$(dirname "${BASH_SOURCE[0]}")/pr_filelist.sh"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source "${ASCEND_SET_ENV_PATH:-/usr/local/Ascend/cann/set_env.sh}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1
export CXXFLAGS="${CXXFLAGS:-} -std=c++20"
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"

export PYTHON_BIN="${PYTHON_BIN:-python3.12}"

result=0
# Main-repo converter tests need the checkout even when TorchAO selects no tests.
if [[ -n "$pr_filelist" ]]; then
    export PYTHONPATH="${PWD}/experiments/torchao-npu:$PYTHONPATH"
    TORCHAO_MAIN_UT=1 PR_FILELIST="$pr_filelist" bash experiments/torchao-npu/scripts/run_tests.sh cpu || result=1
fi
"${PYTHON_BIN}" -m pytest "${pr_args[@]}" -v --tb=short tests/unit_tests || result=1
if [[ -z "$pr_filelist" ]]; then
    bash experiments/torchao-npu/scripts/run_tests.sh cpu || result=1
fi
exit "${result}"
