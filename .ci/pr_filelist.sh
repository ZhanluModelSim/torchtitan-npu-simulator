# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Source this before changing directory so PR_FILELIST is relative to the caller.
pr_filelist="${PR_FILELIST:-$(dirname "${BASH_SOURCE[0]}")/../pr_filelist.txt}"
pr_args=()
if [[ -n "${PR_FILELIST:-}" || -f "$pr_filelist" ]]; then
    [[ "$pr_filelist" == /* ]] || pr_filelist="$PWD/$pr_filelist"
    pr_args=("--pr-filelist=$pr_filelist")
else
    pr_filelist=""
fi
