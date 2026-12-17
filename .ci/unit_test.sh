# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TORCHTITAN_REPO="${TORCHTITAN_REPO:-https://gitcode.com/GitHub_Trending/to/torchtitan.git}"
TORCHTITAN_VERSION="$(grep -E '^torchtitan==' "${PROJECT_ROOT}/requirements.txt" | head -1 | cut -d= -f3 | tr -d '[:space:][:cntrl:]')"
TORCHTITAN_COMMIT="${TORCHTITAN_COMMIT:-v${TORCHTITAN_VERSION}}"

if [[ -z "${ASCEND_SET_ENV_PATH:-}" ]]; then
    ASCEND_SET_ENV_PATH=/usr/local/Ascend/cann/set_env.sh
    if [[ ! -r "${ASCEND_SET_ENV_PATH}" ]]; then
        ASCEND_SET_ENV_PATH=/home/jenkins/Ascend/cann-9.2.0/set_env.sh
    fi
fi
source "${ASCEND_SET_ENV_PATH}"
# Prevent torch from eagerly importing torch_npu while spmd_types is initializing.
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1

# Keep native extensions on the checkout filesystem in case /tmp is mounted noexec.
UT_VENV_DIR="$(mktemp -d "${PROJECT_ROOT}/.ut-venv.XXXXXX")"
trap 'rm -rf -- "${UT_VENV_DIR}"' EXIT
# Some tests also launch executables from their temporary directories.
mkdir "${UT_VENV_DIR}/tmp"
export TMPDIR="${UT_VENV_DIR}/tmp"
# Use the image's paired PyTorch wheels and install branch-specific dependencies in the venv.
python3.12 -m venv --system-site-packages "${UT_VENV_DIR}"
export PATH="${UT_VENV_DIR}/bin:${PATH}"
export PYTHON_BIN="${UT_VENV_DIR}/bin/python"
export TORCHTITAN_DIR="${TORCHTITAN_DIR:-${PROJECT_ROOT}/third_party/torchtitan}"
# Match the default package mirror in the CI Dockerfile.
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://repo.huaweicloud.com/repository/pypi/simple}"

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${TORCHTITAN_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

if [[ ! -d "${TORCHTITAN_DIR}/.git" ]]; then
    mkdir -p "$(dirname "${TORCHTITAN_DIR}")"
    git clone --filter=blob:none --no-checkout "${TORCHTITAN_REPO}" "${TORCHTITAN_DIR}"
fi
git -C "${TORCHTITAN_DIR}" fetch --depth 1 origin "${TORCHTITAN_COMMIT}"
git -C "${TORCHTITAN_DIR}" checkout --detach --quiet "${TORCHTITAN_COMMIT}"
"${PYTHON_BIN}" -c 'from importlib.metadata import version; print("torch==" + version("torch"))' \
    > "${UT_VENV_DIR}/runtime-constraints.txt"
"${PYTHON_BIN}" -m pip install \
    --constraint "${UT_VENV_DIR}/runtime-constraints.txt" \
    --find-links https://cann-ai.obs.cn-north-4.myhuaweicloud.com/torchtitan-npu/simple/torchft/index.html \
    -r requirements-dev.txt -e "${TORCHTITAN_DIR}" \
    'torchft==0.2.0' psutil
"${PYTHON_BIN}" -m pip install --no-deps -e . attn-gym==0.0.16

# TorchAO 0.17 uses CuTe helpers that moved in the prepared image's CUTLASS 4.8.1.
if "${PYTHON_BIN}" -m pip show nvidia-cutlass-dsl 2>/dev/null | grep -qx 'Version: 4\.8\.1'; then
    "${PYTHON_BIN}" -m pip install 'nvidia-cutlass-dsl[cu13]==4.5.2'
fi

"${PYTHON_BIN}" - <<'PY'
import torchtitan
import torch
import torchvision
from torchtitan.distributed.context_parallel.api import cp_shard

print(f"UT runtime: torch={torch.__version__}, torchvision={torchvision.__version__}, torchtitan={torchtitan.__file__}")
print(cp_shard.__module__)
PY
result=0
"${PYTHON_BIN}" -m pytest -v --tb=short tests/unit_tests || result=1
bash "${PROJECT_ROOT}/experiments/torchao-npu/scripts/run_tests.sh" cpu || result=1
exit "${result}"
