# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# TorchTitan-NPU master (0.4.0) CI runtime image for Ascend A3 (openEuler 24.03, Python 3.12, aarch64).
ARG BASE_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.3.0-beta.1-a3-openeuler24.03-py3.12-devel
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG CANN_DATE=""
ARG CANN_VERSION="9.3.0"
ARG PTA_DAILY_TAG="20261215.3"
ARG FORCE_REINSTALL_PTA="0"
ARG PYBIND11_VERSION="3.0.4"

ENV PATH="/usr/local/python3.12.16/bin:${PATH}" \
    PYTHONNOUSERSITE=1 \
    ATB_CXX_ABI=1

RUN printf '%s\n' \
    '/usr/local/Ascend/driver/lib64' \
    '/usr/local/Ascend/driver/lib64/common' \
    '/usr/local/Ascend/driver/lib64/driver' \
    '/usr/local/dcmi' \
    > /etc/ld.so.conf.d/ascend-driver.conf \
    && ldconfig \
    && printf '%s\n' \
    '[global]' \
    'index-url = https://mirrors.huaweicloud.com/repository/pypi/simple' \
    'trusted-host = mirrors.huaweicloud.com' \
    'timeout = 120' \
    > /etc/pip.conf \
    && chmod 0644 /etc/pip.conf

RUN set -euo pipefail; \
    if [[ -n "${CANN_DATE}" ]]; then \
        rm -rf /usr/local/Ascend/cann* /usr/local/Ascend/ascend-toolkit /usr/local/Ascend/nnal; \
        mkdir -p /tmp/cann_pkg && cd /tmp/cann_pkg; \
        CANN_BASE_URL="https://ascend-ci.obs.cn-north-4.myhuaweicloud.com/package/master/${CANN_DATE}/aarch64"; \
        curl -fL -sS -o "Ascend-cann-toolkit_${CANN_VERSION}_linux-aarch64.run" \
            "${CANN_BASE_URL}/Ascend-cann-toolkit_${CANN_VERSION}_linux-aarch64.run"; \
        curl -fL -sS -o "Ascend-cann-A3-ops_${CANN_VERSION}_linux-aarch64.run" \
            "${CANN_BASE_URL}/Ascend-cann-A3-ops_${CANN_VERSION}_linux-aarch64.run"; \
        chmod +x Ascend-cann-*.run; \
        ./Ascend-cann-toolkit_${CANN_VERSION}_linux-aarch64.run --full --quiet --nox11 --install-path=/usr/local/Ascend; \
        ./Ascend-cann-A3-ops_${CANN_VERSION}_linux-aarch64.run --install --quiet --nox11 --install-path=/usr/local/Ascend; \
        cd / && rm -rf /tmp/cann_pkg; \
        sed -i '/\/usr\/local\/Ascend\//d' /etc/profile /root/.bashrc; \
        echo '[ -f /usr/local/Ascend/cann/set_env.sh ] && source /usr/local/Ascend/cann/set_env.sh' >> /etc/profile; \
    fi

RUN set -euo pipefail; \
    PYTORCH_SPECS=("torch==2.15.0+cpu" "torchvision==0.29.2+cpu" "torchao==0.17.0+cpu"); \
    MISSING_PT="$(python3 -c 'import importlib.metadata as m, sys; inst = {(d.metadata.get("Name") or "").lower().replace("_", "-"): d.version.split("+")[0] for d in m.distributions()}; print(" ".join(s for s in sys.argv[1:] if (lambda n, v: inst.get(n.lower().replace("_", "-"), "") != v.split("+")[0])(*s.split("==", 1))))' "${PYTORCH_SPECS[@]}")"; \
    if [[ -n "${MISSING_PT}" ]]; then \
        read -r -a PT_PKGS <<< "${MISSING_PT}"; \
        python3 -m pip install --no-cache-dir --no-deps --prefer-binary --retries 10 \
            --index-url https://download.pytorch.org/whl/cpu \
            "${PT_PKGS[@]}"; \
    fi; \
    TRITON_OK="$(python3 -c 'import importlib.metadata as m; print(1 if any((d.metadata.get("Name") or "").lower().replace("_","-")=="triton-ascend" and d.version.split("+")[0]=="3.2.1" for d in m.distributions()) else 0)')"; \
    if [[ "${TRITON_OK}" != "1" ]]; then \
        python3 -m pip install --no-cache-dir --prefer-binary --retries 10 \
            --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple \
            triton-ascend==3.2.1; \
    fi

RUN set -euo pipefail; \
    PYPI_SPECS=( \
        "filelock" "typing-extensions" "sympy" "networkx" "jinja2" "fsspec" \
        "torchtitan==0.4.0" "attn-gym==0.0.17" "spmd_types==0.3.1" "torch_remat==0.2.2" \
        "torch_checkpointing==0.1.1" "renderers==0.1.12" "grain==0.2.18" "tyro>=1.0.5" \
        "datasets" "transformers" "einops" "pillow" "av" "sentencepiece" "tensorboard" \
        "packaging" "numpy==1.26.4" "pyarrow<26" "scipy==1.13.1" "safetensors==0.8.0" \
        "tokenizers==0.23.2" "PyYAML" "ninja" "pybind11==${PYBIND11_VERSION}" \
        "psutil" "pytest==8.3.2" "pytest-xdist" \
    ); \
    MISSING_PYPI="$(python3 -c 'import importlib.metadata as m, re, sys; vt = lambda s: tuple(int(x) for x in re.findall(r"\d+", s.split("+")[0])[:4]); inst = {re.sub(r"[-_.]+", "-", d.metadata["Name"].lower()): d.version for d in m.distributions() if d.metadata.get("Name")}; norm = lambda n: re.sub(r"[-_.]+", "-", n.lower()); ok = lambda s: (lambda p: (lambda n, op, req: (n in inst) and (not op or (op == "==" and inst[n].split("+")[0] == req.split("+")[0]) or (op == ">=" and vt(inst[n]) >= vt(req)) or (op == "<" and vt(inst[n]) < vt(req))))(norm(p[0]), p[1], p[2]))(re.match(r"^([A-Za-z0-9_.-]+)(==|>=|<)?(.*)$", s).groups()); print(" ".join(s for s in sys.argv[1:] if not ok(s)))' "${PYPI_SPECS[@]}")"; \
    if [[ -n "${MISSING_PYPI}" ]]; then \
        read -r -a PYPI_PKGS <<< "${MISSING_PYPI}"; \
        python3 -m pip install --no-cache-dir --prefer-binary --retries 10 \
            "${PYPI_PKGS[@]}"; \
    fi

RUN set -euo pipefail; \
    PTA_DATE="${PTA_DAILY_TAG%%.*}"; \
    INSTALLED_NPU="$(python3 -c 'import importlib.metadata as m; print(m.version("torch-npu"))' 2>/dev/null || true)"; \
    if [[ -n "${PTA_DAILY_TAG}" ]] && [[ "${FORCE_REINSTALL_PTA}" == "1" || "${INSTALLED_NPU}" != "2.15.0.dev${PTA_DATE}"* ]]; then \
        mkdir -p /tmp/pta_pkg && cd /tmp/pta_pkg; \
        curl -fL -sS -o pytorch_v2.15.0_py312.tar.gz \
            "https://pytorch-package.obs.cn-north-4.myhuaweicloud.com/pta/Daily/v2.15.0/${PTA_DAILY_TAG}/pytorch_v2.15.0_py312.tar.gz"; \
        tar -xzf pytorch_v2.15.0_py312.tar.gz; \
        python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
            torch_npu-2.15.0*aarch64.whl; \
        cd / && rm -rf /tmp/pta_pkg; \
    fi; \
    if [[ ! -e /usr/local/Ascend/ascend-toolkit/set_env.sh && -f /usr/local/Ascend/cann/set_env.sh ]]; then \
        mkdir -p /usr/local/Ascend/ascend-toolkit; \
        ln -sf /usr/local/Ascend/cann/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh; \
    fi; \
    find /usr/local/python3.12* -xdev ! -perm -o=r -exec chmod a+rX {} + 2>/dev/null || true; \
    mkdir -p /home/ci-bot && chmod 1777 /home/ci-bot

RUN set +euo pipefail; \
    if [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then \
        source /usr/local/Ascend/cann/set_env.sh || true; \
    elif [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then \
        source /usr/local/Ascend/ascend-toolkit/set_env.sh || true; \
    fi; \
    set -euo pipefail; \
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c "import importlib.metadata as m, torch, torch_npu, torchtitan, triton, torchao, attn_gym, spmd_types, torch_remat, torch_checkpointing, renderers, grain, tyro, datasets, transformers, einops, PIL, av, pybind11; print('torch:', torch.__version__, 'torch_npu:', torch_npu.__version__, 'torchtitan:', getattr(torchtitan, '__version__', 'ok'), 'triton-ascend:', m.version('triton-ascend'), 'pybind11:', pybind11.__version__)"

RUN printf '%s\n' \
    '#!/bin/bash' \
    '[ -f /usr/local/Ascend/cann/set_env.sh ] && source /usr/local/Ascend/cann/set_env.sh' \
    '[ -f /usr/local/Ascend/cann/share/info/ascendnpu-ir/bin/set_env.sh ] && source /usr/local/Ascend/cann/share/info/ascendnpu-ir/bin/set_env.sh' \
    '[ -f /usr/local/Ascend/nnal/atb/set_env.sh ] && source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi="${ATB_CXX_ABI:-1}"' \
    'exec "$@"' \
    > /usr/local/bin/cann_entrypoint.sh \
    && chmod +x /usr/local/bin/cann_entrypoint.sh

ARG DSV4_HF_ASSETS_PATH=""
ARG DSV41_HF_ASSETS_PATH=""
ENV DSV4_HF_ASSETS_PATH="${DSV4_HF_ASSETS_PATH}" \
    DSV41_HF_ASSETS_PATH="${DSV41_HF_ASSETS_PATH}"
