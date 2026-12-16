# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_requirements_scopes_external_wheel_sources_via_find_links() -> None:
    lines = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    extra_indexes = [line for line in lines if line.startswith("--extra-index-url")]
    assert extra_indexes == [], f"Unexpected global --extra-index-url entries: {extra_indexes}"
    index_urls = [line for line in lines if line.startswith("--index-url") or line.startswith("-i ") or line == "-i"]
    assert index_urls == [], f"Unexpected --index-url entries: {index_urls}"

    find_links = [line.split(maxsplit=1)[1] for line in lines if line.startswith("--find-links")]
    assert "https://download.pytorch.org/whl/cpu/torch/" in find_links
    assert "https://download.pytorch.org/whl/cpu/torchvision/" in find_links
    assert "https://download.pytorch.org/whl/cpu/torchao/" in find_links
    assert "https://ascend.devcloud.huaweicloud.com/artifactory/ascend-pypi/simple/torch-npu/" in find_links
    assert "https://repo.huaweicloud.com/ascend/repos/pypi/triton-ascend/" in find_links
    assert "torch==2.14.0" in lines
    assert "torch_npu==2.14.0" in lines
    assert "pyarrow<26" in lines


def test_gitcode_dockerfile_filters_torch_npu_find_links() -> None:
    dockerfile = (ROOT / ".ci" / "gitcode.dockerfile").read_text(encoding="utf-8")
    assert "grep '^--find-links[[:space:]].*torch-npu' /tmp/requirements.txt" in dockerfile
