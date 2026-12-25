# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the Ascend NPU torch_remat placeholder storage patch."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
import torch_remat._placeholder as upstream_placeholder

_PATCH_PATH = Path(__file__).resolve().parents[4] / "torchtitan_npu" / "patches" / "torch_npu" / "remat_placeholder.py"


@pytest.fixture
def remat_patch(monkeypatch):
    """Load the patch module in isolation without activating package-wide NPU hooks."""
    available = [False]
    calls: list[tuple[int, object, int]] = []
    fake_storage = object()

    fake_npu = types.ModuleType("torch_npu")
    fake_npu.__dict__["npu"] = types.SimpleNamespace(is_available=lambda: available[0])
    fake_npu.__dict__["_C"] = types.SimpleNamespace(
        _construct_storage_from_data_pointer=lambda ptr, dev, n: (calls.append((ptr, dev, n)), fake_storage)[1]
    )
    monkeypatch.setitem(sys.modules, "torch_npu", fake_npu)
    monkeypatch.setattr(upstream_placeholder, "_null_storage", upstream_placeholder._null_storage)

    spec = importlib.util.spec_from_file_location("remat_placeholder_test", _PATCH_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, fake_npu, available, calls, fake_storage


def test_apply_requires_npu_and_storage_factory(remat_patch) -> None:
    module, fake_npu, available, _, _ = remat_patch
    assert upstream_placeholder._null_storage is module._original_null_storage

    available[0] = True
    saved_c = fake_npu._C
    fake_npu.__dict__["_C"] = types.SimpleNamespace()
    module.apply()
    assert upstream_placeholder._null_storage is module._original_null_storage

    fake_npu.__dict__["_C"] = saved_c
    module.apply()
    module.apply()
    assert upstream_placeholder._null_storage is module._patched_null_storage


def test_null_storage_routes_npu_and_preserves_cpu_placeholder(remat_patch) -> None:
    module, _, available, calls, fake_storage = remat_patch
    available[0] = True
    module.apply()

    fake_npu_dev = types.SimpleNamespace(type="npu")
    assert upstream_placeholder._null_storage(4096, fake_npu_dev) is fake_storage
    assert calls == [(0, fake_npu_dev, 4096)]

    meta = upstream_placeholder._TensorMetadata((4, 8), (8, 1), torch.float32, torch.device("cpu"), 128)
    placeholder = upstream_placeholder._make_placeholder_tensor(meta, "skipped-region", requires_grad=True)
    assert len(calls) == 1
    assert upstream_placeholder._is_placeholder(placeholder)
    assert upstream_placeholder._placeholder_message(placeholder.view(32)) == "skipped-region"
