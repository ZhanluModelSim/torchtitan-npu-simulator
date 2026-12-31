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
    fake_npu = types.ModuleType("torch_npu")
    fake_npu.__dict__["npu"] = types.SimpleNamespace(is_available=lambda: available[0])
    monkeypatch.setitem(sys.modules, "torch_npu", fake_npu)
    monkeypatch.setattr(upstream_placeholder, "_null_storage", upstream_placeholder._null_storage)

    # Make the isolated module discoverable by importlib.reload.
    monkeypatch.syspath_prepend(str(_PATCH_PATH.parent))
    spec = importlib.util.spec_from_file_location(_PATCH_PATH.stem, _PATCH_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module, available


def test_apply_is_reload_safe_and_preserves_cpu_placeholders(remat_patch) -> None:
    module, available = remat_patch
    original = upstream_placeholder._null_storage
    assert original is module._original_null_storage
    available[0] = True
    module.apply()
    module.apply()
    importlib.reload(module)
    assert upstream_placeholder._null_storage is module._patched_null_storage
    assert module._original_null_storage is original

    meta = upstream_placeholder._TensorMetadata((4, 8), (8, 1), torch.float32, torch.device("cpu"), 128)
    placeholder = upstream_placeholder._make_placeholder_tensor(meta, "skipped-region", requires_grad=True)
    assert placeholder.untyped_storage().nbytes() == 128
    assert upstream_placeholder._is_placeholder(placeholder)
    assert upstream_placeholder._placeholder_message(placeholder.view(32)) == "skipped-region"


def test_npu_transfers_logical_size_to_empty_native_storage(remat_patch, monkeypatch) -> None:
    module, available = remat_patch
    available[0] = True
    module.apply()
    npu = types.SimpleNamespace(type="npu")
    source = module._original_null_storage(4096, torch.device("cpu"))
    native = torch.UntypedStorage(0)

    def empty(size, *, device):
        assert size == 0 and device is npu
        return native

    def null(size, device):
        assert size == 4096 and device is npu
        return source

    # Use real CPU storages to check the swap. Device semantics need the NPU smoke test.
    monkeypatch.setattr(module, "torch", types.SimpleNamespace(UntypedStorage=empty))
    monkeypatch.setattr(module, "_original_null_storage", null)
    storage = upstream_placeholder._null_storage(4096, npu)
    assert storage is native
    assert storage.nbytes() == 4096
    assert source.nbytes() == 0
