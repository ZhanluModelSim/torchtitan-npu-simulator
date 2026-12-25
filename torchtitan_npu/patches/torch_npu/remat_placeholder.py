# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Route NPU torch_remat placeholder null storage through torch_npu.

``torch._C._construct_storage_from_data_pointer`` builds a bare
``c10::StorageImpl`` rather than ``torch_npu::NPUStorageImpl``, causing
``Tensor.set_`` on NPU to corrupt the heap (SIGSEGV) during saved-region
recompute. ``torch_npu._C._construct_storage_from_data_pointer`` preserves
zero-HBM placeholder semantics with a valid ``NPUStorageImpl``.
"""

import functools

import torch
import torch_npu
import torch_remat._placeholder

_original_null_storage = torch_remat._placeholder._null_storage


@functools.wraps(_original_null_storage)
def _patched_null_storage(nbytes: int, device: torch.device) -> torch.UntypedStorage:
    if device.type == "npu":
        return torch_npu._C._construct_storage_from_data_pointer(0, device, nbytes)
    return _original_null_storage(nbytes, device)


def apply() -> None:
    if not torch_npu.npu.is_available():
        return
    if not hasattr(getattr(torch_npu, "_C", None), "_construct_storage_from_data_pointer"):
        return
    torch_remat._placeholder._null_storage = _patched_null_storage


apply()
