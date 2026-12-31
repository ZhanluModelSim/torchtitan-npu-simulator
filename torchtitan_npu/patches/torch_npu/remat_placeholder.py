# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Keep torch_remat replay placeholders storage-free on Ascend."""

import functools

import torch
import torch_npu
import torch_remat._placeholder

# importlib.reload retains globals. Capturing our own wrapper would recurse.
_original_null_storage = globals().get("_original_null_storage", torch_remat._placeholder._null_storage)


@functools.wraps(_original_null_storage)
def _patched_null_storage(nbytes: int, device: torch.device) -> torch.UntypedStorage:
    storage = _original_null_storage(nbytes, device)
    if device.type != "npu":
        return storage

    # Tensor.set_ needs the format descriptor of an NPUStorageImpl. Some
    # torch_npu builds reject a null pointer with a positive size, so transfer
    # both from torch_remat into a zero-byte native storage.
    npu_storage = torch.UntypedStorage(0, device=device)
    npu_storage._swap_data_ptr_(storage)  # pyrefly: ignore [missing-attribute]
    return npu_storage


def apply() -> None:
    if torch_npu.npu.is_available():
        torch_remat._placeholder._null_storage = _patched_null_storage


apply()
