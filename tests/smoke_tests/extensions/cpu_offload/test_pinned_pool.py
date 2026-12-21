# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(not torch_npu.npu.is_available(), reason="Ascend NPU is required"),
]


class PoolAwareTensor(torch.nn.Parameter):
    def __new__(cls, data: torch.Tensor, _metadata: object):
        return super().__new__(cls, data, requires_grad=data.requires_grad)

    def __init__(self, data: torch.Tensor, metadata: object):
        self._data = data
        self.metadata = metadata

    def _pin_memory_with_pool(self, pin_copy):
        result = type(self)(pin_copy(self._data), self.metadata)
        result.requires_grad_(self.requires_grad)
        return result


def test_pinned_pool_uses_npu_pinned_allocator_without_dropping_subclass(monkeypatch):
    """Exercise pooled pinning with one NPU runtime and a 4x6 FP32 CPU source tensor."""
    from torchtitan_npu.extensions.cpu_offload import pinned_pool

    original_pin_memory = pinned_pool._ORIG_PIN_MEMORY or torch.Tensor.pin_memory
    monkeypatch.setattr(torch.Tensor, "pin_memory", original_pin_memory)
    monkeypatch.setattr(pinned_pool, "_ORIG_PIN_MEMORY", None)
    monkeypatch.setattr(pinned_pool, "_MIN_CHUNK", 1024)
    monkeypatch.setattr(pinned_pool, "_MAX_CHUNK", 1024)
    torch_npu.npu.set_device(0)

    data = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    metadata = object()
    wrapper = PoolAwareTensor(data, metadata)
    pool = pinned_pool.PinnedFlatPool("smoke")

    with pool.pinned_pin_window():
        pinned = wrapper.pin_memory()

    assert isinstance(pinned, PoolAwareTensor)
    assert pinned.metadata is metadata
    assert pinned.is_pinned()
    assert pinned._data.is_pinned()
    assert torch.equal(pinned._data, data)
