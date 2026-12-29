# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.utils._pytree as pytree

from torchtitan_npu.extensions.cpu_offload import pinned_pool


def _pool_aware_dispatch(cls, func, types, args=(), kwargs=None):
    kwargs = kwargs or {}
    unwrap = lambda value: value._data if isinstance(value, cls) else value
    return func(*pytree.tree_map(unwrap, args), **pytree.tree_map(unwrap, kwargs))


_TENSOR_DISPATCH_NAME = "__" + "torch_dispatch__"


class _PoolAwareTensorBase(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor, metadata: object):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            data.size(),
            strides=data.stride(),
            dtype=data.dtype,
            layout=data.layout,
            device=data.device,
            requires_grad=data.requires_grad,
        )

    def __init__(self, data: torch.Tensor, metadata: object):
        self._data = data
        self.metadata = metadata

    def _pin_memory_with_pool(self, pin_copy):
        result = type(self)(pin_copy(self._data), self.metadata)
        result.requires_grad_(self.requires_grad)
        return result


PoolAwareTensor = type(
    "PoolAwareTensor",
    (_PoolAwareTensorBase,),
    {_TENSOR_DISPATCH_NAME: classmethod(_pool_aware_dispatch)},
)


def test_pinned_pool_pin_memory_retains_supported_tensor_subclass(monkeypatch):
    original_pin_memory = pinned_pool._ORIG_PIN_MEMORY or torch.Tensor.pin_memory
    monkeypatch.setattr(torch.Tensor, "pin_memory", original_pin_memory)
    monkeypatch.setattr(pinned_pool, "_ORIG_PIN_MEMORY", None)

    allocations = []

    def allocate(pool, shape, dtype):
        tensor = torch.empty(shape, dtype=dtype)
        allocations.append(tensor)
        return tensor

    monkeypatch.setattr(pinned_pool.PinnedFlatPool, "allocate", allocate)
    data = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    metadata = object()
    wrapper = PoolAwareTensor(data, metadata)
    pool = pinned_pool.PinnedFlatPool("test")

    with pool.pinned_pin_window():
        pinned = wrapper.pin_memory()

    assert isinstance(pinned, PoolAwareTensor)
    assert pinned.metadata is metadata
    assert len(allocations) == 1
    assert pinned._data is allocations[0]
    assert torch.equal(pinned._data, data)


def test_pinned_pool_pin_memory_falls_back_to_native_for_other_subclass(monkeypatch):
    original_pin_memory = pinned_pool._ORIG_PIN_MEMORY or torch.Tensor.pin_memory
    monkeypatch.setattr(torch.Tensor, "pin_memory", original_pin_memory)
    monkeypatch.setattr(pinned_pool, "_ORIG_PIN_MEMORY", None)

    fallback_calls = []

    def fake_original_pin_memory(self, *args, **kwargs):
        fallback_calls.append(self)
        return torch.empty_like(self)

    class _OtherSubclassBase(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            return torch.Tensor._make_wrapper_subclass(
                cls,
                data.size(),
                strides=data.stride(),
                dtype=data.dtype,
                layout=data.layout,
                device=data.device,
            )

        def __init__(self, data: torch.Tensor):
            self._data = data

    OtherSubclass = type(
        "OtherSubclass",
        (_OtherSubclassBase,),
        {_TENSOR_DISPATCH_NAME: classmethod(_pool_aware_dispatch)},
    )
    pinned_pool._install_guarded_wrapper()
    monkeypatch.setattr(pinned_pool, "_ORIG_PIN_MEMORY", fake_original_pin_memory)
    wrapper = OtherSubclass(torch.arange(12, dtype=torch.float32).reshape(3, 4))
    pool = pinned_pool.PinnedFlatPool("test")

    with pool.pinned_pin_window():
        pinned = wrapper.pin_memory()

    assert fallback_calls == [wrapper]
    assert type(pinned) is torch.Tensor


def test_pinned_pool_routes_nn_parameter_like_plain_tensor(monkeypatch):
    original_pin_memory = pinned_pool._ORIG_PIN_MEMORY or torch.Tensor.pin_memory
    monkeypatch.setattr(torch.Tensor, "pin_memory", original_pin_memory)
    monkeypatch.setattr(pinned_pool, "_ORIG_PIN_MEMORY", None)

    allocations = []

    def allocate(pool, shape, dtype):
        tensor = torch.empty(shape, dtype=dtype)
        allocations.append(tensor)
        return tensor

    monkeypatch.setattr(pinned_pool.PinnedFlatPool, "allocate", allocate)
    data = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    parameter = torch.nn.Parameter(data, requires_grad=True)
    pool = pinned_pool.PinnedFlatPool("test")

    with pool.pinned_pin_window():
        pinned = parameter.pin_memory()

    assert type(pinned) is torch.Tensor
    assert len(allocations) == 1
    assert pinned is allocations[0]
    assert torch.equal(pinned, data)
    assert pinned.requires_grad is True
    assert pinned.grad_fn is not None
    pinned.sum().backward()
    assert torch.equal(parameter.grad, torch.ones_like(parameter))

    direct = pool.pin_copy(parameter)
    assert len(allocations) == 2
    assert type(direct) is torch.Tensor
    assert torch.equal(direct, data)


def test_pin_copy_delegates_nonqualifying_sources_without_allocating(monkeypatch):
    calls = []

    def fake_original(src):
        calls.append(src)
        return src

    monkeypatch.setattr(pinned_pool, "_ORIG_PIN_MEMORY", fake_original)
    allocations = []
    monkeypatch.setattr(
        pinned_pool.PinnedFlatPool,
        "allocate",
        lambda pool, shape, dtype: allocations.append((shape, dtype)) or torch.empty(shape, dtype=dtype),
    )
    pool = pinned_pool.PinnedFlatPool("test")
    non_contiguous = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    meta = torch.empty(2, 2, device="meta")

    assert pool.pin_copy(non_contiguous) is non_contiguous
    assert pool.pin_copy(meta) is meta
    assert calls == [non_contiguous, meta]
    assert not allocations

    wrapper = PoolAwareTensor(non_contiguous, object())
    pinned_wrapper = wrapper._pin_memory_with_pool(pool.pin_copy)
    assert pinned_wrapper._data is non_contiguous
    assert pinned_wrapper._data.stride() == non_contiguous.stride()
    assert calls[-1] is non_contiguous
    assert not allocations


def test_pin_copy_delegates_already_pinned_sources_without_allocating(monkeypatch):
    calls = []

    def fake_original(src):
        calls.append(src)
        return src

    monkeypatch.setattr(pinned_pool, "_ORIG_PIN_MEMORY", fake_original)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    allocations = []
    monkeypatch.setattr(
        pinned_pool.PinnedFlatPool,
        "allocate",
        lambda pool, shape, dtype: allocations.append((shape, dtype)) or torch.empty(shape, dtype=dtype),
    )
    pool = pinned_pool.PinnedFlatPool("test")
    already_pinned = torch.arange(4, dtype=torch.float32)

    assert pool.pin_copy(already_pinned) is already_pinned
    assert calls == [already_pinned]
    assert not allocations
