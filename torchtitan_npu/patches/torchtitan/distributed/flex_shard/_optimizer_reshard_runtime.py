# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Upstream-PR: https://github.com/pytorch/torchtitan/pull/5677

"""Release eager DistMuon accelerator scratch between updates on TorchTitan 0.4.0.

Remove this module and its import when the pinned dependency includes #5677.
"""

from functools import wraps

import torch
import torchtitan.distributed.flex_shard._optimizer_reshard_runtime
from torchtitan.distributed.flex_shard._optimizer_reshard_runtime import (
    _BucketedRedistributionRuntime,
    _BufferSlot,
    _CommunicationContext,
    _RedistributionBucketPlan,
)


class _CallerBufferSlot(_BufferSlot):
    def reserve(self, requirements, *, device_handle, compute_stream, transfer_stream):
        with device_handle.stream(compute_stream):
            _reserve_slot(self, requirements)

    def record_compute_stream(self, stream):
        # Storage is allocated on the caller; run() joins transfers before release.
        pass


def _reserve_slot(slot, requirements):
    if not isinstance(slot, _CallerBufferSlot):
        slot = _CallerBufferSlot(buffers=slot.buffers)
    for (device, dtype), required in requirements.items():
        reserved = slot.buffers.setdefault(
            (device, dtype),
            torchtitan.distributed.flex_shard._optimizer_reshard_runtime._ReservedBuffers(),
        )
        for name in ("storage_exchange", "compute_exchange", "storage_scratch", "compute_scratch"):
            numel = getattr(required, name + "_numel")
            if numel is None:
                continue
            tensor = getattr(reserved, name)
            if tensor is None or tensor.numel() < numel:
                tensor = torch.empty(numel, dtype=dtype, device=device)
            if tensor.untyped_storage().nbytes():
                tensor.untyped_storage().resize_(0)
            setattr(reserved, name, tensor)
    return slot


def _scratch(runtime):
    slots = [runtime._local_slot]
    if runtime._context is not None:
        slots.extend(slot.buffers for slot in runtime._context.slots)
    for slot in slots:
        for buffers in slot.buffers.values():
            for tensor in (
                buffers.storage_exchange,
                buffers.compute_exchange,
                buffers.storage_scratch,
                buffers.compute_scratch,
            ):
                if tensor is not None:
                    yield tensor


def _resize_scratch(runtime, *, allocate):
    for tensor in _scratch(runtime):
        if not allocate and tensor.device.type == "cpu":
            continue
        storage = tensor.untyped_storage()
        size = tensor.numel() * tensor.element_size() if allocate else 0
        if storage.nbytes() != size:
            storage.resize_(size)


def apply() -> None:
    if hasattr(_BucketedRedistributionRuntime, "release_buffers"):
        return

    original_reserve = _BucketedRedistributionRuntime.reserve_buffers
    original_run = _BucketedRedistributionRuntime.run

    def _reserve_buffers(self, plans, *, local_tensor_spec):
        """Prepare tensor capacities and events once per plan, without storage."""
        if type(self) is not _BucketedRedistributionRuntime:
            # Offload can inherit slots created by the standard runtime.
            if self._context is not None:
                for slot in self._context.slots:
                    if isinstance(slot.buffers, _CallerBufferSlot):
                        slot.buffers = _BufferSlot(buffers=slot.buffers.buffers)
            return original_reserve(self, plans, local_tensor_spec=local_tensor_spec)
        context = self._context
        created_context = context is None and any(isinstance(plan, _RedistributionBucketPlan) for plan in plans)
        if created_context:
            context = _CommunicationContext.create(self._device)
            self._context = context
        if not isinstance(self._local_slot, _CallerBufferSlot):
            self._local_slot = _CallerBufferSlot(buffers=self._local_slot.buffers)
        if context is not None:
            for slot in context.slots:
                if not isinstance(slot.buffers, _CallerBufferSlot):
                    slot.buffers = _CallerBufferSlot(buffers=slot.buffers.buffers)
        result = original_reserve(self, plans, local_tensor_spec=local_tensor_spec)
        if created_context:
            caller = context.device_handle.current_stream(self._device)
            for slot in context.slots:
                slot.compute_input_ready.record(context.transfer_stream)
                slot.compute_done.record(caller)
                slot.done.record(context.transfer_stream)
        return result

    @wraps(original_run)
    def run(self, *args, **kwargs):
        # LocalPrefetchRuntime owns extra staging and address-keyed buffers.
        if type(self) is not _BucketedRedistributionRuntime:
            return original_run(self, *args, **kwargs)
        _resize_scratch(self, allocate=True)
        result = original_run(self, *args, **kwargs)
        # run() orders final transfers back to the caller before storage is freed.
        _resize_scratch(self, allocate=False)
        return result

    torchtitan.distributed.flex_shard._optimizer_reshard_runtime._BucketedRedistributionRuntime.reserve_buffers = wraps(
        original_reserve
    )(_reserve_buffers)
    torchtitan.distributed.flex_shard._optimizer_reshard_runtime._BucketedRedistributionRuntime.run = run


apply()
