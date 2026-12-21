# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Source: https://gitcode.com/ascend-nova/novaswap
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch_npu

# TORCHTITAN-NPU MOD: use the plugin-local process pool instead of global state.
# Remove when: this backend is moved to a shared upstream swap package.
from .storage.pinned_cpu_memory_pool import PinnedCpuStorage

logger = logging.getLogger(__name__)


@dataclass
class SwapHandle:
    """Handle returned by asynchronous swap primitives."""

    tensor_npu: torch.Tensor | None = None
    tensor_cpu: torch.Tensor | None = None
    swap_event: torch_npu.npu.Event | None = None
    is_completed: bool = False
    use_storage_copy: bool = False
    owner: str | None = None
    transfer: str = "D2H"
    device_waited: bool = False
    snapshot_shape: torch.Size | None = None


@dataclass
class SwapGroupHandle(SwapHandle):
    """One packed CPU allocation backing multiple independent NPU tensors."""

    tensors_npu: tuple[torch.Tensor, ...] = ()
    offsets: tuple[int, ...] = ()


def _logical_nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def validate_tensor_for_swap(tensor: torch.Tensor) -> None:
    """Validate the storage contract before scheduling an asynchronous copy."""
    if tensor.is_conj() or tensor.is_neg():
        raise ValueError(
            "Unified swap D2H does not support conjugate or negative view tensors; "
            f"got is_conj={tensor.is_conj()}, is_neg={tensor.is_neg()}."
        )
    expected_bytes = _logical_nbytes(tensor)
    actual_bytes = tensor.untyped_storage().size()
    if not (tensor.is_contiguous() and tensor.storage_offset() == 0 and actual_bytes == expected_bytes):
        raise ValueError(
            "Unified swap D2H only supports contiguous tensors with compact storage; "
            f"got shape={tuple(tensor.shape)}, stride={tuple(tensor.stride())}, "
            f"storage_offset={tensor.storage_offset()}, storage_bytes={actual_bytes}, "
            f"expected_bytes={expected_bytes}. This tensor is non-contiguous or a view."
        )


def _copy_logical_storage(source: torch.Tensor, destination: torch.Tensor) -> None:
    # Keep the original storage and its allocator context for pooled CPU views.
    # Slicing UntypedStorage loses pinned-allocation recognition on older
    # torch_npu runtimes and silently makes non_blocking copies synchronize.
    source_bytes = torch.empty(0, dtype=torch.uint8, device=source.device).set_(
        source.untyped_storage(),
        source.storage_offset() * source.element_size(),
        (_logical_nbytes(source),),
        (1,),
    )
    destination_bytes = torch.empty(0, dtype=torch.uint8, device=destination.device).set_(
        destination.untyped_storage(),
        destination.storage_offset() * destination.element_size(),
        (_logical_nbytes(destination),),
        (1,),
    )
    destination_bytes.copy_(source_bytes, non_blocking=True)


def d2h_group(
    tensors: tuple[torch.Tensor, ...],
    offsets: tuple[int, ...],
    total_bytes: int,
    stream: torch_npu.npu.Stream,
    *,
    owner: str | None = None,
) -> SwapGroupHandle:
    """Offload a tensor group through one packed pinned-CPU allocation."""
    for tensor in tensors:
        validate_tensor_for_swap(tensor)
    tensor_cpu = PinnedCpuStorage.allocate(total_bytes, owner=owner)
    try:
        current_event = torch_npu.npu.Event()
        current_event.record()
        with torch.no_grad(), torch_npu.npu.stream(stream):
            stream.wait_event(current_event)
            for tensor, offset in zip(tensors, offsets, strict=True):
                _copy_logical_storage(tensor, tensor_cpu.narrow(0, offset, _logical_nbytes(tensor)))
            swap_event = torch_npu.npu.Event()
            swap_event.record()
    except Exception:
        stream.synchronize()
        PinnedCpuStorage.free(tensor_cpu, owner=owner)
        raise
    return SwapGroupHandle(
        tensor_cpu=tensor_cpu,
        swap_event=swap_event,
        use_storage_copy=True,
        owner=owner,
        transfer="D2H",
        tensors_npu=tensors,
        offsets=offsets,
    )


def _h2d_group(handle: SwapGroupHandle, stream: torch_npu.npu.Stream) -> SwapGroupHandle:
    tensor_cpu = handle.tensor_cpu
    if tensor_cpu is None:
        raise RuntimeError("H2D requires a packed CPU buffer")
    try:
        with torch.no_grad(), torch_npu.npu.stream(stream):
            if handle.swap_event is not None:
                stream.wait_event(handle.swap_event)
            staging_npu = torch.empty(tensor_cpu.numel(), dtype=torch.uint8, device=handle.tensors_npu[0].device)
            _copy_logical_storage(tensor_cpu, staging_npu)
            for tensor, offset in zip(handle.tensors_npu, handle.offsets, strict=True):
                num_bytes = _logical_nbytes(tensor)
                if tensor.untyped_storage().size() != num_bytes:
                    tensor.untyped_storage().resize_(num_bytes)
                _copy_logical_storage(staging_npu.narrow(0, offset, num_bytes), tensor)
            # Keep queued copies safe without retaining staging until the next offload.
            staging_npu.record_stream(stream)
            del staging_npu
            swap_event = torch_npu.npu.Event()
            swap_event.record()
    except Exception:
        stream.synchronize()
        raise
    result = SwapGroupHandle(
        tensor_cpu=tensor_cpu,
        swap_event=swap_event,
        use_storage_copy=True,
        owner=handle.owner,
        transfer="H2D",
        tensors_npu=handle.tensors_npu,
        offsets=handle.offsets,
    )
    handle.tensor_cpu = None
    return result


def _foreach_copy_(destinations: list[torch.Tensor], sources: list[torch.Tensor]) -> None:
    foreach_copy = getattr(torch, "_foreach_copy_", None)
    if foreach_copy is None:
        for destination, source in zip(destinations, sources, strict=True):
            destination.copy_(source, non_blocking=True)
    else:
        foreach_copy(destinations, sources, non_blocking=True)


def _logical_storage_view(tensor: torch.Tensor) -> torch.Tensor:
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        tensor.untyped_storage(), tensor.storage_offset() * tensor.element_size(), (_logical_nbytes(tensor),), (1,)
    )


def d2h_many(tensors: list[torch.Tensor], stream, owners: Sequence[str | None]) -> list[SwapHandle]:
    if not tensors:
        return []
    for tensor in tensors:
        validate_tensor_for_swap(tensor)
    if len(tensors) != len(owners):
        raise ValueError("owners must match tensors")
    cpu_tensors = []
    try:
        for tensor, owner in zip(tensors, owners, strict=True):
            cpu_tensors.append(PinnedCpuStorage.allocate(_logical_nbytes(tensor), owner=owner))
    except Exception:
        for buffer, owner in zip(cpu_tensors, owners, strict=False):
            PinnedCpuStorage.free(buffer, owner=owner)
        raise
    try:
        ready = torch_npu.npu.Event()
        ready.record()
        with torch.no_grad(), torch_npu.npu.stream(stream):
            stream.wait_event(ready)
            _foreach_copy_([_logical_storage_view(t) for t in cpu_tensors], [_logical_storage_view(t) for t in tensors])
            event = torch_npu.npu.Event()
            event.record()
    except Exception:
        stream.synchronize()
        for tensor, owner in zip(cpu_tensors, owners, strict=True):
            PinnedCpuStorage.free(tensor, owner=owner)
        raise
    return [
        SwapHandle(
            tensor_npu=tensor, tensor_cpu=buffer, swap_event=event, use_storage_copy=True, owner=owner, transfer="D2H"
        )
        for tensor, buffer, owner in zip(tensors, cpu_tensors, owners, strict=True)
    ]


def h2d_many(handles: list[SwapHandle], stream) -> list[SwapHandle]:
    if not handles:
        return []
    cpus, npus = [], []
    original_targets = []
    for handle in handles:
        cpu, npu = handle.tensor_cpu, handle.tensor_npu
        if cpu is None or npu is None:
            raise RuntimeError("H2D requires CPU and NPU tensors")
        shape = handle.snapshot_shape if handle.snapshot_shape is not None else npu.shape
        if _logical_nbytes(cpu) != shape.numel() * npu.element_size():
            raise ValueError("Raw H2D storage sizes do not match")
        cpus.append(cpu)
        npus.append(npu)
        original_targets.append((npu.shape, npu.untyped_storage().size()))
    ready = torch_npu.npu.Event()
    ready.record()
    try:
        with torch.no_grad(), torch_npu.npu.stream(stream):
            stream.wait_event(ready)
            for handle, npu in zip(handles, npus, strict=True):
                if handle.swap_event is not None:
                    stream.wait_event(handle.swap_event)
                if handle.snapshot_shape is not None:
                    npu.resize_(handle.snapshot_shape)
                size = _logical_nbytes(npu)
                if npu.untyped_storage().size() != size:
                    npu.untyped_storage().resize_(size)
                npu.record_stream(stream)
            _foreach_copy_([_logical_storage_view(t) for t in npus], [_logical_storage_view(t) for t in cpus])
            event = torch_npu.npu.Event()
            event.record()
    except Exception:
        stream.synchronize()
        with torch.no_grad(), torch_npu.npu.stream(stream):
            for npu, (shape, storage_bytes) in zip(npus, original_targets, strict=True):
                if npu.shape != shape:
                    npu.resize_(shape)
                if npu.untyped_storage().size() != storage_bytes:
                    npu.untyped_storage().resize_(storage_bytes)
        raise
    restored = [
        SwapHandle(
            tensor_npu=h.tensor_npu,
            tensor_cpu=h.tensor_cpu,
            swap_event=event,
            use_storage_copy=h.use_storage_copy,
            owner=h.owner,
            transfer="H2D",
            snapshot_shape=h.snapshot_shape,
        )
        for h in handles
    ]
    for handle in handles:
        handle.tensor_cpu = None
    return restored


def d2h(
    tensor: torch.Tensor,
    stream: torch_npu.npu.Stream,
    owner: str | None = None,
) -> SwapHandle:
    """Asynchronously copy an NPU tensor to pinned CPU memory."""
    validate_tensor_for_swap(tensor)

    tensor_cpu = PinnedCpuStorage.allocate(_logical_nbytes(tensor), owner=owner)

    try:
        current_event = torch_npu.npu.Event()
        current_event.record()

        with torch.no_grad(), torch_npu.npu.stream(stream):
            stream.wait_event(current_event)
            _copy_logical_storage(tensor, tensor_cpu)
            swap_event = torch_npu.npu.Event()
            swap_event.record()
    except Exception:
        logger.warning(
            "D2H swap submission failed; synchronizing the stream and releasing "
            "the pinned CPU buffer before re-raising.",
            exc_info=True,
        )
        stream.synchronize()
        PinnedCpuStorage.free(tensor_cpu, owner=owner)
        raise

    return SwapHandle(
        tensor_npu=tensor,
        tensor_cpu=tensor_cpu,
        swap_event=swap_event,
        use_storage_copy=True,
        owner=owner,
        transfer="D2H",
    )


def h2d(handle: SwapHandle, stream: torch_npu.npu.Stream) -> SwapHandle:
    """Asynchronously copy pinned CPU storage back to the original NPU tensor."""
    if isinstance(handle, SwapGroupHandle):
        return _h2d_group(handle, stream)
    tensor_npu = handle.tensor_npu
    tensor_cpu = handle.tensor_cpu
    if tensor_npu is None or tensor_cpu is None:
        raise RuntimeError("H2D requires both NPU and CPU tensors in SwapHandle")

    current_event = torch_npu.npu.Event()
    current_event.record()

    if handle.snapshot_shape is not None:
        # The independent restore target belongs to the H2D stream. At
        # consumption remove_device_waited records it on the compute stream.
        with torch_npu.npu.stream(stream):
            tensor_npu.resize_(handle.snapshot_shape)

    # Dtype and layout cannot distinguish raw buffers from logical uint8 tensors.
    use_storage_copy = handle.use_storage_copy
    if use_storage_copy:
        cpu_bytes = _logical_nbytes(tensor_cpu)
        npu_bytes = _logical_nbytes(tensor_npu)
        if cpu_bytes != npu_bytes:
            raise ValueError(f"Raw H2D storage size {cpu_bytes} does not match NPU tensor size {npu_bytes}.")
        # A pooled byte buffer may be a slice of a larger slab, so copy its
        # logical byte range instead of comparing the backing storage sizes.
        if tensor_npu.untyped_storage().size() != npu_bytes:
            tensor_npu.untyped_storage().resize_(npu_bytes)
    else:
        if tensor_npu.shape != tensor_cpu.shape or tensor_npu.dtype != tensor_cpu.dtype:
            raise ValueError("Logical H2D copy requires matching NPU and CPU tensor shape and dtype.")
        validate_tensor_for_swap(tensor_npu)

    try:
        with torch.no_grad(), torch_npu.npu.stream(stream):
            stream.wait_event(current_event)
            if handle.swap_event is not None:
                stream.wait_event(handle.swap_event)
            if use_storage_copy:
                _copy_logical_storage(tensor_cpu, tensor_npu)
            else:
                tensor_npu.copy_(tensor_cpu, non_blocking=True)
            swap_event = torch_npu.npu.Event()
            swap_event.record()
    except Exception:
        stream.synchronize()
        raise

    result = SwapHandle(
        tensor_npu=tensor_npu,
        tensor_cpu=tensor_cpu,
        swap_event=swap_event,
        use_storage_copy=use_storage_copy,
        owner=handle.owner,
        transfer="H2D",
        snapshot_shape=handle.snapshot_shape,
    )
    handle.tensor_cpu = None  # Transfer CPU-buffer ownership to the H2D handle.
    return result
