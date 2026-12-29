# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2006 Idiap Research Institute (Samy Bengio)
# Copyright (c) 2013 the respective contributors
# Licensed under the BSD 3-Clause License (see LICENSE for details).

"""NPU-side accumulation for CPU-offloaded FSDP gradients.

FSDP owns the canonical gradient object and its host allocation. On the
second and later microbatch, this module only changes where the addition is
performed: a bounded scratch slice is filled from the pinned host gradient,
updated with the NPU reduce-scatter result, and copied back to that same host
slice. On the first microbatch, eligible pinned gradient destinations are
collected into one batched D2H dispatch. DTensor metadata remains unchanged.

Patching strategy
-----------------
Instead of rewriting upstream source text, four thin wrappers replace the
upstream entry points and *delegate to the untouched originals* whenever CPU
offload is disabled or not applicable, so non-offload training runs pristine
upstream code:

* ``FSDPParamGroup.unshard`` / ``FSDPParamGroup.wait_for_unshard``: singleton
  (world-size 1) groups whose parameters are CPU-offloaded prefetch their
  parameters to the NPU through the all-gather copy-in stream, replacing
  upstream's synchronous copy in ``wait_for_unshard``.
* ``foreach_reduce``: reduced shards that must be accumulated into a
  CPU-canonical gradient are added on the NPU (see ``accumulate_cpu_grads`` /
  ``accumulate_cpu_grad``) instead of through upstream's blocking D2H copy
  plus host add. The eligible first-microbatch pinned destinations in a
  reduce-scatter group are also collected into batched ``torch._foreach_copy_``
  D2H dispatches; ineligible destinations keep the per-parameter path.
* ``foreach_all_gather``: CPU-offloaded groups (any world size) stage their
  parameters in direct-copy and storage-to-compute-cast subsets via
  ``_batched_h2d``, bypassing per-parameter ``.to(device)`` inside
  ``FSDPParam.all_gather_inputs`` and the D2D second hop through
  ``all_gather_copy_in``.

This module is the sole owner of the ``foreach_all_gather`` monkey-patch
(activated explicitly via ``install()`` when ``CpuOffload*OptimizersContainer``
is constructed and gated by ``register_cpu_offload_hooks()`` /
``unregister_cpu_offload_hooks()``). Each wrapper carries a marker attribute so
installation is idempotent and keeps ``__wrapped__`` pointing at the original.
Core upstream signatures fail loudly at install time; the optional
``foreach_all_gather`` optimization warns and skips installation on mismatch.
"""

from __future__ import annotations

import functools
import logging
import os
import weakref
from dataclasses import dataclass
from inspect import signature
from itertools import chain
from typing import Any

import torch
import torch.distributed as dist
import torch_npu
from torch import Tensor
from torch.distributed.fsdp._fully_shard import _fsdp_collectives as _collectives
from torch.distributed.fsdp._fully_shard import _fsdp_param_group as _param_group
from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
    AllGatherResult,
    _div_if_needed,
    _get_all_gather_input_metadatas,
    _get_device_handle,
    _get_gradient_divide_factors,
    _get_param_all_gather_inputs,
    foreach_all_gather_copy_out,
    foreach_reduce_scatter_copy_in,
)
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    FSDPMeshInfo,
    TrainingState,
    _disable_functorch_if_active,
    _get_dim0_padded_size,
    _to_dtype_if_needed,
)
from torch.distributed.fsdp._fully_shard._fsdp_param import ShardedState
from torch.distributed.tensor import DTensor
from torch.profiler import record_function

from torchtitan_npu.extensions.cpu_offload.runtime import local_tensor
from torchtitan_npu.patches.torch.distributed.fsdp import (
    clear_staged_all_gather_inputs,
    stage_cpu_offload_all_gather_inputs,
)
from torchtitan_npu.patches.torch.distributed.fsdp import foreach_reduce as foreach_reduce_owner

_PATCH_MARKER = "_torchtitan_npu_fsdp_grad_accum_v1"
_CHUNK_BYTES = 64 * 1024 * 1024  # NPU bounce-buffer granularity for grad accumulation
_BATCH_ACCUM_CHUNK_BYTES = 256 * 1024 * 1024  # Batch slab granularity for accumulate_cpu_grads
_PREFETCH_MARKER = "_torchtitan_npu_cpu_offload_prefetch_v2"

_LOGGER = logging.getLogger(__name__)
_BATCHED_COPY_IN_LOGGED: bool = False
_CPU_OFFLOAD_ENABLED = False


@dataclass(slots=True)
class _AccumSlot:
    buffer: Tensor
    release: Any | None = None


class _AccumPipeline:
    """Bounded H2D/compute/D2H pipeline for one NPU device."""

    def __init__(self, device: torch.device) -> None:
        self.device = torch.device(device)  # pyrefly: ignore [read-only]
        rank = os.environ.get("RANK", "0")
        from torchtitan_npu.extensions.cpu_offload.staging import CpuStaging

        self.staging = CpuStaging(self.device, owner=f"grad-accum-rank{rank}")
        self.compute_stream = torch_npu.npu.Stream(device=self.device)
        self.d2h_stream = torch_npu.npu.Stream(device=self.device)
        self._slots: dict[tuple[torch.dtype, int], tuple[_AccumSlot, _AccumSlot]] = {}
        self._next_slot: dict[tuple[torch.dtype, int], int] = {}
        self._batch_slots: dict[torch.dtype, list[_AccumSlot]] = {}
        self._batch_next: dict[torch.dtype, int] = {}

    def batch_slot(self, dtype: torch.dtype, numel: int) -> _AccumSlot:
        """Keep two grow-only slabs per dtype, not one allocation per parameter."""
        slots = self._batch_slots.setdefault(dtype, [])
        index = self._batch_next.get(dtype, 0)
        self._batch_next[dtype] = (index + 1) % 2
        if index == len(slots):
            with torch_npu.npu.stream(self.staging.stream):
                slots.append(_AccumSlot(torch.empty(numel, dtype=dtype, device=self.device)))
        slot = slots[index]
        if slot.release is not None:
            slot.release.wait_on(self.staging.stream)
        if slot.buffer.numel() < numel:
            # All side streams have recorded their use before a slab is retired.
            with torch_npu.npu.stream(self.staging.stream):
                slot.buffer = torch.empty(numel, dtype=dtype, device=self.device)
        return slot

    def slots(
        self, dtype: torch.dtype, chunk_numel: int
    ) -> tuple[tuple[_AccumSlot, _AccumSlot], tuple[torch.dtype, int]]:
        key = (dtype, chunk_numel)
        slots = self._slots.get(key)
        if slots is None:
            slots = (
                _AccumSlot(torch.empty(chunk_numel, dtype=dtype, device=self.device)),
                _AccumSlot(torch.empty(chunk_numel, dtype=dtype, device=self.device)),
            )
            self._slots[key] = slots
        return slots, key

    def next_slot(self, key: tuple[torch.dtype, int]) -> int:
        index = self._next_slot.get(key, 0)
        self._next_slot[key] = index + 1
        return index

    def close(self) -> None:
        first_error: Exception | None = None
        try:
            for slots in (*self._slots.values(), *self._batch_slots.values()):
                for slot in slots:
                    if slot.release is not None:
                        try:
                            slot.release.wait()
                        except Exception as exc:
                            if first_error is None:
                                first_error = exc
        finally:
            try:
                self.staging.close()
            finally:
                self._slots.clear()
                self._next_slot.clear()
                self._batch_slots.clear()
                self._batch_next.clear()
        if first_error is not None:
            raise first_error


_PIPELINES_BY_DEVICE: dict[torch.device, _AccumPipeline] = {}


def register_cpu_offload_hooks() -> None:
    """Enable the CPU-offload FSDP hooks owned by this module."""
    global _CPU_OFFLOAD_ENABLED
    _CPU_OFFLOAD_ENABLED = True


def unregister_cpu_offload_hooks() -> None:
    """Disable the CPU-offload FSDP hooks (symmetric to register).

    The wrappers stay installed; they delegate to the untouched upstream
    functions while disabled.
    """
    global _CPU_OFFLOAD_ENABLED
    _CPU_OFFLOAD_ENABLED = False


def _cpu_offload_enabled() -> bool:
    return _CPU_OFFLOAD_ENABLED


def _pipeline_for(device: torch.device) -> _AccumPipeline:
    pipeline = _PIPELINES_BY_DEVICE.get(device)
    if pipeline is None:
        pipeline = _AccumPipeline(device)
        _PIPELINES_BY_DEVICE[device] = pipeline
    return pipeline


@torch.no_grad()
def accumulate_cpu_grads(
    entries: list[tuple[Any, Tensor]],
    compute_device: torch.device,
    *,
    stream: Any,
) -> None:
    """Batch one reduce group's pinned H2D, NPU addition and D2H per dtype."""
    if not entries:
        return
    pipeline = _pipeline_for(compute_device)
    h2d_stream = pipeline.staging.stream
    compute = pipeline.compute_stream
    d2h_stream = pipeline.d2h_stream
    groups: dict[torch.dtype, list[tuple[Any, Tensor, Tensor]]] = {}
    waited_events: set[int] = set()
    for param, incoming in entries:
        grad = getattr(getattr(param, "sharded_param", None), "grad", None)
        if grad is None:
            raise RuntimeError("FSDP gradient accumulation requires an existing canonical CPU gradient")
        canonical = local_tensor(grad)
        if not _is_pinned(canonical):
            accumulate_cpu_grad(param, incoming, compute_device, stream=stream)
            continue
        if (
            canonical.device.type != "cpu"
            or incoming.device != torch.device(compute_device)
            or canonical.dtype != incoming.dtype
            or canonical.numel() != incoming.numel()
            or not canonical.is_contiguous()
            or not incoming.is_contiguous()
        ):
            raise RuntimeError("batched FSDP gradient accumulation requires matching contiguous CPU/NPU shards")
        if not canonical.numel():
            continue
        previous = getattr(param, "grad_offload_event", None)
        if previous is not None and id(previous) not in waited_events:
            h2d_stream.wait_event(previous)
            waited_events.add(id(previous))
        groups.setdefault(canonical.dtype, []).append((param, canonical, incoming))
    if not groups:
        return
    ready = torch_npu.npu.Event()
    ready.record(stream)
    compute.wait_event(ready)
    for dtype, group in groups.items():
        chunk_numel = max(1, _BATCH_ACCUM_CHUNK_BYTES // group[0][1].element_size())
        canonical_views: list[Tensor] = []
        incoming_views: list[Tensor] = []
        params: list[Any] = []
        total = 0

        def submit_chunk(batch_dtype: torch.dtype = dtype) -> None:
            nonlocal canonical_views, incoming_views, params, total
            if not canonical_views:
                return
            slot = pipeline.batch_slot(batch_dtype, total)
            work = list(slot.buffer[:total].split([tensor.numel() for tensor in canonical_views]))
            h2d = pipeline.staging.submit_h2d_batch(
                canonical_views,
                work,
                stream=h2d_stream,
                track=False,
                assume_pinned=True,
            )
            h2d.wait_on(compute)
            with torch_npu.npu.stream(compute):
                torch._foreach_add_(work, incoming_views)
                slot.buffer.record_stream(compute)
                for grad in incoming_views:
                    grad.record_stream(compute)
            done = pipeline.staging.submit_d2h_batch(
                work,
                canonical_views,
                producer_stream=compute,
                stream=d2h_stream,
                track=False,
                assume_pinned=True,
            )
            slot.release = done
            for param in params:
                param.grad_offload_event = done.event
            canonical_views = []
            incoming_views = []
            params = []
            total = 0

        for param, cpu, grad in group:
            cpu_flat = cpu.view(-1)
            grad_flat = grad.view(-1)
            offset = 0
            while offset < cpu_flat.numel():
                count = min(cpu_flat.numel() - offset, chunk_numel - total)
                end = offset + count
                canonical_views.append(cpu_flat[offset:end])
                incoming_views.append(grad_flat[offset:end])
                params.append(param)
                total += count
                offset = end
                if total == chunk_numel:
                    submit_chunk()
        submit_chunk()


@torch.no_grad()
def accumulate_cpu_grad(
    fsdp_param: Any,
    incoming: Tensor,
    compute_device: torch.device,
    *,
    stream: Any,
    synchronous: bool = False,
) -> None:
    """Accumulate one reduced shard in CPU canonical storage via NPU.

    incoming is already the post-reduce dtype and is a view of FSDP's
    reduce-scatter output. The operation is stream ordered: the scratch
    slice is reused only after its queued D2H copy on the same stream.
    """
    grad = getattr(getattr(fsdp_param, "sharded_param", None), "grad", None)
    if grad is None:
        raise RuntimeError("FSDP gradient accumulation requires an existing canonical CPU gradient")
    canonical = local_tensor(grad)
    compute = torch.device(compute_device)
    if canonical.device.type != "cpu":
        raise RuntimeError(f"FSDP gradient accumulation requires CPU canonical storage, got {canonical.device}")
    if incoming.device != compute:
        raise RuntimeError(f"FSDP gradient accumulation input is on {incoming.device}, expected {compute}")
    if incoming.numel() != canonical.numel():
        raise RuntimeError(
            "FSDP gradient accumulation shape mismatch: "
            f"incoming={tuple(incoming.shape)} canonical={tuple(canonical.shape)}"
        )
    if incoming.dtype != canonical.dtype:
        raise RuntimeError(
            f"FSDP gradient accumulation dtype mismatch: incoming={incoming.dtype} canonical={canonical.dtype}"
        )
    if incoming.numel() == 0:
        return
    if not canonical.is_contiguous() or not incoming.is_contiguous():
        raise RuntimeError("FSDP NPU gradient accumulation requires contiguous canonical and reduced shards")

    canonical_flat = canonical.view(-1)
    incoming_flat = incoming.view(-1)
    chunk_numel = max(1, _CHUNK_BYTES // canonical.element_size())
    previous_offload = getattr(fsdp_param, "grad_offload_event", None)
    if synchronous or not canonical.is_pinned():
        if previous_offload is not None:
            previous_offload.synchronize()
        with torch_npu.npu.stream(stream):
            canonical.add_(incoming.to(device="cpu"))
        return

    pipeline = _pipeline_for(compute)
    transfer_stream = pipeline.staging.stream
    if previous_offload is not None:
        # A second microbatch can enter before FSDP's finalization fence.  The
        # H2D must observe the first microbatch's D2H before reading the same
        # canonical slice.
        transfer_stream.wait_event(previous_offload)
    slots, slot_key = pipeline.slots(
        canonical.dtype,
        min(chunk_numel, canonical.numel()),
    )
    producer_ready = torch_npu.npu.Event()
    producer_ready.record(stream)
    pipeline.compute_stream.wait_event(producer_ready)
    incoming_flat.record_stream(pipeline.compute_stream)
    last_complete = None
    for offset in range(0, canonical.numel(), chunk_numel):
        count = min(chunk_numel, canonical.numel() - offset)
        slot = slots[pipeline.next_slot(slot_key) % 2]
        destination = canonical_flat[offset : offset + count]
        source = incoming_flat[offset : offset + count]
        work = slot.buffer[:count]
        with torch_npu.npu.stream(transfer_stream):
            if slot.release is not None:
                transfer_stream.wait_event(slot.release.event)
        h2d = pipeline.staging.submit_h2d(
            destination,
            work,
            stream=transfer_stream,
            track=False,
        )
        h2d.wait_on(pipeline.compute_stream)
        with torch_npu.npu.stream(pipeline.compute_stream):
            work.add_(source)
        d2h = pipeline.staging.submit_d2h(
            work,
            destination,
            producer_stream=pipeline.compute_stream,
            stream=transfer_stream,
            track=False,
        )
        slot.release = d2h
        last_complete = d2h
    if last_complete is None:
        raise AssertionError("gradient accumulation did not enqueue a copy")
    fsdp_param.grad_offload_event = last_complete.event


def clear() -> None:
    """Release process-local staging resources at shutdown or test teardown."""
    global _BATCHED_COPY_IN_LOGGED, _DECLINE_LOGGED
    for pipeline in _PIPELINES_BY_DEVICE.values():
        pipeline.close()
    _PIPELINES_BY_DEVICE.clear()
    _CAST_SCRATCH.clear()
    _PINNED_CACHE.clear()
    _BATCHED_COPY_IN_LOGGED = False
    _DECLINE_LOGGED = 0


# ---------------------------------------------------------------------------
# Prefetch for singleton, CPU-offloaded parameter groups
# ---------------------------------------------------------------------------


def _is_single_rank_cpu_offload(group: Any) -> bool:
    if not _cpu_offload_enabled():
        return False
    if not isinstance(group.mesh_info, FSDPMeshInfo):
        return False
    return bool(
        group._all_gather_process_group.size() == 1
        and group.fsdp_params
        and all(fsdp_param.offload_to_cpu for fsdp_param in group.fsdp_params)
    )


def _uses_cpu_param_offload(fsdp_params: list[Any], device: torch.device) -> bool:
    """Whether this all-gather stages CPU-canonical (offloaded) parameters."""
    return (
        _cpu_offload_enabled()
        and device.type == "npu"
        and bool(fsdp_params)
        and all(fsdp_param.offload_to_cpu for fsdp_param in fsdp_params)
    )


# NPU-side scratch for storage→compute dtype conversions, per device and stream:
# grow-only byte buffer whose aligned views hold cast sources and, for raw
# mixed-dtype outputs, converted values before byte packing. FSDP may select
# either its prefetch stream or the current stream for explicit unshard.
# Separate buffers prevent cross-stream overwrite; FIFO ordering protects
# reuse within a stream. Stream equality/hash identify the underlying stream,
# including distinct Python wrappers for the same stream. Freed in ``clear()``.
_CAST_SCRATCH: dict[tuple[torch.device, Any], torch.Tensor] = {}


def _stream_cache_key(stream: Any) -> Any:
    """Use the native stream handle when present to avoid pinning Stream wrappers."""
    return getattr(stream, "npu_stream", stream)


def _aligned_scratch_layout(
    sizes: list[tuple[int, torch.dtype]],
) -> tuple[list[tuple[int, int, torch.dtype]], int]:
    """Return aligned ``(offset, nbytes, dtype)`` entries and total bytes."""
    layout: list[tuple[int, int, torch.dtype]] = []
    offset = 0
    for numel, dtype in sizes:
        alignment = dtype.itemsize
        offset = (offset + alignment - 1) // alignment * alignment
        nbytes = numel * alignment
        layout.append((offset, nbytes, dtype))
        offset += nbytes
    return layout, offset


def _cast_scratch_views(
    device: torch.device,
    sizes: list[tuple[int, torch.dtype]],
    copy_in_stream: Any,
) -> list[torch.Tensor]:
    """Carve aligned typed views in scratch owned by this device and stream."""
    key = (device, _stream_cache_key(copy_in_stream))
    layout, size_bytes = _aligned_scratch_layout(sizes)
    buffer = _CAST_SCRATCH.get(key)
    if buffer is None or buffer.numel() < size_bytes:
        if device.type != "cpu":
            device_handle = _get_device_handle(device.type)
            if device_handle is None:
                raise RuntimeError(f"no device module is registered for {device.type}")
            with device_handle.stream(copy_in_stream):
                buffer = torch.empty(max(size_bytes, 1), dtype=torch.uint8, device=device)
        else:
            buffer = torch.empty(max(size_bytes, 1), dtype=torch.uint8, device=device)
        _CAST_SCRATCH[key] = buffer
    if layout and sum(nbytes for _, nbytes, _ in layout) == size_bytes:
        chunks = torch.split_with_sizes(buffer.narrow(0, 0, size_bytes), [nbytes for _, nbytes, _ in layout])
        return [chunk.view(dtype) for chunk, (_, _, dtype) in zip(chunks, layout, strict=True)]
    return [buffer.narrow(0, offset, nbytes).view(dtype) for offset, nbytes, dtype in layout]


def _foreach_copy_by_dtype(
    dsts: list[torch.Tensor],
    srcs: list[torch.Tensor],
    *,
    non_blocking: bool = False,
) -> None:
    """Group foreach copies by ``(src.dtype, dst.dtype)`` for NPU compatibility."""
    if not dsts:
        return
    groups: dict[tuple[torch.dtype, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    for dst, src in zip(dsts, srcs, strict=True):
        group = groups.setdefault((src.dtype, dst.dtype), ([], []))
        group[0].append(dst)
        group[1].append(src)
    for group_dsts, group_srcs in groups.values():
        torch._foreach_copy_(group_dsts, group_srcs, non_blocking)


def _batched_h2d(
    sources: list[torch.Tensor],
    destination: torch.Tensor,
    split_sizes: list[int],
    destination_dtypes: list[torch.dtype],
    *,
    copy_in_stream: Any,
) -> None:
    """Stage CPU→NPU copy-in directly into the communication buffer or scratch.

    * Direct async H2D (``copy_(..., non_blocking=True)``) writes same-dtype
      parameters directly into ``destination`` and cast parameters into aligned
      per-``(device, stream)`` NPU scratch, bypassing upstream per-parameter
      ``.to(device)`` temporaries, the ``all_gather_copy_in`` D2D second hop,
      and CANN 'aclrtMemcpyBatchAsync' fixed-latency overhead (~1.1 ms/call).
    * Storage→compute dtype casts run on-device via ``_foreach_copy_by_dtype``
      (one ``torch._foreach_copy_`` per distinct ``(src.dtype, dst.dtype)``
      group). For raw ``uint8`` mixed-dtype buffers, pointer-aligned slices
      cast directly into ``destination``; only unaligned slices convert into
      aligned output scratch followed by one ``uint8`` D2D byte-pack foreach.
    * Zero-numel pairs carry no data and are skipped.
    """
    direct_dsts: list[torch.Tensor] = []
    direct_srcs: list[torch.Tensor] = []
    aligned_cast_dsts: list[torch.Tensor] = []
    aligned_cast_srcs: list[torch.Tensor] = []
    unaligned_cast_byte_dsts: list[torch.Tensor] = []
    unaligned_cast_dtypes: list[torch.dtype] = []
    unaligned_cast_srcs: list[torch.Tensor] = []
    if destination.dtype == torch.uint8:
        size_dtype_pairs = zip(split_sizes, destination_dtypes, strict=True)
        byte_sizes = [numel * dst_dtype.itemsize for numel, dst_dtype in size_dtype_pairs]
        destinations = torch.split_with_sizes(destination, byte_sizes)
        base_ptr = destination.data_ptr()
        offset = 0
        for byte_range, src, nbytes, dst_dtype in zip(
            destinations, sources, byte_sizes, destination_dtypes, strict=True
        ):
            cur_offset = offset
            offset += nbytes
            if src.numel() == 0:
                continue
            if src.dtype == dst_dtype:
                direct_dsts.append(byte_range)
                direct_srcs.append(src if src.dtype == torch.uint8 else src.view(torch.uint8))
            elif (base_ptr + cur_offset) % dst_dtype.itemsize == 0:
                aligned_cast_dsts.append(byte_range.view(dst_dtype))
                aligned_cast_srcs.append(src)
            else:
                unaligned_cast_byte_dsts.append(byte_range)
                unaligned_cast_dtypes.append(dst_dtype)
                unaligned_cast_srcs.append(src)
    else:
        destinations = torch.split_with_sizes(destination, split_sizes)
        for dst, src in zip(destinations, sources, strict=True):
            if src.numel() == 0:
                continue
            if src.dtype == dst.dtype:
                direct_dsts.append(dst)
                direct_srcs.append(src)
            else:
                aligned_cast_dsts.append(dst)
                aligned_cast_srcs.append(src)
    cast_srcs = aligned_cast_srcs + unaligned_cast_srcs
    if cast_srcs:
        source_sizes = [(src.numel(), src.dtype) for src in cast_srcs]
        unaligned_pairs = zip(unaligned_cast_srcs, unaligned_cast_dtypes, strict=True)
        output_sizes = [(src.numel(), dtype) for src, dtype in unaligned_pairs]
        scratch = _cast_scratch_views(destination.device, source_sizes + output_sizes, copy_in_stream)
        aligned_count = len(aligned_cast_srcs)
        total_cast = len(cast_srcs)
        source_scratch = scratch[:total_cast]
        for dst, src in zip(source_scratch, cast_srcs, strict=True):
            dst.copy_(src, non_blocking=True)
        if aligned_cast_dsts:
            _foreach_copy_by_dtype(aligned_cast_dsts, source_scratch[:aligned_count])
        if unaligned_cast_byte_dsts:
            output_scratch = scratch[total_cast:]
            _foreach_copy_by_dtype(output_scratch, source_scratch[aligned_count:])
            torch._foreach_copy_(
                unaligned_cast_byte_dsts,
                [tensor.view(torch.uint8) for tensor in output_scratch],
            )
    for dst, src in zip(direct_dsts, direct_srcs, strict=True):
        dst.copy_(src, non_blocking=True)
    global _BATCHED_COPY_IN_LOGGED
    if not _BATCHED_COPY_IN_LOGGED:
        _BATCHED_COPY_IN_LOGGED = True
        _LOGGER.info(
            "CPU-offload batched copy-in active (first group: %d direct + %d "
            "cast params; direct H2D when present, cast H2D + device-side "
            "cast when present%s)",
            len(direct_dsts),
            len(cast_srcs),
            " + byte-pack" if unaligned_cast_byte_dsts else "",
        )


def _batched_d2h(sources: list[torch.Tensor], destinations: list[torch.Tensor]) -> None:
    """Batched NPU→CPU swap via ``torch._foreach_copy_`` per dtype.

    Sources and destinations are dtype-matched; zero-numel pairs carry no data
    and are dropped (zero-length entries fail the batched-DMA parameter check).
    Grouping by dtype preserves a single dispatch for uniform groups while
    staying safe when Torch 2.15 mixes ``sharded_grad_dtype`` in one group.

    This fast path requires backend support for mixed CPU/NPU foreach lists.
    Backend errors propagate; no per-pair ``copy_`` fallback is attempted.
    """
    groups: dict[torch.dtype, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    for destination, source in zip(destinations, sources, strict=True):
        if source.numel() <= 0:
            continue
        dsts, srcs = groups.setdefault(source.dtype, ([], []))
        dsts.append(destination)
        srcs.append(source)
    for dsts, srcs in groups.values():
        if len(dsts) <= 2:
            for dst, src in zip(dsts, srcs, strict=True):
                dst.copy_(src, non_blocking=True)
        else:
            torch._foreach_copy_(dsts, srcs, True)


@dataclass(slots=True)
class _AllGatherCopyInPlan:
    """Shared dtype and buffer-layout contract for batched all-gather copy-in."""

    sources: list[torch.Tensor]
    param_dtypes: list[list[torch.dtype]]
    param_numels: list[list[int]]
    destination_dtypes: list[torch.dtype]
    element_numels: list[int]
    buffer_dtype: torch.dtype
    input_split_sizes: list[int]
    local_numel: int


def _build_all_gather_copy_in_plan(
    sources: list[torch.Tensor],
    param_dtypes: list[list[torch.dtype]],
    param_numels: list[list[int]],
) -> _AllGatherCopyInPlan:
    """Build the shared dtype and byte-layout plan for batched copy-in.

    Uniform destination dtypes use element-count split sizes. Mixed
    destination dtypes use a raw ``uint8`` communication buffer and byte-count
    split sizes, matching the upstream all-gather copy-out contract.
    """
    destination_dtypes = list(chain.from_iterable(param_dtypes))
    element_numels = list(chain.from_iterable(param_numels))
    if not (len(sources) == len(destination_dtypes) == len(element_numels)):
        raise AssertionError(
            "CPU-offload all-gather metadata must describe one destination "
            f"per source: sources={len(sources)}, dtypes={len(destination_dtypes)}, "
            f"numels={len(element_numels)}"
        )
    if len(set(destination_dtypes)) == 1:
        buffer_dtype = destination_dtypes[0]
        input_split_sizes = element_numels
    else:
        buffer_dtype = torch.uint8
        input_split_sizes = [
            numel * destination_dtype.itemsize
            for numel, destination_dtype in zip(element_numels, destination_dtypes, strict=True)
        ]
    return _AllGatherCopyInPlan(
        sources=sources,
        param_dtypes=param_dtypes,
        param_numels=param_numels,
        destination_dtypes=destination_dtypes,
        element_numels=element_numels,
        buffer_dtype=buffer_dtype,
        input_split_sizes=input_split_sizes,
        local_numel=sum(input_split_sizes),
    )


# Log the first few collector declines so a training run directly shows
# which groups keep the upstream per-parameter path and why.
_DECLINE_LOG_LIMIT = 8
_DECLINE_LOGGED: int = 0


def _decline(fsdp_params: list[Any], index: int, reason: str) -> None:
    global _DECLINE_LOGGED
    if _DECLINE_LOGGED >= _DECLINE_LOG_LIMIT:
        return
    _DECLINE_LOGGED += 1
    param = fsdp_params[index] if 0 <= index < len(fsdp_params) else None
    fqn = getattr(param, "_param_fqn", None) or "?"
    _LOGGER.info(
        "CPU-offload batched copy-in declined for group with %d params "
        "(param #%d %r): %s — keeping upstream per-parameter path",
        len(fsdp_params),
        index,
        fqn,
        reason,
    )


_PINNED_CACHE: dict[int, tuple[weakref.ref[torch.Tensor], bool]] = {}


def _evict_pinned_cache(key: int, ref: weakref.ref[torch.Tensor]) -> None:
    entry = _PINNED_CACHE.get(key)
    if entry is not None and entry[0] is ref:
        _PINNED_CACHE.pop(key, None)


def _is_pinned(tensor: torch.Tensor) -> bool:
    key = id(tensor)
    entry = _PINNED_CACHE.get(key)
    if entry is not None and entry[0]() is tensor:
        return entry[1]
    pinned = bool(tensor.is_pinned())
    ref = weakref.ref(tensor)
    _PINNED_CACHE[key] = (ref, pinned)
    weakref.finalize(tensor, _evict_pinned_cache, key, ref)
    return pinned


def _collect_cpu_ag_inputs(
    fsdp_params: list[Any],
) -> _AllGatherCopyInPlan | None:
    """Collect CPU-canonical all-gather inputs directly, bypassing the
    per-parameter ``.to(device)`` H2D staging inside ``FSDPParam.all_gather_inputs``.

    Upstream stages every offloaded parameter with an individual
    ``.to(device)`` (one host dispatch and one NPU temporary per parameter)
    and then copies the staged tensors into the communication buffer with a
    second D2D foreach hop. Callers that can use the returned sources issue
    batched direct H2D copies into the communication buffer and, when casts
    are needed, batched H2D copies through NPU scratch followed by D2D casts
    (see ``_batched_h2d``).

    Returns a shared copy-in plan with the destination (compute) dtype and
    split-size contract used by both singleton and multi-rank paths, or
    ``None`` when the group must keep the upstream path (mixed offload,
    unsupported pre-all-gather extensions, non-SHARDED states, or unavailable
    CPU storage). A wrapper may opt into the singleton path only when its
    ``fsdp_singleton_payload_is_empty(mesh)`` capability declares the full
    bidirectional contract: at size 1 ``fsdp_pre_all_gather`` returns an
    empty payload and empty metadata, while ``fsdp_post_all_gather`` accepts
    the complete source shard in that payload with explicit singleton-batch
    metadata (``{"_singleton_batch_full_weight": True}``) and
    ``all_gather_input_sizes=[padded_sharded_param_size]``. That path keeps
    the master dtype instead of casting to ``param_dtype``.
    Mixed destination dtypes use the plan's raw-byte buffer layout.
    """
    sources: list[torch.Tensor] = []
    dtypes: list[list[torch.dtype]] = []
    numels: list[list[int]] = []
    extension_updates: list[tuple[Any, torch.Size]] = []
    for index, fsdp_param in enumerate(fsdp_params):
        if not fsdp_param.offload_to_cpu:
            return _decline(fsdp_params, index, "param not offloaded")
        local_tensor = getattr(fsdp_param, "_sharded_local_tensor", None)
        singleton_empty_payload = False
        if local_tensor is not None and hasattr(local_tensor, "fsdp_pre_all_gather"):
            singleton_payload_is_empty = getattr(local_tensor, "fsdp_singleton_payload_is_empty", None)
            # Match upstream FSDPParam.all_gather_inputs, which passes the 1D
            # shard submesh to fsdp_pre_all_gather. mesh_info.mesh is the full
            # (possibly 2D HSDP) mesh and would reject dp_shard/efsdp == 1.
            mesh = getattr(fsdp_param, "shard_mesh_from_root", None)
            if mesh is None:
                mesh_info = getattr(fsdp_param, "mesh_info", None)
                mesh = getattr(mesh_info, "mesh", None)
            if not callable(singleton_payload_is_empty) or mesh is None or not singleton_payload_is_empty(mesh):
                return _decline(fsdp_params, index, "pre-all-gather extension")
            extensions_data = getattr(fsdp_param, "_extensions_data", None)
            if extensions_data is None or not all(
                hasattr(extensions_data, name) for name in ("all_gather_metadata", "all_gather_input_sizes")
            ):
                return _decline(fsdp_params, index, "all-gather extension metadata unavailable")
            singleton_empty_payload = True
            extension_updates.append((extensions_data, fsdp_param.padded_sharded_param_size))
        if fsdp_param.sharded_state != ShardedState.SHARDED:
            # SHARDED_POST_FORWARD data is device-resident (no H2D to save);
            # other states have no all-gather inputs to stage.
            return _decline(fsdp_params, index, f"sharded_state={fsdp_param.sharded_state}")
        source = getattr(fsdp_param, "_sharded_param_data", None)
        if source is None or source.device.type != "cpu":
            return _decline(fsdp_params, index, "sharded param data not on CPU")
        if type(source) is not torch.Tensor and not singleton_empty_payload:
            # A pre-all-gather wrapper that declares the singleton empty-payload
            # contract opts into the batched path (e.g. BlockMXTrainingWeightWrapperTensor).
            # Arbitrary tensor subclasses still keep the upstream path.
            return _decline(fsdp_params, index, f"unsupported tensor subclass {type(source).__name__}")
        if not source.is_contiguous():
            return _decline(fsdp_params, index, "sharded param data not contiguous")
        if not _is_pinned(source):
            return _decline(fsdp_params, index, "sharded param data not pinned")
        if singleton_empty_payload:
            destination_dtype = source.dtype
        else:
            destination_dtype = fsdp_param.param_dtype
            if destination_dtype is None:
                destination_dtype = source.dtype
        sources.append(source.view(-1))
        dtypes.append([destination_dtype])
        numels.append([source.numel()])
    if not sources:
        return _decline(fsdp_params, 0, "empty group")
    # Mixed destination dtypes are fine: callers mirror upstream's uint8 byte
    # path (e.g. non-floating-point parameters whose ``param_dtype`` FSDP
    # clamps to ``None`` ride as raw bytes alongside the cast pairs).
    plan = _build_all_gather_copy_in_plan(sources, dtypes, numels)
    # The batch path bypasses FSDPParam.all_gather_inputs, which normally
    # records both values consumed by _unflatten_all_gather_outputs and
    # fsdp_post_all_gather. Commit them only after the whole group is accepted.
    for extensions_data, padded_size in extension_updates:
        extensions_data.all_gather_metadata = {"_singleton_batch_full_weight": True}
        extensions_data.all_gather_input_sizes = [padded_size]
    return plan


def _allocate_and_stage_all_gather_input(
    plan: _AllGatherCopyInPlan,
    all_gather_comm: Any,
    device: torch.device,
    *,
    world_size: int,
    rank: int,
    copy_in_stream: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate the all-gather output and stage this rank's planned input."""
    if world_size < 1 or not 0 <= rank < world_size:
        raise AssertionError(f"invalid all-gather rank layout: world_size={world_size}, rank={rank}")
    output = all_gather_comm.allocate(
        (plan.local_numel * world_size,),
        dtype=plan.buffer_dtype,
        device=device,
    )
    local_input = output.narrow(
        0,
        plan.local_numel * rank,
        plan.local_numel,
    )
    _batched_h2d(
        plan.sources,
        local_input,
        plan.element_numels,
        plan.destination_dtypes,
        copy_in_stream=copy_in_stream,
    )
    return output, local_input


@torch.no_grad()
def _copy_only_all_gather(
    fsdp_params: list[Any],
    group: Any,
    async_op: bool,
    all_gather_copy_in_stream: Any,
    all_gather_stream: Any,
    device: torch.device,
    all_gather_comm: Any,
) -> Any:
    """Stage singleton CPU-offloaded parameters without issuing a collective.

    Copy-in section derived from PyTorch ``_fsdp_collectives.foreach_all_gather``
    (BSD 3-Clause, Copyright (c) Facebook, Inc. and its affiliates). Accepted
    CPU-offloaded groups stage inputs via ``_batched_h2d`` (see its docstring
    for direct/cast grouping and raw-byte packing); declined groups fall back
    to the upstream-derived per-parameter path unchanged.
    """
    del async_op, all_gather_stream
    if group.size() != 1:
        raise RuntimeError("copy-only all-gather requires a singleton process group")

    device_handle = _get_device_handle(device.type)
    if device_handle is None:
        raise RuntimeError(f"no device module is registered for {device.type}")
    with device_handle.stream(all_gather_copy_in_stream):
        plan = _collect_cpu_ag_inputs(fsdp_params) if _uses_cpu_param_offload(fsdp_params, device) else None
        if plan is not None:
            output, _ = _allocate_and_stage_all_gather_input(
                plan,
                all_gather_comm,
                device,
                world_size=1,
                rank=0,
                copy_in_stream=all_gather_copy_in_stream,
            )
            input_dtypes = plan.param_dtypes
            input_numels = plan.param_numels
            input_split_sizes = plan.input_split_sizes
        else:
            param_inputs = _get_param_all_gather_inputs(fsdp_params)
            input_dtypes, input_numels, dtype = _get_all_gather_input_metadatas(param_inputs)
            if dtype == torch.uint8:
                inputs = [tensor.view(torch.uint8) for tensor in chain.from_iterable(param_inputs)]
            else:
                inputs = [*chain.from_iterable(param_inputs)]
            input_split_sizes = [tensor.numel() for tensor in inputs]
            input_numel = sum(input_split_sizes)
            output = all_gather_comm.allocate((input_numel,), dtype=dtype, device=device)
            _, output = torch.ops.fsdp.all_gather_copy_in(
                inputs,
                output,
                input_split_sizes,
                input_numel,
                0,
            )
        ready_event = all_gather_copy_in_stream.record_event()

    return AllGatherResult(
        output,
        ready_event,
        None,
        input_dtypes,
        input_numels,
        input_split_sizes,
    )


def _is_copy_only_result(group: Any) -> bool:
    result = group._all_gather_result
    return bool(
        _is_single_rank_cpu_offload(group)
        and result is not None
        and result.all_gather_work is None
        and result.all_gather_input_split_sizes
    )


def _wait_all_gather_streams_on_event(group: Any, event: Any) -> None:
    """Wait for all-gather streams across Torch 2.14/2.15 APIs."""
    waiter = getattr(group, "wait_all_gather_streams_on_event", None)
    if waiter is None:
        waiter = getattr(group, "_wait_all_gather_streams_on_event", None)
    if waiter is not None:
        waiter(event)
        return
    group.comm_ctx.wait_all_gather_streams_on_event(event)


def _unshard_already_satisfied(group: Any) -> bool:
    """Mirror upstream ``unshard``'s early returns before its main body."""
    if group._all_gather_result is not None:  # already called, pending wait
        return True
    if group.is_unsharded:
        return True  # no-op
    return not group.unshard_in_backward and group._training_state == TrainingState.PRE_BACKWARD


# Wraps PyTorch _fsdp_param_group.FSDPParamGroup.unshard (BSD 3-Clause).
@_disable_functorch_if_active
def _patched_unshard(self: Any, async_op: bool = False) -> None:
    """Wrap ``FSDPParamGroup.unshard`` with a copy-only prefetch path.

    Upstream's singleton path stages nothing in ``unshard`` and pays a
    synchronous copy in ``wait_for_unshard``. For CPU-offloaded parameters we
    reuse the regular copy-in machinery on the all-gather copy-in stream so
    the H2D transfer overlaps with compute; every other case delegates to the
    original method.
    """
    if not _is_single_rank_cpu_offload(self) or _unshard_already_satisfied(self):
        return _ORIGINAL_UNSHARD(self, async_op)
    if self._reshard_after_forward_event is not None:
        # Resharded parameter data is allocated in the default stream and
        # used in the all-gather streams
        _wait_all_gather_streams_on_event(self, self._reshard_after_forward_event)
        self._reshard_after_forward_event = None
    with record_function(self._with_fqn("FSDP::all_gather_copy_in")):
        copy_in_stream, gather_stream = self.comm_ctx.get_all_gather_streams(async_op, self._training_state)
        self._all_gather_result = _copy_only_all_gather(
            self.fsdp_params,
            self._all_gather_process_group,
            async_op,
            copy_in_stream,
            gather_stream,
            self.device,
            self._all_gather_comm,
        )


def _wait_for_copy_only_unshard(group: Any) -> None:
    """Consume a copy-only all-gather result like the multi-rank copy-out."""
    result = group._all_gather_result
    if group._training_state == TrainingState.FORWARD and (  # implicit prefetch
        prev_all_gather_state := group.comm_ctx.all_gather_state
    ):
        _wait_all_gather_streams_on_event(group, prev_all_gather_state.event)
        group.comm_ctx.all_gather_state = None  # free the all-gather result
    with record_function(group._with_fqn("FSDP::all_gather_copy_out")):
        foreach_all_gather_copy_out(
            result,
            group.fsdp_params,
            group._all_gather_process_group,
        )
    for fsdp_param in group.fsdp_params:
        fsdp_param.init_unsharded_param()

    group._to_unsharded()
    all_gather_copy_out_event = group.device_handle.Event()
    all_gather_copy_out_event.record()
    # Upstream only defers the free for multi-rank all-gathers; copy-only
    # groups are single-rank, so always wait on the copy-out event.
    _wait_all_gather_streams_on_event(group, all_gather_copy_out_event)
    group._all_gather_result = None


# Wraps PyTorch _fsdp_param_group.FSDPParamGroup.wait_for_unshard (BSD 3-Clause).
@_disable_functorch_if_active
def _patched_wait_for_unshard(self: Any) -> None:
    """Wrap ``FSDPParamGroup.wait_for_unshard`` for copy-only results."""
    if _is_copy_only_result(self):
        _wait_for_copy_only_unshard(self)
        return None
    return _ORIGINAL_WAIT_FOR_UNSHARD(self)


# ---------------------------------------------------------------------------
# Batched copy-in for multi-rank CPU-offloaded parameter groups
# ---------------------------------------------------------------------------


# Mirrors PyTorch _fsdp_collectives.foreach_all_gather (BSD 3-Clause).
@torch.no_grad()
def _cpu_offload_foreach_all_gather(
    group: Any,
    async_op: bool,
    all_gather_copy_in_stream: Any,
    all_gather_stream: Any,
    device: torch.device,
    all_gather_comm: Any,
    *,
    plan: _AllGatherCopyInPlan,
) -> Any:
    """Mirror upstream ``foreach_all_gather`` with ``_batched_h2d`` copy-in.

    The rank-offset narrow matches upstream ``all_gather_copy_in``
    (``narrow(0, all_gather_input_numel * rank, ...)``), delegating direct/cast
    staging and raw-byte packing to ``_batched_h2d``.
    """
    world_size, rank = group.size(), group.rank()
    device_handle = _get_device_handle(device.type)
    if device_handle is None:
        raise RuntimeError(f"no device module is registered for {device.type}")
    with device_handle.stream(all_gather_copy_in_stream):
        all_gather_output, all_gather_input = _allocate_and_stage_all_gather_input(
            plan,
            all_gather_comm,
            device,
            world_size=world_size,
            rank=rank,
            copy_in_stream=all_gather_copy_in_stream,
        )
    all_gather_stream.wait_stream(all_gather_copy_in_stream)
    with device_handle.stream(all_gather_stream):
        all_gather_work = all_gather_comm(
            output_tensor=all_gather_output,
            input_tensor=all_gather_input,
            group=group,
            async_op=async_op,
        )
        all_gather_event = all_gather_stream.record_event()
        return AllGatherResult(
            all_gather_output,
            all_gather_event,
            all_gather_work,
            plan.param_dtypes,
            plan.param_numels,
            plan.input_split_sizes,
        )


def _patched_foreach_all_gather(
    fsdp_params: list[Any],
    group: Any,
    async_op: bool,
    all_gather_copy_in_stream: Any,
    all_gather_stream: Any,
    device: torch.device,
    all_gather_comm: Any,
) -> Any:
    """Wrap ``foreach_all_gather`` to batch the CPU-offload copy-in.

    Groups that are not entirely CPU-offloaded, or that the collector
    declines (extensions, non-SHARDED states, unpinned/non-contiguous/subclass
    tensors, or unavailable CPU storage), keep the untouched upstream
    implementation. Mixed destination dtypes use the collector's raw-byte path
    instead of forcing a fallback.
    """
    if _uses_cpu_param_offload(fsdp_params, device):
        plan = _collect_cpu_ag_inputs(fsdp_params)
        if plan is not None:
            return _cpu_offload_foreach_all_gather(
                group,
                async_op,
                all_gather_copy_in_stream,
                all_gather_stream,
                device,
                all_gather_comm,
                plan=plan,
            )
        device_handle = _get_device_handle(device.type)
        if device_handle is not None:
            with device_handle.stream(all_gather_copy_in_stream):
                staged = stage_cpu_offload_all_gather_inputs(fsdp_params, device)
            if staged:
                try:
                    return _ORIGINAL_FOREACH_ALL_GATHER(
                        fsdp_params,
                        group,
                        async_op,
                        all_gather_copy_in_stream,
                        all_gather_stream,
                        device,
                        all_gather_comm,
                    )
                finally:
                    clear_staged_all_gather_inputs()
    return _ORIGINAL_FOREACH_ALL_GATHER(
        fsdp_params,
        group,
        async_op,
        all_gather_copy_in_stream,
        all_gather_stream,
        device,
        all_gather_comm,
    )


# ---------------------------------------------------------------------------
# NPU accumulation of reduced shards into CPU-canonical gradients
# ---------------------------------------------------------------------------


def _uses_cpu_canonical_grads(fsdp_params: list[Any], device: torch.device) -> bool:
    """Whether this reduction feeds CPU-canonical gradients on the NPU."""
    return (
        _cpu_offload_enabled() and device.type == "npu" and any(fsdp_param.offload_to_cpu for fsdp_param in fsdp_params)
    )


# Mirrors PyTorch _fsdp_collectives.foreach_reduce (BSD 3-Clause).
def _cpu_offload_foreach_reduce(
    fsdp_params: list[Any],
    unsharded_grads: list[Tensor],
    reduce_scatter_group: Any,
    reduce_scatter_stream: torch.Stream,
    reduce_scatter_comm: Any,
    orig_dtype: torch.dtype | None,
    reduce_dtype: torch.dtype | None,
    device: torch.device,
    gradient_divide_factor: float | None,
    all_reduce_group: Any,  # not `None` iff HSDP
    all_reduce_stream: torch.Stream,
    all_reduce_grads: bool,
    partial_reduce_output: Tensor | None,  # only used for HSDP
    all_reduce_hook: Any,
    force_sum_reduction_for_comms: bool = False,
    prepare_reduce_scatter_inputs: Any = None,
) -> tuple[
    Tensor,
    Any,
    torch.Stream,
    Any,
    Tensor | None,
    Any,
    Tensor | None,
]:
    """Upstream ``foreach_reduce`` with NPU accumulation for CPU-canonical grads.

    This mirrors
    ``torch.distributed.fsdp._fully_shard._fsdp_collectives.foreach_reduce``
    with two post-reduce changes: an existing CPU-canonical gradient is
    accumulated on the NPU through :func:`accumulate_cpu_grads` /
    :func:`accumulate_cpu_grad`, and eligible first-microbatch pinned
    destinations are collected into batched D2H dispatches. The HSDP
    all-reduce, all-reduce-hook, and partial-reduction paths follow upstream.
    """
    grad_dtype = unsharded_grads[0].dtype
    reduce_dtype = reduce_dtype or grad_dtype
    (predivide_factor, postdivide_factor, reduce_scatter_op, all_reduce_op) = _get_gradient_divide_factors(
        reduce_scatter_group,
        all_reduce_group,
        reduce_dtype,
        device.type,
        gradient_divide_factor,
        force_sum_reduction_for_comms,
    )

    world_size = 1 if reduce_scatter_group is None else reduce_scatter_group.size()
    device_handle = _get_device_handle(device.type)
    if device_handle is None:
        raise RuntimeError("NPU is the only supported backend")
    current_stream = device_handle.current_stream()

    # CPU-offloaded models can carry hardcoded fp32 parameters alongside
    # bf16 mixed-precision weights, producing mixed-dtype gradients within
    # one param group. Upstream FSDP expects uniform dtype at the copy-in;
    # cast everything to the reduce dtype (fp32 under mixed-precision-reduce)
    # before entering the reduce-scatter pipeline.
    if len({grad.dtype for grad in unsharded_grads}) > 1:
        unsharded_grads = [grad.to(reduce_dtype) if grad.dtype != reduce_dtype else grad for grad in unsharded_grads]

    if prepare_reduce_scatter_inputs is not None:
        padded_unsharded_sizes = prepare_reduce_scatter_inputs(fsdp_params, unsharded_grads, world_size)
    else:
        if world_size > 1:
            for i, (fsdp_param, unsharded_grad) in enumerate(zip(fsdp_params, unsharded_grads, strict=False)):
                if (shard_dim := fsdp_param.fsdp_placement.dim) == 0:
                    continue
                if unsharded_grad.size(shard_dim) % world_size != 0:
                    raise AssertionError(
                        f"Shard({shard_dim}) requires even sharding: {unsharded_grad.size()=} {world_size=}"
                    )
                chunks = torch.chunk(unsharded_grad, world_size, dim=shard_dim)
                unsharded_grads[i] = torch.cat(chunks, dim=0)
        padded_unsharded_sizes = tuple(_get_dim0_padded_size(grad.size(), world_size) for grad in unsharded_grads)
    reduce_scatter_input_numel = sum(s.numel() for s in padded_unsharded_sizes)
    reduce_scatter_output_numel = reduce_scatter_input_numel // world_size
    reduce_scatter_input = reduce_scatter_comm.allocate(
        (reduce_scatter_input_numel,),
        dtype=reduce_dtype,
        device=device,
    )

    foreach_reduce_scatter_copy_in(unsharded_grads, reduce_scatter_input, world_size)

    # Only after the copy-in finishes can we free the gradients
    unsharded_grads.clear()
    reduce_scatter_stream.wait_stream(current_stream)
    all_reduce_input = None
    all_reduce_event = None

    with device_handle.stream(reduce_scatter_stream):
        reduce_output = reduce_scatter_comm.allocate(
            (reduce_scatter_output_numel,),
            dtype=reduce_dtype,
            device=device,
        )
        _div_if_needed(reduce_scatter_input, predivide_factor)
        if world_size > 1:
            reduce_scatter_comm(
                output_tensor=reduce_output,
                input_tensor=reduce_scatter_input,
                group=reduce_scatter_group,
                op=reduce_scatter_op,
            )
        else:
            # For single GPU, just copy the input to output (no actual reduce-scatter needed), and
            # account for a possible gradient_divide_factor.
            if gradient_divide_factor is not None:
                reduce_output.copy_(reduce_scatter_input / gradient_divide_factor)
            else:
                reduce_output.copy_(reduce_scatter_input)
        reduce_scatter_event = reduce_scatter_stream.record_event()
        post_reduce_stream = reduce_scatter_stream
        if all_reduce_group is not None:  # HSDP or DDP/replicate
            # Accumulations must run in the reduce-scatter stream
            if not all_reduce_grads:
                if partial_reduce_output is not None:
                    partial_reduce_output += reduce_output
                else:
                    partial_reduce_output = reduce_output
                return (
                    reduce_scatter_input,
                    reduce_scatter_event,
                    post_reduce_stream,
                    post_reduce_stream.record_event(),
                    all_reduce_input,
                    all_reduce_event,
                    partial_reduce_output,
                )
            if partial_reduce_output is not None:
                reduce_output += partial_reduce_output
            post_reduce_stream = all_reduce_stream
            if world_size >= 1:
                all_reduce_stream.wait_stream(reduce_scatter_stream)
            else:
                all_reduce_stream.wait_stream(current_stream)
            with device_handle.stream(all_reduce_stream):
                dist.all_reduce(
                    reduce_output,
                    group=all_reduce_group,
                    op=all_reduce_op,
                )
                # Keep refs to the reduce-dtype AR buffer + completion event
                # so FSDPParamGroup._all_reduce_state can hold them across
                # layers; see upstream PR #140044 / #180900.
                all_reduce_input = reduce_output
                all_reduce_event = all_reduce_stream.record_event()
    # -- END: ops in reduce_scatter stream

    if all_reduce_hook is not None:
        # Execute user-specified all reduce hook.
        # If native HSDP is used, this is executed after the HSDP all reduce.
        # If 1-d FSDP is used, this is executed post reduce-scatter.
        post_reduce_stream = all_reduce_stream
        all_reduce_stream.wait_stream(reduce_scatter_stream)
        with device_handle.stream(all_reduce_stream):
            all_reduce_hook(reduce_output)
    # -- END: ops post reduce_scatter

    with device_handle.stream(post_reduce_stream):
        _div_if_needed(reduce_output, postdivide_factor)
        if orig_dtype is None and hasattr(_collectives, "_cast_and_view_sharded_grads"):
            # Torch 2.15 removed ``orig_dtype`` and applies each parameter's
            # sharded_grad_dtype after the common reduce-dtype collective.
            record_grad_output_stream = getattr(_collectives, "record_grad_output_stream", None)
            if record_grad_output_stream is not None:
                record_grad_output_stream(reduce_output, current_stream)
            else:
                # Older builds lack the backend-specific lifetime hook.
                reduce_output.record_stream(current_stream)
            sharded_grads = _collectives._cast_and_view_sharded_grads(
                reduce_output,
                fsdp_params,
                padded_unsharded_sizes,
                world_size,
                current_stream,
            )
        else:
            # Legacy FSDP exposes one orig_dtype for the whole reduction.
            reduce_output = _to_dtype_if_needed(reduce_output, orig_dtype)
            sharded_grads = []
            flat_grad_offset = 0
            for fsdp_param, padded_unsharded_size in zip(fsdp_params, padded_unsharded_sizes, strict=True):
                sharded_grads.append(
                    torch.as_strided(
                        reduce_output,
                        size=fsdp_param.sharded_size,
                        stride=fsdp_param.contiguous_sharded_stride,
                        storage_offset=flat_grad_offset,
                    )
                )
                flat_grad_offset += padded_unsharded_size.numel() // world_size
        # Collect eligible pre-carved D2H offloads and batched accumulations
        # after the loop; parameters that do not meet the pooled/async
        # conditions keep their per-parameter path.
        pooled_offloads: list[tuple[Tensor, Tensor, Any]] = []
        accumulated_offloads: list[tuple[Any, Tensor]] = []
        # View out and accumulate sharded gradients.
        for fsdp_param, new_sharded_grad in zip(fsdp_params, sharded_grads, strict=True):
            to_accumulate_grad = fsdp_param.sharded_param.grad is not None
            # In-backward CPU consumers of the grad must observe completed
            # transfers, hence the synchronous mode below.
            has_post_acc_grad_hook = bool(getattr(fsdp_param.sharded_param, "_post_accumulate_grad_hooks", None))
            if fsdp_param.offload_to_cpu:
                if to_accumulate_grad:
                    if has_post_acc_grad_hook:
                        accumulate_cpu_grad(
                            fsdp_param,
                            new_sharded_grad,
                            device,
                            stream=post_reduce_stream,
                            synchronous=True,
                        )
                    else:
                        accumulated_offloads.append((fsdp_param, new_sharded_grad))
                else:
                    # First microbatch for this parameter: install a CPU-
                    # canonical gradient. Eligible pooled destinations are
                    # copied in a batch below; others use the per-parameter
                    # upstream-derived staging path.
                    non_blocking = fsdp_param.pin_memory and not has_post_acc_grad_hook
                    grad_dest = getattr(fsdp_param, "_pooled_grad_dest", None)
                    deferred = False
                    if (
                        non_blocking
                        and grad_dest is not None
                        and type(grad_dest) is torch.Tensor
                        and type(new_sharded_grad) is torch.Tensor
                        and grad_dest.device.type == "cpu"
                        and _is_pinned(grad_dest)
                        and grad_dest.is_contiguous()
                        and new_sharded_grad.is_contiguous()
                        and grad_dest.shape == new_sharded_grad.shape
                        and grad_dest.dtype == new_sharded_grad.dtype
                    ):
                        # Pre-carved pinned slot from the flat pool: avoids the
                        # per-gradient allocation inside ``.to(non_blocking=True)``,
                        # which the host pinned allocator rounds up to a
                        # power-of-two size class (~5 MB average per gradient).
                        # The copy itself is deferred to the batched foreach
                        # below for the eligible pooled subset.
                        pooled_offloads.append((grad_dest, new_sharded_grad, fsdp_param))
                        new_sharded_grad = grad_dest
                        deferred = True
                    else:
                        new_sharded_grad = new_sharded_grad.to(torch.device("cpu"), non_blocking=non_blocking)
                    if non_blocking and not deferred:
                        # Record an event on which to block the CPU thread to
                        # ensure that the D2H copy finishes before the optimizer
                        fsdp_param.grad_offload_event = post_reduce_stream.record_event()
                    fsdp_param.sharded_param.grad = fsdp_param.to_sharded_dtensor(new_sharded_grad)
            elif to_accumulate_grad:
                if not isinstance(fsdp_param.sharded_param.grad, DTensor):
                    raise AssertionError(
                        "Expected fsdp_param.sharded_param.grad to be DTensor, "
                        f"got {type(fsdp_param.sharded_param.grad)}"
                    )
                fsdp_param.sharded_param.grad._local_tensor += new_sharded_grad
            else:
                fsdp_param.sharded_param.grad = fsdp_param.to_sharded_dtensor(new_sharded_grad)
            for hook in (getattr(fsdp_param.sharded_param, "_post_accumulate_grad_hooks", {}) or {}).values():
                hook(fsdp_param.sharded_param)
        if accumulated_offloads:
            accumulate_cpu_grads(accumulated_offloads, device, stream=post_reduce_stream)
        if pooled_offloads:
            # Batched D2H dispatch for the eligible pooled subset:
            # destinations are pre-carved pinned slots (truly asynchronous)
            # and sources are views of the flat reduce-scatter output. Backend
            # support for mixed CPU/NPU foreach lists is required; this helper
            # has no per-pair fallback.
            _batched_d2h(
                [source for _, source, _ in pooled_offloads],
                [destination for destination, _, _ in pooled_offloads],
            )
            # The whole batch shares one completion event, replacing the
            # per-parameter ``grad_offload_event``; the next microbatch's
            # ``accumulate_cpu_grads`` still waits each parameter's event on
            # the transfer stream, and no consumer depends on cross-parameter
            # event ordering.
            pooled_done = post_reduce_stream.record_event()
            for _, _, fsdp_param in pooled_offloads:
                fsdp_param.grad_offload_event = pooled_done
        post_reduce_event = post_reduce_stream.record_event()
    return (
        reduce_scatter_input,
        reduce_scatter_event,
        post_reduce_stream,
        post_reduce_event,
        all_reduce_input,
        all_reduce_event,
        None,
    )


def _make_foreach_reduce_wrapper(next_foreach_reduce: Any) -> Any:
    """Wrap ``next_foreach_reduce`` to accumulate CPU-canonical grads on the NPU.

    Resolve arguments using the installed PyTorch signature, preserving
    legacy calls and adapting the Torch 2.15 reduce-scatter callback.
    """

    def _patched_foreach_reduce(*args: Any, **kwargs: Any) -> Any:
        fsdp_params = args[0] if args else kwargs["fsdp_params"]
        reduce_params = _FOREACH_REDUCE_PARAMS
        # Torch 2.15 removed the legacy ``orig_dtype`` positional argument and
        # added the keyword-only reduce-scatter input preparation callback.
        device_index = _FOREACH_REDUCE_DEVICE_INDEX
        if device_index is None:
            raise RuntimeError("Unsupported FSDP foreach_reduce signature: missing device")
        device = args[device_index] if len(args) > device_index else kwargs["device"]
        if not _uses_cpu_canonical_grads(fsdp_params, device):
            return next_foreach_reduce(*args, **kwargs)
        if "orig_dtype" in reduce_params:
            return _cpu_offload_foreach_reduce(*args, **kwargs)

        bound = _FOREACH_REDUCE_SIGNATURE.bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        return _cpu_offload_foreach_reduce(
            fsdp_params=values["fsdp_params"],
            unsharded_grads=values["unsharded_grads"],
            reduce_scatter_group=values["reduce_scatter_group"],
            reduce_scatter_stream=values["reduce_scatter_stream"],
            reduce_scatter_comm=values["reduce_scatter_comm"],
            orig_dtype=None,
            reduce_dtype=values["reduce_dtype"],
            device=values["device"],
            gradient_divide_factor=values["gradient_divide_factor"],
            all_reduce_group=values["all_reduce_group"],
            all_reduce_stream=values["all_reduce_stream"],
            all_reduce_grads=values["all_reduce_grads"],
            partial_reduce_output=values["partial_reduce_output"],
            all_reduce_hook=values["all_reduce_hook"],
            force_sum_reduction_for_comms=values["force_sum_reduction_for_comms"],
            prepare_reduce_scatter_inputs=values["prepare_reduce_scatter_inputs"],
        )

    _wrap_metadata(_patched_foreach_reduce, next_foreach_reduce, _PATCH_MARKER)
    return _patched_foreach_reduce


# Installation
# ---------------------------------------------------------------------------

_ORIGINAL_FOREACH_REDUCE: Any = foreach_reduce_owner.ORIGINAL_FOREACH_REDUCE
_FOREACH_REDUCE_SIGNATURE = foreach_reduce_owner.FOREACH_REDUCE_SIGNATURE
_FOREACH_REDUCE_PARAMS = tuple(_FOREACH_REDUCE_SIGNATURE.parameters)
_FOREACH_REDUCE_DEVICE_INDEX = _FOREACH_REDUCE_PARAMS.index("device") if "device" in _FOREACH_REDUCE_PARAMS else None
_ORIGINAL_UNSHARD: Any = _param_group.FSDPParamGroup.unshard
_ORIGINAL_WAIT_FOR_UNSHARD: Any = _param_group.FSDPParamGroup.wait_for_unshard
_ORIGINAL_FOREACH_ALL_GATHER: Any = _collectives.foreach_all_gather

_EXPECTED_FOREACH_REDUCE_PARAMS_LEGACY = (
    "fsdp_params",
    "unsharded_grads",
    "reduce_scatter_group",
    "reduce_scatter_stream",
    "reduce_scatter_comm",
    "orig_dtype",
    "reduce_dtype",
    "device",
    "gradient_divide_factor",
    "all_reduce_group",
    "all_reduce_stream",
    "all_reduce_grads",
    "partial_reduce_output",
    "all_reduce_hook",
    "force_sum_reduction_for_comms",
)


_EXPECTED_FOREACH_REDUCE_PARAMS = (
    "fsdp_params",
    "unsharded_grads",
    "reduce_scatter_group",
    "reduce_scatter_stream",
    "reduce_scatter_comm",
    "reduce_dtype",
    "device",
    "gradient_divide_factor",
    "all_reduce_group",
    "all_reduce_stream",
    "all_reduce_grads",
    "partial_reduce_output",
    "all_reduce_hook",
    "force_sum_reduction_for_comms",
    "prepare_reduce_scatter_inputs",
)

_EXPECTED_FOREACH_ALL_GATHER_PARAMS = (
    "fsdp_params",
    "group",
    "async_op",
    "all_gather_copy_in_stream",
    "all_gather_stream",
    "device",
    "all_gather_comm",
)


# Validates against PyTorch _fsdp_collectives/_fsdp_param_group signatures (BSD 3-Clause).
def _validate_upstream_signatures() -> None:
    """Fail loudly on PyTorch releases the wrappers were not built against."""
    foreach_reduce_params = _FOREACH_REDUCE_PARAMS
    if foreach_reduce_params not in (
        _EXPECTED_FOREACH_REDUCE_PARAMS_LEGACY,
        _EXPECTED_FOREACH_REDUCE_PARAMS,
    ):
        raise RuntimeError(
            "Unsupported PyTorch FSDP foreach_reduce signature "
            f"{foreach_reduce_params}; CPU-canonical NPU gradient accumulation "
            "was not installed"
        )
    unshard_params = tuple(signature(_ORIGINAL_UNSHARD).parameters)
    if unshard_params != ("self", "async_op"):
        raise RuntimeError(
            f"Unsupported PyTorch FSDP unshard signature {unshard_params}; CPU-offload prefetch was not installed"
        )
    wait_for_unshard_params = tuple(signature(_ORIGINAL_WAIT_FOR_UNSHARD).parameters)
    if wait_for_unshard_params != ("self",):
        raise RuntimeError(
            f"Unsupported PyTorch FSDP wait_for_unshard signature {wait_for_unshard_params}; "
            "CPU-offload prefetch was not installed"
        )


def _wrap_metadata(wrapper: Any, original: Any, marker: str) -> None:
    """Give the wrapper the original's identity plus a marker and escape hatch."""
    functools.update_wrapper(
        wrapper,
        original,
        assigned=("__module__", "__name__", "__qualname__"),
        updated=(),
    )
    setattr(wrapper, marker, True)


_wrap_metadata(_patched_unshard, _ORIGINAL_UNSHARD, _PREFETCH_MARKER)
_wrap_metadata(_patched_wait_for_unshard, _ORIGINAL_WAIT_FOR_UNSHARD, _PREFETCH_MARKER)
_wrap_metadata(_patched_foreach_all_gather, _ORIGINAL_FOREACH_ALL_GATHER, _PATCH_MARKER)


def install() -> None:
    """Install the wrappers once per process, leaving originals reachable.

    Called explicitly by the CPU-offload optimizer container
    (:class:`torchtitan_npu.override.common.optimizer.CpuOffloadOptimizersContainer`)
    when the user selects the ``cpu_offload`` override; importing this module
    alone has no side effects. Without the installation, upstream PyTorch
    FSDP and the CPU-offload gradients are not patched.
    """
    foreach_reduce_patched = foreach_reduce_owner.is_layer_active("cpu_offload")
    unshard_patched = getattr(_param_group.FSDPParamGroup.unshard, _PREFETCH_MARKER, False)
    wait_for_unshard_patched = getattr(_param_group.FSDPParamGroup.wait_for_unshard, _PREFETCH_MARKER, False)
    foreach_all_gather_patched = getattr(_collectives.foreach_all_gather, _PATCH_MARKER, False) and getattr(
        _param_group.foreach_all_gather, _PATCH_MARKER, False
    )
    if foreach_reduce_patched and unshard_patched and wait_for_unshard_patched and foreach_all_gather_patched:
        return
    if not (foreach_reduce_patched and unshard_patched and wait_for_unshard_patched):
        _validate_upstream_signatures()
    if not foreach_reduce_patched:
        foreach_reduce_owner.set_layer("cpu_offload", _make_foreach_reduce_wrapper)
    if not unshard_patched:
        _param_group.FSDPParamGroup.unshard = _patched_unshard
    if not wait_for_unshard_patched:
        _param_group.FSDPParamGroup.wait_for_unshard = _patched_wait_for_unshard
    if not foreach_all_gather_patched:
        foreach_all_gather_params = tuple(signature(_ORIGINAL_FOREACH_ALL_GATHER).parameters)
        if foreach_all_gather_params != _EXPECTED_FOREACH_ALL_GATHER_PARAMS:
            _LOGGER.warning(
                "Unsupported PyTorch FSDP foreach_all_gather signature %s; "
                "skipping batched CPU-offload copy-in and keeping upstream fallback",
                foreach_all_gather_params,
            )
        else:
            _collectives.foreach_all_gather = _patched_foreach_all_gather
            # ``_fsdp_param_group`` binds the function with a from-import.
            _param_group.foreach_all_gather = _patched_foreach_all_gather
