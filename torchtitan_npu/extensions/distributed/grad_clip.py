# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run clipping for CPU-canonical FSDP gradients on the NPU."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
import torch_npu
import torchtitan.distributed.utils as distributed_utils
from torch.distributed.tensor import DTensor, Replicate
from torch.distributed.tensor._ops._math_ops import (
    _get_norm_reduction_op,
    get_placement_from_reduction_op,
)
from torch.distributed.tensor.placement_types import _is_shard_like

from torchtitan_npu.extensions.cpu_offload import runtime as clip_state

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from torchtitan_npu.extensions.cpu_offload.staging import TransferHandle


_ORIGINAL_CLIP_GRAD_NORM = distributed_utils.clip_grad_norm_
_PATCHED = "_torchtitan_npu_cpu_clip_patched"
_CHUNK_BYTES = 64 * 1024 * 1024  # NPU bounce-buffer granularity for clip staging


@dataclass(slots=True)
class _NormSlot:
    buffer: torch.Tensor
    done: Any | None = None


class _NormPipeline:
    """Streams and bounded buffers shared by CPU-gradient clipping steps."""

    def __init__(self, device: torch.device) -> None:
        rank = dist.get_rank() if dist.is_initialized() else 0
        self.device = device  # pyrefly: ignore [read-only]
        from torchtitan_npu.extensions.cpu_offload.staging import CpuStaging

        self.staging = CpuStaging(device, owner=f"clip-rank{rank}")
        self.compute_stream = torch_npu.npu.Stream(device=device)
        self.slots: dict[tuple[torch.dtype, int], tuple[_NormSlot, _NormSlot]] = {}

    def buffers(self, dtype: torch.dtype, chunk_numel: int) -> tuple[_NormSlot, _NormSlot]:
        key = (dtype, chunk_numel)
        slots = self.slots.get(key)
        if slots is None:
            slots = (
                _NormSlot(torch.empty(chunk_numel, dtype=dtype, device=self.device)),
                _NormSlot(torch.empty(chunk_numel, dtype=dtype, device=self.device)),
            )
            self.slots[key] = slots
        return slots

    def close(self) -> None:
        """Release the staging lane, pinned bounces, and NPU slot buffers."""
        self.staging.close()
        self.slots.clear()


_PIPELINES: dict[torch.device, _NormPipeline] = {}


def _pipeline(device: torch.device) -> _NormPipeline:
    pipeline = _PIPELINES.get(device)
    if pipeline is None:
        pipeline = _NormPipeline(device)
        _PIPELINES[device] = pipeline
    return pipeline


def clear() -> None:
    """Release process-local clip pipelines at teardown or re-configuration."""
    for pipeline in _PIPELINES.values():
        pipeline.close()
    _PIPELINES.clear()


def _norm_dtensor_placements(gradient: DTensor, norm_type: float) -> tuple[Any, ...]:
    """Validate gradient placements and return matching 0-D norm placements."""
    reduction = get_placement_from_reduction_op(_get_norm_reduction_op(norm_type))
    placements = []
    for placement in gradient.placements:
        if getattr(placement, "is_partial", lambda: False)():
            raise NotImplementedError(
                "CPU gradient clipping does not support Partial placements; "
                "FSDP must materialize a sharded or replicated gradient first"
            )
        if _is_shard_like(placement):
            placements.append(reduction)
        elif placement.is_replicate():
            placements.append(Replicate())
        else:
            raise NotImplementedError(f"CPU gradient clipping does not support {placement!r} placements")
    return tuple(placements)


def _compute_device(parameters: list[torch.Tensor]) -> torch.device | None:
    for parameter in parameters:
        gradient = parameter.grad
        if gradient is None:
            continue
        local = clip_state.local_tensor(gradient)
        if local.device.type != "cpu":
            return local.device
        if isinstance(gradient, DTensor) and gradient.device_mesh.device_type == "npu":
            npu = getattr(torch, "npu", None)
            if npu is not None and npu.is_available():
                return torch.device("npu", npu.current_device())
    return None


def _reduce_dtensor_total(
    dtensors: list[DTensor],
    reduce_group: Callable[[list[DTensor]], torch.Tensor],
    device: torch.device,
    norm_type: float,
    pp_mesh,
    ep_enabled: bool,
) -> torch.Tensor:
    """Reduce EP/non-EP subgroups and PP mesh identically to upstream ``clip_grad_norm_``."""

    def combine(norms: list[torch.Tensor]) -> torch.Tensor:
        if not norms:
            return torch.zeros((), dtype=torch.float32, device=device)
        if len(norms) == 1:
            return norms[0]
        if math.isinf(norm_type):
            result = norms[0]
            for value in norms[1:]:
                result = torch.maximum(result, value)
            return result
        result = norms[0] ** norm_type
        for value in norms[1:]:
            result = result + value**norm_type
        return result ** (1.0 / norm_type)

    def run(group: list[DTensor]) -> torch.Tensor:
        if not group:
            return torch.zeros((), dtype=torch.float32, device=device)
        by_mesh: dict[Any, list[DTensor]] = {}
        for item in group:
            by_mesh.setdefault(item.device_mesh, []).append(item)
        norms = []
        for mesh_group in by_mesh.values():
            norm = reduce_group(mesh_group)
            norms.append(norm.full_tensor() if isinstance(norm, DTensor) else norm)
        return combine(norms)

    if ep_enabled:
        ep = [g for g in dtensors if "ep" in (g.device_mesh.mesh_dim_names or ())]
        non_ep = [g for g in dtensors if "ep" not in (g.device_mesh.mesh_dim_names or ())]
        total = combine([run(ep), run(non_ep)])
    else:
        total = run(dtensors)

    if pp_mesh is not None and dist.is_initialized():
        if math.isinf(norm_type):
            dist.all_reduce(total, op=dist.ReduceOp.MAX, group=pp_mesh.get_group())
        else:
            total **= norm_type
            dist.all_reduce(total, op=dist.ReduceOp.SUM, group=pp_mesh.get_group())
            total **= 1.0 / norm_type
    return total


def _submit_gradient(
    pipeline: _NormPipeline,
    source: torch.Tensor,
    destination: torch.Tensor,
) -> tuple[TransferHandle, ...]:
    flat_source = source.view(-1)
    flat_destination = destination.view(-1)
    chunk_numel = max(1, _CHUNK_BYTES // source.element_size())
    return tuple(
        pipeline.staging.submit_h2d(
            flat_source[offset : offset + chunk_numel],
            flat_destination[offset : offset + chunk_numel],
            stream=pipeline.staging.stream,
            track=False,
        )
        for offset in range(0, source.numel(), chunk_numel)
    )


@torch.no_grad()
def _cached_local_norm(
    parameter_gradients: list[tuple[torch.Tensor, DTensor]],
    device: torch.device,
    norm_type: float,
    pp_mesh,
    *,
    error_if_nonfinite: bool = False,
    foreach: bool | None = None,
    ep_enabled: bool = False,
) -> tuple[
    torch.Tensor,
    Any,
    list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
]:
    pipeline = _pipeline(device)
    caller = torch_npu.npu.current_stream(device)
    # Order staging H2D after caller_stream so newly allocated NPU buffers
    # cannot race with in-flight caller-stream ops reusing caching-allocator blocks.
    pipeline.staging.stream.wait_stream(caller)

    cache_entries: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    npu_dtensors: list[DTensor] = []
    last_handle: TransferHandle | None = None

    for parameter, gradient in parameter_gradients:
        _norm_dtensor_placements(gradient, norm_type)
        cpu_gradient = clip_state.local_tensor(gradient).detach()
        transfer_source = cpu_gradient if cpu_gradient.is_contiguous() else cpu_gradient.contiguous()
        npu_gradient = torch.empty(cpu_gradient.shape, dtype=cpu_gradient.dtype, device=pipeline.device)
        cache_entries.append((parameter, cpu_gradient, npu_gradient))
        npu_dtensors.append(
            DTensor.from_local(
                npu_gradient,
                gradient.device_mesh,
                gradient.placements,
                shape=gradient.size(),
                stride=gradient.stride(),
                run_check=False,
            )
        )
        if cpu_gradient.numel() == 0:
            continue
        handles = _submit_gradient(pipeline, transfer_source, npu_gradient)
        if handles:
            last_handle = handles[-1]

    if last_handle is not None:
        last_handle.wait_on(caller)
    total = _reduce_dtensor_total(
        npu_dtensors,
        lambda group: torch.nn.utils.get_total_norm(group, norm_type, error_if_nonfinite, foreach),
        device,
        norm_type,
        pp_mesh,
        ep_enabled,
    )
    ready = torch_npu.npu.Event()
    ready.record(caller)
    return total, ready, cache_entries


@torch.no_grad()
def _bounded_local_norm(
    gradients: list[DTensor],
    device: torch.device,
    norm_type: float,
    pp_mesh,
    *,
    ep_enabled: bool = False,
) -> tuple[torch.Tensor, Any]:
    pipeline = _pipeline(device)
    caller = torch_npu.npu.current_stream(device)
    transfer_stream = pipeline.staging.stream
    compute_stream = pipeline.compute_stream
    transfer_stream.wait_stream(caller)
    compute_stream.wait_stream(caller)
    chunk_norms: list[list[torch.Tensor]] = [[] for _ in gradients]
    pending: tuple[_NormSlot, TransferHandle, int, int] | None = None
    slot_indices: dict[tuple[torch.dtype, int], int] = {}

    def finish(item: tuple[_NormSlot, TransferHandle, int, int]) -> None:
        slot, handle, grad_index, valid_numel = item
        handle.wait_on(compute_stream)
        with torch_npu.npu.stream(compute_stream):
            # Only the first ``valid_numel`` elements were written by the H2D
            # copy; the rest of the chunk-sized slot buffer holds stale data.
            chunk_norms[grad_index].append(torch.linalg.vector_norm(slot.buffer[:valid_numel], norm_type))
            done = torch_npu.npu.Event()
            done.record(compute_stream)
        slot.done = done

    chunk_bytes = _CHUNK_BYTES
    for grad_index, gradient in enumerate(gradients):
        _norm_dtensor_placements(gradient, norm_type)
        local = clip_state.local_tensor(gradient).detach()
        if local.numel() == 0:
            continue
        flat = local.contiguous().view(-1) if not local.is_contiguous() else local.view(-1)
        chunk_numel = max(1, chunk_bytes // local.element_size())
        slots = pipeline.buffers(local.dtype, chunk_numel)
        slot_key = (local.dtype, chunk_numel)
        for offset in range(0, flat.numel(), chunk_numel):
            source = flat[offset : offset + chunk_numel]
            slot_index = slot_indices.get(slot_key, 0)
            slot_indices[slot_key] = slot_index + 1
            slot = slots[slot_index % 2]
            with torch_npu.npu.stream(transfer_stream):
                if slot.done is not None:
                    transfer_stream.wait_event(slot.done)
            handle = pipeline.staging.submit_h2d(
                source,
                slot.buffer[: source.numel()],
                stream=transfer_stream,
                track=False,
            )
            if pending is not None:
                finish(pending)
            pending = (slot, handle, grad_index, source.numel())
    if pending is not None:
        finish(pending)

    with torch_npu.npu.stream(compute_stream):
        local_norms = [
            torch.zeros((), dtype=clip_state.local_tensor(g).dtype, device=device)
            if not chunks
            else chunks[0]
            if len(chunks) == 1
            else torch.linalg.vector_norm(torch.stack(chunks), norm_type)
            for g, chunks in zip(gradients, chunk_norms, strict=True)
        ]
        local_done = torch_npu.npu.Event()
        local_done.record(compute_stream)

    caller.wait_event(local_done)
    dt_norms = []
    for gradient, local_norm in zip(gradients, local_norms, strict=True):
        local_norm.record_stream(caller)
        dt_norms.append(
            DTensor.from_local(
                local_norm,
                gradient.device_mesh,
                _norm_dtensor_placements(gradient, norm_type),
                shape=torch.Size(),
                stride=(),
                run_check=False,
            )
        )

    def stack_by_dtype(group: list[DTensor]) -> torch.Tensor:
        by_dtype: dict[torch.dtype, list[DTensor]] = {}
        for item in group:
            by_dtype.setdefault(item.dtype, []).append(item)
        return torch.linalg.vector_norm(torch.stack([n for items in by_dtype.values() for n in items]), norm_type)

    total = _reduce_dtensor_total(dt_norms, stack_by_dtype, device, norm_type, pp_mesh, ep_enabled)
    ready = torch_npu.npu.Event()
    ready.record(caller)
    return total, ready


def _normalize_norm_type(norm_type: float | str) -> float:
    if isinstance(norm_type, str):
        if norm_type.lower() != "inf":
            raise ValueError(f"unsupported norm_type {norm_type!r}")
        return float("inf")
    value = float(norm_type)
    if value <= 0 or math.isnan(value):
        raise ValueError(f"norm_type must be positive, got {value}")
    return value


@functools.wraps(_ORIGINAL_CLIP_GRAD_NORM)
@torch.no_grad()
def clip_grad_norm_(
    parameters: torch.Tensor | Iterable[torch.Tensor],
    max_norm: float,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
    foreach: bool | None = None,
    pp_mesh=None,
    ep_enabled: bool = False,
) -> torch.Tensor:
    parameter_list = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
    parameter_gradients = [(parameter, parameter.grad) for parameter in parameter_list if parameter.grad is not None]
    gradients = [gradient for _, gradient in parameter_gradients]
    cpu_gradients = [gradient for gradient in gradients if clip_state.local_tensor(gradient).device.type == "cpu"]
    if not cpu_gradients:
        return _ORIGINAL_CLIP_GRAD_NORM(
            parameter_list,
            max_norm,
            norm_type,
            error_if_nonfinite,
            foreach,
            pp_mesh,
            ep_enabled,
        )
    if len(cpu_gradients) != len(gradients) or any(not isinstance(gradient, DTensor) for gradient in gradients):
        raise TypeError("CPU gradient clipping requires only CPU DTensor gradients")
    dtensor_gradients = cast("list[DTensor]", gradients)
    dtensor_parameter_gradients = cast(
        "list[tuple[torch.Tensor, DTensor]]",
        parameter_gradients,
    )

    norm_type = _normalize_norm_type(norm_type)
    device = _compute_device(parameter_list)
    if device is None:
        if any(
            isinstance(gradient, DTensor) and gradient.device_mesh.device_type == "npu" for gradient in cpu_gradients
        ):
            raise RuntimeError("CPU-canonical gradients use an NPU mesh, but no NPU compute device is available")
        return _ORIGINAL_CLIP_GRAD_NORM(
            parameter_list,
            max_norm,
            norm_type,
            error_if_nonfinite,
            foreach,
            pp_mesh,
            ep_enabled,
        )
    if device.type != "npu":
        return _ORIGINAL_CLIP_GRAD_NORM(
            parameter_list,
            max_norm,
            norm_type,
            error_if_nonfinite,
            foreach,
            pp_mesh,
            ep_enabled,
        )

    channel = clip_state.get_active_channel()
    cache_entries: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    if channel is not None and channel.has_consumer():
        total_norm, norm_ready, cache_entries = _cached_local_norm(
            dtensor_parameter_gradients,
            device,
            norm_type,
            pp_mesh,
            error_if_nonfinite=error_if_nonfinite,
            foreach=foreach,
            ep_enabled=ep_enabled,
        )
    else:
        total_norm, norm_ready = _bounded_local_norm(
            dtensor_gradients,
            device,
            norm_type,
            pp_mesh,
            ep_enabled=ep_enabled,
        )
    caller_stream = torch_npu.npu.current_stream(device)
    caller_stream.wait_event(norm_ready)
    if error_if_nonfinite and not bool(torch.isfinite(total_norm).item()):
        raise RuntimeError(f"The total norm of order {norm_type} for gradients is non-finite")

    coefficient = torch.clamp(float(max_norm) / (total_norm + 1e-6), max=1.0)
    coefficient_ready = torch_npu.npu.Event()
    coefficient_ready.record(caller_stream)

    if cache_entries:
        if channel is None:
            raise RuntimeError("cache entries without a consumer channel")
        channel.publish(cache_entries, coefficient, coefficient_ready)
    else:
        cpu_coefficient = coefficient.to("cpu")
        if float(cpu_coefficient.item()) != 1.0:
            torch._foreach_mul_(
                [clip_state.local_tensor(gradient) for gradient in cpu_gradients],
                cpu_coefficient,
            )
    return total_norm


def install() -> None:
    """Install the CPU-gradient clip replacement once per process.

    Called explicitly by the CPU-offload optimizer container
    (:class:`torchtitan_npu.override.common.optimizer.CpuOffloadOptimizersContainer`)
    when the user selects the ``cpu_offload`` override; importing this module
    alone has no side effects. Without the installation, TorchTitan's
    upstream ``clip_grad_norm_`` runs unchanged.
    """
    if getattr(distributed_utils, _PATCHED, False):
        return
    distributed_utils.clip_grad_norm_ = clip_grad_norm_
    setattr(distributed_utils, _PATCHED, True)
