# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Asynchronous remat activation offloading with backward prefetch and last-block residency."""

from __future__ import annotations

__all__ = [
    "ActivationOffloadManager",
    "ActivationOffloader",
    "BlockRematOverride",
    "BlockRematPolicy",
    "OffloadStats",
    "OffloadedActivationRemat",
    "OffloadedDefaultRemat",
    "OffloadedFullRemat",
    "configure_offload",
]

import collections
import contextlib
import enum
import functools
import logging
import weakref
from dataclasses import dataclass, field, fields
from fnmatch import fnmatch
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch
import torch.nn as nn
import torch_remat as remat
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._pytree import tree_flatten
from torchtitan.distributed.activation_remat import (
    ActivationRematConfig,
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.models.base.module import Module

from torchtitan_npu.extensions.novaswap.storage.pinned_cpu_memory_pool import (
    PinnedCpuStorage,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

logger = logging.getLogger(__name__)

_MIN_OFFLOAD_BYTES = 1 << 20
_NPU_BASE_FORMATS = frozenset({0, 1, 2, 16, 27, 30, 35, 47})  # NCHW/NHWC/ND/HWCN/NDHWC/NCDHW/NC/NCL


@dataclass(kw_only=True)
class BlockRematOverride:
    """Per-block override for activation remat and offload settings."""

    blocks: list[str]
    save_regions: list[str] | None = None
    recompute_regions: list[str] | None = None
    offload_block_input: bool | None = None
    offload_regions: list[str] | None = None

    def __post_init__(self) -> None:
        if not self.blocks:
            raise ValueError("BlockRematOverride.blocks must be non-empty.")
        if all(
            v is None
            for v in (self.save_regions, self.recompute_regions, self.offload_block_input, self.offload_regions)
        ):
            raise ValueError("BlockRematOverride must override at least one field.")


@dataclass(frozen=True, slots=True)
class BlockRematPolicy:
    """Resolved remat and offload policy for one transformer block."""

    save_regions: list[str]
    recompute_regions: list[str]
    offload_block_input: bool = False
    offload_regions: list[str] = field(default_factory=list)

    @property
    def offloads_activations(self) -> bool:
        return self.offload_block_input or bool(self.offload_regions)


class _NpuBackend:
    """Thin Ascend NPU (``torch_npu.npu``) stream/event adapter."""

    supports_pin_memory: bool = True

    def __init__(self) -> None:
        self._missing_npu_format_warned = False

    def _mod(self) -> Any:
        import torch_npu

        return torch_npu.npu

    def new_stream(self, device: torch.device | None = None) -> Any:
        return self._mod().Stream(device=device)

    def current_stream(self, device: torch.device | None = None) -> Any:
        return self._mod().current_stream(device)

    def stream_ctx(self, stream: Any) -> contextlib.AbstractContextManager[None]:
        return self._mod().stream(stream)

    def record_stream(self, tensor: torch.Tensor, stream: Any) -> None:
        record = getattr(tensor, "record_stream", None)
        if callable(record) and stream is not None:
            record(stream)

    def is_supported_tensor(self, tensor: torch.Tensor) -> tuple[bool, str]:
        if type(tensor) is not torch.Tensor:
            return False, "not a plain NPU tensor"
        if tensor.is_conj() or tensor.is_neg():
            return False, "conjugated or negated view"
        if tensor.device.type != "npu":
            return False, "not a plain NPU tensor"
        import torch_npu

        get_fmt = getattr(torch_npu, "get_npu_format", None)
        if not callable(get_fmt):
            if not self._missing_npu_format_warned:
                self._missing_npu_format_warned = True
                logger.warning(
                    "Activation offloading: torch_npu.get_npu_format is unavailable; "
                    "skipping NPU activation offload to protect private-format tensors."
                )
            return False, "get_npu_format unavailable"
        try:
            fmt = int(cast("Any", get_fmt(tensor)))
        except Exception:
            return False, "unreadable NPU format"
        if fmt not in _NPU_BASE_FORMATS:
            return False, f"non-base NPU format ({fmt})"
        return True, ""

    def resolve_device(self, model_part: nn.Module) -> torch.device:
        for t in _iter_storage_tensors(model_part):
            if t.device.type == "npu":
                return t.device
        return torch.device("npu", self._mod().current_device())


class _State(enum.Enum):
    OFFLOADING = enum.auto()
    OFFLOADED = enum.auto()
    RELOADING = enum.auto()
    RELOADED = enum.auto()


@dataclass(slots=True)
class _OffloadedStorage:
    device: torch.device
    device_tensor: torch.Tensor | None
    host_buffer: torch.Tensor | None
    kind: remat.SavedTensorKind
    state: _State = _State.OFFLOADING
    reload_event: Any = None


@dataclass(slots=True)
class OffloadStats:
    """Per-forward byte accounting for activation offloading."""

    offloaded_bytes: int = 0
    offloaded_bytes_by_region: dict[str, int] = field(default_factory=dict)
    skipped_bytes: dict[str, int] = field(default_factory=dict)
    still_resident_bytes: dict[str, int] = field(default_factory=dict)
    d2h_count: int = 0
    h2d_count: int = 0
    _skipped_storages: set[int] = field(default_factory=set)


@dataclass(slots=True)
class _OffloadedView:
    storage: _OffloadedStorage
    dtype: torch.dtype
    size: torch.Size
    stride: tuple[int, ...]
    storage_offset: int
    original_ref: weakref.ReferenceType[torch.Tensor]
    saved_version: int


@dataclass(slots=True)
class _KeptTensor:
    tensor: torch.Tensor
    saved_version: int


@dataclass(slots=True)
class _OffloadGroup:
    module_fqn: str
    parameter_storages: set[int] = field(default_factory=set)
    parameter_storages_captured: bool = True
    compiled_input_storages: set[int] = field(default_factory=set)
    storages: dict[int, _OffloadedStorage] = field(default_factory=dict)
    kept_storages: set[int] = field(default_factory=set)
    copy_done_event: Any = None


def _event_is_complete(event: Any) -> bool:
    if event is None:
        return True
    query = getattr(event, "query", None)
    return bool(query()) if callable(query) else False


class _PinnedBufferPool:
    """Stream-ordered host buffer cache backed by :class:`PinnedCpuStorage`.

    Allocates pinned byte buffers from the shared process-wide slab pool
    (:class:`PinnedCpuStorage`) when the backend supports pinned host memory,
    reuses exact or slightly larger idle buffers (<= 25% slack) across steps
    via non-blocking ``copy_stream.wait_event(last_read)``, and returns
    completed stale-epoch idle buffers back to :class:`PinnedCpuStorage`
    without synchronizing streams.
    """

    def __init__(self, backend: Any) -> None:
        self._use_shared_pool = bool(backend.supports_pin_memory)
        self._owner = f"activation_offload:{id(self)}"
        self._free: dict[int, collections.deque[tuple[torch.Tensor, Any, int]]] = {}
        self._owned: dict[int, torch.Tensor] = {}
        self._active_backing: dict[int, torch.Tensor] = {}
        self._epoch = 0
        self.allocated_bytes = 0
        self.peak_bytes = 0

    def begin_epoch(self) -> int:
        self._epoch += 1
        return self._epoch

    def _alloc_raw(self, nbytes: int) -> torch.Tensor:
        if self._use_shared_pool:
            return PinnedCpuStorage.allocate(nbytes, owner=self._owner)
        return torch.empty(nbytes, dtype=torch.uint8)

    def _free_raw(self, buf: torch.Tensor) -> None:
        if self._owned.pop(id(buf), None) is None:
            return
        self.allocated_bytes -= buf.nbytes
        if self._use_shared_pool:
            PinnedCpuStorage.free(buf, owner=self._owner)

    def _find_reusable_size(self, nbytes: int) -> int | None:
        if nbytes in self._free:
            return nbytes
        best: int | None = None
        for cap in self._free:
            if cap >= nbytes and 4 * cap <= 5 * nbytes and (best is None or cap < best):
                best = cap
        return best

    def acquire(self, nbytes: int, copy_stream: Any) -> torch.Tensor:
        reusable = self._find_reusable_size(nbytes)
        if reusable is not None:
            free = self._free[reusable]
            raw_buf, last_read, _ = free.popleft()
            if not free:
                del self._free[reusable]
            if last_read is not None:
                copy_stream.wait_event(last_read)
            view = raw_buf if reusable == nbytes else raw_buf[:nbytes]
            self._active_backing[id(view)] = raw_buf
            return view
        try:
            raw_buf = self._alloc_raw(nbytes)
        except RuntimeError:
            if not self.drain_free():
                raise
            raw_buf = self._alloc_raw(nbytes)
        self._owned[id(raw_buf)] = raw_buf
        self._active_backing[id(raw_buf)] = raw_buf
        self.allocated_bytes += nbytes
        self.peak_bytes = max(self.peak_bytes, self.allocated_bytes)
        return raw_buf

    def release(self, buf: torch.Tensor, last_read: Any) -> None:
        raw_buf = self._active_backing.pop(id(buf), None)
        if raw_buf is None or id(raw_buf) not in self._owned:
            return
        self._free.setdefault(raw_buf.nbytes, collections.deque()).append((raw_buf, last_read, self._epoch))

    def reclaim_stale(self, *, before_epoch: int | None = None) -> int:
        """Return completed idle buffers released before ``before_epoch`` without synchronizing."""
        cutoff = self._epoch if before_epoch is None else before_epoch
        freed = 0
        empty_sizes: list[int] = []
        for nbytes, queue in self._free.items():
            kept: collections.deque[tuple[torch.Tensor, Any, int]] = collections.deque()
            while queue:
                buf, last_read, released_epoch = queue.popleft()
                if released_epoch < cutoff and _event_is_complete(last_read):
                    self._free_raw(buf)
                    freed += 1
                else:
                    kept.append((buf, last_read, released_epoch))
            if kept:
                self._free[nbytes] = kept
            else:
                empty_sizes.append(nbytes)
        for nbytes in empty_sizes:
            del self._free[nbytes]
        return freed

    def drain_free(self) -> int:
        """Synchronize and return all currently idle buffers to :class:`PinnedCpuStorage`."""
        freed = 0
        for queue in self._free.values():
            for buf, last_read, _ in queue:
                sync = getattr(last_read, "synchronize", None)
                if callable(sync):
                    sync()
                self._free_raw(buf)
                freed += 1
        self._free.clear()
        return freed

    def clear(self) -> None:
        self._active_backing.clear()
        self.drain_free()
        for buf in list(self._owned.values()):
            self._free_raw(buf)
        self.allocated_bytes = 0


class ActivationOffloader:
    """Per-model-part async activation offload runtime (eager and ``block_compile``)."""

    def __init__(
        self,
        model_part: nn.Module,
        *,
        block_policy_fn: Callable[[str], BlockRematPolicy],
        blocks: Sequence[tuple[str, nn.Module]] | None = None,
        min_offload_bytes: int = _MIN_OFFLOAD_BYTES,
        backend: Any = None,
        keep_last_n_blocks: int = 1,
        explicit_offload_blocks: frozenset[str] = frozenset(),
    ) -> None:
        if min_offload_bytes < 0 or keep_last_n_blocks < 0:
            raise ValueError("min_offload_bytes and keep_last_n_blocks must be non-negative")
        self._backend = backend
        self._offload_stream: Any = None
        self._reload_stream: Any = None
        self._host_buffers: _PinnedBufferPool | None = None
        self._fsdp_copy_in_stream: Any = None

        self._block_policy_fn = block_policy_fn
        self._explicit_blocks = list(blocks) if blocks is not None else None
        self._min_offload_bytes = min_offload_bytes
        self._keep_last_n_blocks = keep_last_n_blocks
        self._explicit_offload_blocks = explicit_offload_blocks

        self._block_policies: dict[str, BlockRematPolicy] = {}
        self._resident_tail_fqns: set[str] = set()
        self._current_group: _OffloadGroup | None = None
        self._current_hooks = contextlib.ExitStack()
        self._previous_group: _OffloadGroup | None = None
        self._pending_trigger: tuple[Any, _OffloadGroup] | None = None
        self._active_groups: list[_OffloadGroup] = []
        self._pending_groups: list[_OffloadGroup] = []
        self._model_part_input_storages: set[int] = set()
        self._first_forward_logged = False
        self._closed = False
        self.forward_stats = OffloadStats()
        self._handles: list[Any] = [
            model_part.register_forward_pre_hook(self._model_part_pre_forward, with_kwargs=True),
            model_part.register_forward_hook(self._model_part_post_forward, always_call=True),
        ]
        self._cleanup_callbacks: list[Callable[[], None]] = []

    def _ensure_streams(self, model_part: nn.Module) -> None:
        if self._offload_stream is not None:
            return
        if self._backend is None:
            self._backend = _NpuBackend()
        device = self._backend.resolve_device(model_part)
        self._offload_stream = self._backend.new_stream(device=device)
        self._reload_stream = self._backend.new_stream(device=device)
        self._host_buffers = _PinnedBufferPool(self._backend)

    def _hook_blocks(self, model_part: nn.Module) -> None:
        blocks = self._explicit_blocks
        if blocks is None:
            blocks = []
            for module in model_part.modules():
                fqn = getattr(module, "_remat_block_fqn", None)
                if isinstance(fqn, str):
                    blocks.append((fqn, module))
        if not blocks:
            raise RuntimeError("Activation offloading found no checkpointed blocks; apply activation remat first.")
        tail_fqns: set[str] = set()
        if self._keep_last_n_blocks > 0:
            tail_start = len(blocks) - min(self._keep_last_n_blocks, len(blocks))
            tail_fqns = {fqn for fqn, _ in blocks[tail_start:]}
        resident_tail: set[str] = set()
        for fqn, block in blocks:
            policy = self._block_policy_fn(fqn)
            if fqn in tail_fqns:
                if fqn in self._explicit_offload_blocks and policy.offloads_activations:
                    logger.warning("Activation offloading: keeping explicit override on tail block %r.", fqn)
                else:
                    policy = BlockRematPolicy(policy.save_regions, policy.recompute_regions, False, [])
                    resident_tail.add(fqn)
            self._block_policies[fqn] = policy
            if getattr(block, "_compiled_call_impl", None) is not None:
                self._wrap_compiled_block(fqn, block)
            else:
                self._handles.append(block.register_forward_pre_hook(functools.partial(self._group_pre_forward, fqn)))
                self._handles.append(
                    block.register_forward_hook(self._group_post_forward, prepend=True, always_call=True)
                )
        self._resident_tail_fqns = resident_tail

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._current_hooks.close()
        finally:
            self._current_group = self._previous_group = self._pending_trigger = self._fsdp_copy_in_stream = None
            self._active_groups.clear()
            self._pending_groups.clear()
            self._model_part_input_storages.clear()
            for h in self._handles:
                h.remove()
            self._handles.clear()
            for cb in self._cleanup_callbacks:
                cb()
            self._cleanup_callbacks.clear()
            self._explicit_blocks = None
            try:
                for stream in (self._offload_stream, self._reload_stream):
                    sync = getattr(stream, "synchronize", None)
                    if callable(sync):
                        sync()
            finally:
                if self._host_buffers is not None:
                    self._host_buffers.clear()
                self._closed = True

    def _group_pre_forward(self, fqn: str, module: nn.Module, _args: Any) -> None:
        if self._closed or not torch.is_grad_enabled() or remat.is_recomputing():
            return
        assert self._current_group is None, f"block {fqn} started inside {self._current_group.module_fqn}"
        policy = self._block_policies.get(fqn)
        if self._first_forward_logged and policy is not None and not policy.offloads_activations:
            self._current_group = _OffloadGroup(fqn)
            return
        group = _OffloadGroup(fqn, parameter_storages=_parameter_storages(module))
        self._current_group = group
        self._current_hooks.enter_context(
            remat.saved_tensors_hooks(
                functools.partial(self._pack, group, None), self._unpack, capture_context=lambda: group
            )
        )

    def _wrap_compiled_block(self, fqn: str, block: nn.Module) -> None:
        orig_call = cast("Callable[..., Any]", block._compiled_call_impl)

        def compiled_block_call(*args: Any, **kwargs: Any) -> Any:
            if self._closed or not torch.is_grad_enabled():
                return orig_call(*args, **kwargs)
            assert self._current_group is None, f"block {fqn} started inside {self._current_group.module_fqn}"
            policy = self._block_policies.get(fqn)
            if self._first_forward_logged and policy is not None and not policy.offloads_activations:
                output = orig_call(*args, **kwargs)
                self._finish_block_group(_OffloadGroup(fqn), output)
                return output
            group = _OffloadGroup(
                fqn, parameter_storages_captured=False, compiled_input_storages=_collect_tensor_storages((args, kwargs))
            )
            self._current_group = group
            output = None
            try:
                with torch.autograd.graph.saved_tensors_hooks(
                    functools.partial(self._pack, group, block), self._unpack
                ):
                    output = orig_call(*args, **kwargs)
            finally:
                self._current_group = None
                self._finish_block_group(group, output)
            return output

        block._compiled_call_impl = compiled_block_call  # type: ignore[method-assign]
        self._cleanup_callbacks.append(functools.partial(setattr, block, "_compiled_call_impl", orig_call))

    def _group_post_forward(self, _module: nn.Module, _args: Any, output: Any) -> None:
        group = self._current_group
        if group is None:
            return
        self._current_hooks.close()
        self._current_group = None
        self._finish_block_group(group, output)

    def _abort_group(self, group: _OffloadGroup) -> int:
        if not group.storages:
            return 0
        has_host_buffers = any(offloaded.host_buffer is not None for offloaded in group.storages.values())
        if has_host_buffers and group.copy_done_event is None and self._offload_stream is not None:
            group.copy_done_event = self._offload_stream.record_event()
        released = 0
        for offloaded in group.storages.values():
            if offloaded.host_buffer is not None and self._host_buffers is not None:
                self._host_buffers.release(offloaded.host_buffer, group.copy_done_event)
                offloaded.host_buffer = None
                released += 1
            offloaded.device_tensor = None
        group.storages.clear()
        return released

    def finish_microbatch(self) -> None:
        """Reclaim any unconsumed offloaded host buffers when a microbatch exits early or skips backward."""
        if self._closed:
            return
        remaining: list[_OffloadGroup] = []
        if self._active_groups:
            remaining.extend(self._active_groups)
            self._active_groups.clear()
        if self._previous_group is not None:
            remaining.append(self._previous_group)
            self._previous_group = None
        if self._pending_trigger is not None:
            remaining.append(self._pending_trigger[1])
            self._pending_trigger = None
        if self._pending_groups:
            remaining.extend(self._pending_groups)
            self._pending_groups.clear()
        seen: set[int] = set()
        released = 0
        for grp in remaining:
            if id(grp) in seen:
                continue
            seen.add(id(grp))
            released += self._abort_group(grp)
        if self._host_buffers is not None:
            if released > 0:
                self._host_buffers.drain_free()
            else:
                self._host_buffers.reclaim_stale()

    def _finish_block_group(self, group: _OffloadGroup, output: Any) -> None:
        if group.storages and self._offload_stream is not None:
            group.copy_done_event = self._offload_stream.record_event()
        if output is None:
            self._abort_group(group)
            return
        if group.storages:
            self._active_groups.append(group)
        previous, self._previous_group = self._previous_group, group
        if previous is not None:
            self._free_device_copies(previous)
            if self._pending_trigger is not None:
                prev_out, prev_group = self._pending_trigger
                self._pending_trigger = None
                self._prefetch_on_grad(prev_out, group_to_reload=prev_group)
            self._pending_trigger = (output, previous)

    def _model_part_pre_forward(self, module: nn.Module, args: Any, kwargs: Any) -> None:
        if self._closed:
            return
        self._ensure_streams(module)
        if self._host_buffers is not None:
            self._host_buffers.begin_epoch()
        if not self._block_policies:
            self._hook_blocks(module)
        self._previous_group = self._pending_trigger = None
        self._active_groups.clear()
        if self._pending_groups:
            self._pending_groups = [g for g in self._pending_groups if g.storages]
        self._fsdp_copy_in_stream = _get_fsdp_copy_in_stream(module)
        self._model_part_input_storages = _collect_tensor_storages((args, kwargs))
        self.forward_stats = OffloadStats()

    def _model_part_post_forward(self, _module: nn.Module, _args: Any, output: Any) -> None:
        if self._closed:
            return
        last, self._previous_group = self._previous_group, None
        pending, self._pending_trigger = self._pending_trigger, None
        active = list(self._active_groups)
        self._active_groups.clear()
        self._model_part_input_storages.clear()
        if output is None:
            for grp in active:
                self._abort_group(grp)
            if last is not None:
                self._abort_group(last)
            if pending is not None:
                self._abort_group(pending[1])
            return
        if last is not None:
            self._free_device_copies(last)
            if last.storages:
                self._prefetch_on_grad(output, group_to_reload=last)
        if self._host_buffers is not None:
            self._host_buffers.reclaim_stale()
        if pending is not None:
            prev_out, prev_group = pending
            self._prefetch_on_grad(prev_out, group_to_reload=prev_group)
        self._pending_groups.extend(grp for grp in active if grp.storages)
        if not self._first_forward_logged and torch.is_grad_enabled():
            self._first_forward_logged = True
            s = self.forward_stats
            peak = (self._host_buffers.peak_bytes / 2**20) if self._host_buffers is not None else 0.0
            logger.info(
                "Activation offloading first forward: offloaded %.1f MiB (D2H=%d, peak_pinned=%.1f MiB) %s, kept %s",
                s.offloaded_bytes / 2**20,
                s.d2h_count,
                peak,
                {k: f"{v / 2**20:.1f} MiB" for k, v in s.offloaded_bytes_by_region.items()},
                {k: f"{v / 2**20:.1f} MiB" for k, v in s.skipped_bytes.items()},
            )
            if s.still_resident_bytes:
                logger.warning(
                    "Activation offloading copied %.1f MiB that stayed resident on device: %s",
                    sum(s.still_resident_bytes.values()) / 2**20,
                    {k: f"{v / 2**20:.1f} MiB" for k, v in s.still_resident_bytes.items()},
                )

    def _pack(self, group: _OffloadGroup, block: nn.Module | None, tensor: torch.Tensor) -> Any:
        packed = self._offload_or_keep(group, block, tensor)
        return _KeptTensor(tensor, tensor._version) if packed is tensor else packed

    def _offload_or_keep(self, group: _OffloadGroup, block: nn.Module | None, tensor: torch.Tensor) -> Any:
        if self._backend is None:
            return tensor
        if block is not None and not group.parameter_storages_captured:
            group.parameter_storages = _parameter_storages(block)
            group.parameter_storages_captured = True

        supported, skip_reason = self._backend.is_supported_tensor(tensor)
        if not supported:
            with contextlib.suppress(RuntimeError):
                if _storages(tensor).issubset(group.parameter_storages):
                    return tensor
            return self._skip(tensor, skip_reason)
        try:
            storage = tensor.untyped_storage()
            ptr, nbytes = storage.data_ptr(), storage.nbytes()
        except RuntimeError:
            return self._skip(tensor, "storage unavailable")
        if ptr in group.parameter_storages:
            return tensor
        if tensor.is_conj() or tensor.is_neg():
            return self._skip(tensor, "conjugated or negated view")

        policy = self._block_policies[group.module_fqn]
        selected = ptr in group.storages
        if block is not None:
            if ptr in group.compiled_input_storages:
                if not tensor.requires_grad:
                    return tensor
                kind, region, selected = (
                    remat.SavedTensorKind.CHECKPOINT_INPUT,
                    "block input",
                    selected or policy.offload_block_input,
                )
            else:
                kind, region = remat.SavedTensorKind.SAVE_OUTPUT, "compiled save region"
                selected = selected or ("*" in policy.offload_regions)
        else:
            info = remat.current_saved_tensor_info()
            assert info.context is None or info.context is group, f"deferred save in {group.module_fqn}"
            kind = info.kind
            info_region: str | None = getattr(info, "region", None)
            if kind is remat.SavedTensorKind.CHECKPOINT_INPUT:
                if not tensor.requires_grad:
                    return tensor
                region, selected = "block input", selected or policy.offload_block_input
            elif info_region is not None:
                region = info_region
                selected = selected or any(fnmatch(region, pat) for pat in policy.offload_regions)
            elif kind is remat.SavedTensorKind.SAVE_OUTPUT and "*" in policy.offload_regions:
                region, selected = "save region", True
            else:
                region = "outside any region"

        if not selected:
            group.kept_storages.add(ptr)
            return self._skip(tensor, f"{region} not selected")
        if ptr in group.kept_storages:
            return self._skip(tensor, "storage kept on device by another save")
        if ptr in self._model_part_input_storages:
            return self._skip(tensor, "model-part input")
        if nbytes == 0 or nbytes < self._min_offload_bytes:
            return self._skip(tensor, f"smaller than {self._min_offload_bytes} B")

        offloaded = group.storages.get(ptr)
        if offloaded is None:
            offloaded = self._offload(storage, tensor.device, kind)
            group.storages[ptr] = offloaded
            self.forward_stats.offloaded_bytes_by_region[region] = (
                self.forward_stats.offloaded_bytes_by_region.get(region, 0) + nbytes
            )
        return _OffloadedView(
            offloaded,
            tensor.dtype,
            tensor.size(),
            tensor.stride(),
            int(tensor.storage_offset()),
            weakref.ref(tensor),
            tensor._version,
        )

    def _skip(self, tensor: torch.Tensor, reason: str) -> torch.Tensor:
        stats = self.forward_stats
        if type(tensor) is torch.Tensor:
            try:
                storage = tensor.untyped_storage()
                ptr, nbytes = storage.data_ptr(), storage.nbytes()
            except RuntimeError:
                return tensor
            if ptr in stats._skipped_storages:
                return tensor
            stats._skipped_storages.add(ptr)
        else:
            nbytes = tensor.nbytes
        stats.skipped_bytes[reason] = stats.skipped_bytes.get(reason, 0) + nbytes
        return tensor

    def _offload(
        self, storage: torch.UntypedStorage, device: torch.device, kind: remat.SavedTensorKind
    ) -> _OffloadedStorage:
        assert self._backend is not None and self._offload_stream is not None and self._host_buffers is not None
        device_tensor = torch.empty(0, dtype=torch.uint8, device=device).set_(storage)
        host_buffer = self._host_buffers.acquire(storage.nbytes(), self._offload_stream)
        self._offload_stream.wait_stream(self._backend.current_stream(device))
        with self._backend.stream_ctx(self._offload_stream):
            host_buffer.copy_(device_tensor, non_blocking=True)
        self._backend.record_stream(device_tensor, self._offload_stream)
        self.forward_stats.offloaded_bytes += storage.nbytes()
        self.forward_stats.d2h_count += 1
        return _OffloadedStorage(device, device_tensor, host_buffer, kind)

    def _free_device_copies(self, group: _OffloadGroup) -> None:
        if not group.storages:
            return
        assert self._backend is not None and group.copy_done_event is not None
        first_device = next(iter(group.storages.values())).device
        self._backend.current_stream(first_device).wait_event(group.copy_done_event)
        for offloaded in group.storages.values():
            if offloaded.state is _State.OFFLOADING:
                assert offloaded.device_tensor is not None
                nbytes = offloaded.device_tensor.untyped_storage().nbytes()
                if nbytes < offloaded.device_tensor.numel():
                    raise RuntimeError(f"Activation offloading: storage in {group.module_fqn} resized before D2H done.")
                ref = StorageWeakRef(offloaded.device_tensor.untyped_storage())
                offloaded.device_tensor = None
                offloaded.state = _State.OFFLOADED
                if not ref.expired():
                    key = f"{group.module_fqn} {offloaded.kind.name}"
                    self.forward_stats.still_resident_bytes[key] = (
                        self.forward_stats.still_resident_bytes.get(key, 0) + nbytes
                    )

    def _prefetch_on_grad(self, output: Any, *, group_to_reload: _OffloadGroup) -> None:
        if not group_to_reload.storages:
            return

        def hook(_grad_outputs: tuple[torch.Tensor | None, ...]) -> None:
            self._reload_group(group_to_reload)

        seen: set[Any] = set()
        saw_leaf_grad = False
        for t in tree_flatten(output)[0]:
            if isinstance(t, torch.Tensor) and t.requires_grad:
                if t.grad_fn is None:
                    saw_leaf_grad = True
                    continue
                if t.grad_fn not in seen:
                    seen.add(t.grad_fn)
                    t.grad_fn.register_prehook(hook)
        if not seen and saw_leaf_grad:
            raise RuntimeError("Activation offloading: offloaded block returned a leaf tensor without grad_fn.")

    def _reload_group(self, group: _OffloadGroup) -> None:
        for offloaded in group.storages.values():
            if offloaded.state is _State.OFFLOADED:
                self._reload(offloaded)
        group.storages.clear()

    def _reload(self, offloaded: _OffloadedStorage) -> None:
        assert self._backend is not None and self._reload_stream is not None and self._host_buffers is not None
        host_buffer = offloaded.host_buffer
        assert host_buffer is not None
        device = offloaded.device
        device_tensor = torch.empty_like(host_buffer, device=device)
        self._reload_stream.wait_stream(self._backend.current_stream(device))
        if self._fsdp_copy_in_stream is not None:
            self._reload_stream.wait_stream(self._fsdp_copy_in_stream)
        with self._backend.stream_ctx(self._reload_stream):
            device_tensor.copy_(host_buffer, non_blocking=True)
            offloaded.reload_event = self._reload_stream.record_event()
        self._backend.record_stream(device_tensor, self._reload_stream)
        self._host_buffers.release(host_buffer, offloaded.reload_event)
        offloaded.host_buffer = None
        offloaded.device_tensor = device_tensor
        offloaded.state = _State.RELOADING
        self.forward_stats.h2d_count += 1

    def _unpack(self, packed: Any) -> torch.Tensor:
        if isinstance(packed, _KeptTensor):
            _check_version(packed.tensor, packed.saved_version)
            return packed.tensor
        assert isinstance(packed, _OffloadedView)
        if (original := packed.original_ref()) is not None:
            _check_version(original, packed.saved_version)
        offloaded = packed.storage
        if offloaded.state is _State.OFFLOADED:
            self._reload(offloaded)
        if offloaded.state is _State.RELOADING:
            assert self._backend is not None and offloaded.reload_event is not None
            self._backend.current_stream(offloaded.device).wait_event(offloaded.reload_event)
            offloaded.reload_event = None
            offloaded.state = _State.RELOADED
        assert offloaded.device_tensor is not None
        return (
            torch.empty(0, dtype=packed.dtype, device=offloaded.device)
            .set_(offloaded.device_tensor.untyped_storage())
            .as_strided(packed.size, packed.stride, packed.storage_offset)
        )


def _get_fsdp_copy_in_stream(module: nn.Module) -> Any | None:
    try:
        from torch.distributed.fsdp._fully_shard._fsdp_state import _get_module_fsdp_state
    except ImportError:
        return None
    for sub in module.modules():
        if (state := _get_module_fsdp_state(sub)) is not None and (
            ctx := getattr(state, "_comm_ctx", None)
        ) is not None:
            return getattr(ctx, "all_gather_copy_in_stream", None)
    return None


def _check_version(tensor: torch.Tensor, saved_version: int) -> None:
    if tensor._version != saved_version:
        raise RuntimeError(
            "one of the variables needed for gradient computation has been modified by an inplace operation: "
            f"[{tensor.type()} {tuple(tensor.shape)}] is at version {tensor._version}; expected {saved_version}."
        )


def _storages(tensor: torch.Tensor) -> set[int]:
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass
    from torch.utils._pytree import tree_leaves

    if not is_traceable_wrapper_subclass(tensor):
        return {tensor.untyped_storage().data_ptr()}
    inner_names, _ = tensor.__tensor_flatten__()
    out: set[int] = set()
    for leaf in tree_leaves([getattr(tensor, n) for n in inner_names]):
        if isinstance(leaf, torch.Tensor):
            out.update(_storages(leaf))
    return out


def _collect_tensor_storages(tree: Any) -> set[int]:
    storages: set[int] = set()
    for leaf in tree_flatten(tree)[0]:
        if isinstance(leaf, torch.Tensor):
            with contextlib.suppress(RuntimeError):
                storages.add(leaf.untyped_storage().data_ptr())
    return storages


def _iter_storage_tensors(module: nn.Module) -> Iterator[torch.Tensor]:
    yield from module.parameters()
    for child in module.modules():
        # Skip transient data before reading a lazy buffer, retaining ordinary alias protection.
        excluded = getattr(child, "_offload_excluded_buffers", ())
        for name in child._buffers:
            if name not in excluded:
                tensor = child._buffers[name]
                if tensor is not None:
                    yield tensor


def _parameter_storages(module: nn.Module) -> set[int]:
    storages: set[int] = set()
    for t in _iter_storage_tensors(module):
        with contextlib.suppress(RuntimeError):
            storages.update(_storages(t))
    return storages


def _iter_container_blocks(model: nn.Module, container_fqn: str) -> list[tuple[str, nn.Module]]:
    try:
        container = model.get_submodule(container_fqn)
    except AttributeError:
        return []
    return [(f"{container_fqn}.{name}", block) for name, block in container.named_children()]


def _ensure_saved_tensor_region_support(patterns: Sequence[str]) -> None:
    if not any(pat != "*" for pat in patterns) or hasattr(remat.SavedTensorInfo, "region"):
        return
    raise RuntimeError(
        f"Specific activation_offload_regions patterns ({list(patterns)!r}) require "
        "torch_remat.SavedTensorInfo.region support, which is not available in the installed "
        "torch_remat version; use [] or ['*'] instead."
    )


class ActivationOffloadManager:
    """Coordinate per-model-part ``ActivationOffloader`` instances for one trainer."""

    def __init__(
        self,
        *,
        min_tensor_bytes: int = _MIN_OFFLOAD_BYTES,
        offload_block_input: bool = True,
        offload_regions: Sequence[str] = (),
        keep_last_n_blocks: int = 1,
        block_overrides: Sequence[BlockRematOverride] = (),
        backend: Any = None,
    ) -> None:
        if min_tensor_bytes < 0 or keep_last_n_blocks < 0:
            raise ValueError("min_tensor_bytes and keep_last_n_blocks must be non-negative")
        seen: set[str] = set()
        for ov in block_overrides:
            if not isinstance(ov, BlockRematOverride):
                raise TypeError(f"block_overrides entries must be BlockRematOverride, got {type(ov).__name__}.")
            for fqn in ov.blocks:
                if fqn in seen:
                    raise ValueError(f"Block {fqn!r} is named by more than one BlockRematOverride.")
                seen.add(fqn)
        self.min_tensor_bytes = min_tensor_bytes
        self.offload_block_input = offload_block_input
        self.offload_regions = tuple(offload_regions)
        self.keep_last_n_blocks = keep_last_n_blocks
        self.block_overrides = tuple(block_overrides)
        self.backend = backend
        self.offloaders: list[ActivationOffloader] = []
        self._closed = False

    @property
    def offloads_any(self) -> bool:
        return (
            self.offload_block_input
            or bool(self.offload_regions)
            or any(bool(ov.offload_block_input) or bool(ov.offload_regions) for ov in self.block_overrides)
        )

    @property
    def explicit_offload_blocks(self) -> frozenset[str]:
        return frozenset(
            fqn
            for ov in self.block_overrides
            if bool(ov.offload_block_input) or bool(ov.offload_regions)
            for fqn in ov.blocks
        )

    def resolve_policy(
        self, base_save: Sequence[str], base_recompute: Sequence[str], block_fqn: str
    ) -> BlockRematPolicy:
        for ov in self.block_overrides:
            if block_fqn in ov.blocks:
                return BlockRematPolicy(
                    save_regions=list(base_save if ov.save_regions is None else ov.save_regions),
                    recompute_regions=list(base_recompute if ov.recompute_regions is None else ov.recompute_regions),
                    offload_block_input=(
                        self.offload_block_input if ov.offload_block_input is None else ov.offload_block_input
                    ),
                    offload_regions=list(self.offload_regions if ov.offload_regions is None else ov.offload_regions),
                )
        return BlockRematPolicy(
            list(base_save), list(base_recompute), self.offload_block_input, list(self.offload_regions)
        )

    @contextlib.contextmanager
    def microbatch(self) -> Iterator[None]:
        if self._closed:
            raise RuntimeError("activation offload manager is closed")
        try:
            yield
        finally:
            if not self._closed:
                for offloader in self.offloaders:
                    offloader.finish_microbatch()

    def close(self) -> None:
        if self._closed:
            return
        first_err: Exception | None = None
        try:
            for offloader in self.offloaders:
                try:
                    offloader.close()
                except Exception as exc:
                    first_err = first_err or exc
            self.offloaders.clear()
        finally:
            self._closed = True
        if first_err is not None:
            raise first_err


class _OffloadedRematMixin:
    __slots__ = ()
    _fixed_regions: ClassVar[bool] = False
    manager: ActivationOffloadManager

    def block_policy(self, block_fqn: str) -> BlockRematPolicy:
        cfg = cast("ActivationRematConfig", self)
        return self.manager.resolve_policy(cfg.save_regions, cfg.recompute_regions, block_fqn)

    def apply(
        self, model: Module, *, saved_tensors_hooks: Any = None, block_container_fqns: Sequence[str] | None = None
    ) -> None:
        if saved_tensors_hooks is not None:
            raise ValueError("Activation offload cannot be combined with external saved_tensors_hooks")
        if self._fixed_regions and any(
            ov.save_regions is not None or ov.recompute_regions is not None for ov in self.manager.block_overrides
        ):
            raise ValueError(f"{type(self).__name__} is a fixed remat policy and disallows remat region overrides.")
        containers = tuple(block_container_fqns) if block_container_fqns is not None else ("layers",)
        blocks: list[tuple[str, nn.Module]] = []
        for container in containers:
            blocks.extend(_iter_container_blocks(model, container))
        if not blocks:
            return
        known_fqns = {fqn for fqn, _ in blocks}
        unknown_fqns = sorted(fqn for ov in self.manager.block_overrides for fqn in ov.blocks if fqn not in known_fqns)
        if unknown_fqns:
            raise ValueError(f"Unknown block FQN(s) in activation_offload_block_overrides: {unknown_fqns}.")
        all_pats = [
            *self.manager.offload_regions,
            *(p for ov in self.manager.block_overrides for p in (ov.offload_regions or ())),
        ]
        _ensure_saved_tensor_region_support(all_pats)

        for block_fqn, block in blocks:
            policy = self.block_policy(block_fqn)
            if isinstance(block, Module):
                block.configure_remat_regions(policy.save_regions, policy.recompute_regions)
            block._remat_block_fqn = block_fqn  # type: ignore[attr-defined]
            block.forward = remat.checkpoint(  # type: ignore[method-assign]
                region_name=block_fqn,
                determinism_check=cast("ActivationRematConfig", self).determinism_check,
                preserve_rng_state=False,
            )(block.forward)

        if self.manager.offloads_any:
            self.manager.offloaders.append(
                ActivationOffloader(
                    model,
                    block_policy_fn=self.block_policy,
                    blocks=blocks,
                    min_offload_bytes=self.manager.min_tensor_bytes,
                    backend=self.manager.backend,
                    keep_last_n_blocks=self.manager.keep_last_n_blocks,
                    explicit_offload_blocks=self.manager.explicit_offload_blocks,
                )
            )


@dataclass(kw_only=True, slots=True)
class OffloadedFullRemat(_OffloadedRematMixin, FullActivationRematConfig):
    _fixed_regions: ClassVar[bool] = True
    manager: ActivationOffloadManager = field(init=False, repr=False, compare=False)


@dataclass(kw_only=True, slots=True)
class OffloadedDefaultRemat(_OffloadedRematMixin, DefaultActivationRematConfig):
    _fixed_regions: ClassVar[bool] = True
    manager: ActivationOffloadManager = field(init=False, repr=False, compare=False)


@dataclass(kw_only=True, slots=True)
class OffloadedActivationRemat(_OffloadedRematMixin, ActivationRematConfig):
    _fixed_regions: ClassVar[bool] = False
    manager: ActivationOffloadManager = field(init=False, repr=False, compare=False)


def configure_offload(config: Any) -> OffloadedFullRemat | OffloadedDefaultRemat | OffloadedActivationRemat:
    """Build an offload-aware remat policy without mutating the input recipe."""
    policy_map: dict[
        type[ActivationRematConfig],
        type[OffloadedFullRemat | OffloadedDefaultRemat | OffloadedActivationRemat],
    ] = {
        FullActivationRematConfig: OffloadedFullRemat,
        DefaultActivationRematConfig: OffloadedDefaultRemat,
        ActivationRematConfig: OffloadedActivationRemat,
    }
    remat_cfg = getattr(config, "activation_remat", None)
    if not isinstance(remat_cfg, ActivationRematConfig):
        raise ValueError("activation offload requires an ActivationRematConfig policy")
    base_cls: type[ActivationRematConfig] = type(remat_cfg)
    policy_cls = policy_map.get(base_cls)
    if policy_cls is None:
        raise ValueError(
            "activation offload only supports built-in ActivationRematConfig classes "
            "(FullActivationRematConfig, DefaultActivationRematConfig, ActivationRematConfig); "
            f"custom subclass {base_cls.__name__!r} is not supported"
        )
    if getattr(config, "compile", None) is not None:
        raise ValueError("activation offload requires eager execution (compile must be None)")
    model_cfg = getattr(config, "model", None)
    if getattr(model_cfg, "local_compile_regions", None):
        raise ValueError("activation offload requires eager model regions (local_compile_regions must be empty)")
    parallelism_cfg = getattr(config, "parallelism", None)
    if getattr(parallelism_cfg, "pipeline_parallel_degree", 1) > 1:
        raise ValueError(
            "activation offload does not support pipeline parallelism (pipeline_parallel_degree must be 1)"
        )

    tr = config.training
    offload_regions = tuple(getattr(tr, "activation_offload_regions", ()) or ())
    overrides = tuple(getattr(tr, "activation_offload_block_overrides", ()) or ())
    manager = ActivationOffloadManager(
        min_tensor_bytes=int(getattr(tr, "activation_offload_min_bytes", _MIN_OFFLOAD_BYTES)),
        offload_block_input=bool(getattr(tr, "activation_offload_block_input", True)),
        offload_regions=offload_regions,
        keep_last_n_blocks=int(getattr(tr, "activation_offload_keep_last_n_blocks", 1)),
        block_overrides=overrides,
    )
    if getattr(model_cfg, "block_compile", None) is not None:
        invalid = [p for p in offload_regions if p != "*"] + [
            p
            for ov in manager.block_overrides
            if ov.offload_regions is not None
            for p in ov.offload_regions
            if p != "*"
        ]
        if invalid:
            raise ValueError(
                f"Under block_compile, activation_offload_regions only supports [] or ['*']; got {invalid!r}."
            )
    if not manager.offloads_any:
        raise ValueError("enable_activation_offload is True, but nothing is selected to offload.")

    settings: dict[str, Any] = {
        f.name: list(v) if isinstance((v := getattr(remat_cfg, f.name)), list) else v
        for f in fields(base_cls)
        if f.init
    }
    policy = policy_cls(**settings)
    policy.manager = manager
    return policy
