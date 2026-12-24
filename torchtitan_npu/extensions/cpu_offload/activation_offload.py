# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Layer-boundary and selective-cache activation offload for eager and compiled checkpointing.

The scheduler owns only logical activation tokens. NovaSwap owns the CPU
buffer, transfer streams, events and storage release. Candidate tensors are
captured while the checkpoint wrapper saves its input; registration and D2H
are submitted only after the layer forward returns.
"""

from __future__ import annotations

import inspect
import logging
import weakref
from collections import Counter
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from functools import partial
from types import MethodType
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor
from torch.autograd.graph import saved_tensors_hooks
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.utils._pytree import tree_flatten
from torch.utils.checkpoint import checkpoint

from torchtitan_npu.extensions.novaswap import swap_api

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _ResidentTensor:
    tensor: Tensor
    version: int


@dataclass(slots=True)
class _ActivationToken:
    tensor: Tensor | None
    restored: weakref.ReferenceType[Tensor] | None
    name: str
    group: _ActivationGroup
    state: str = "candidate"
    sac: bool = False
    version_counter: Tensor | None = None
    version: int = 0
    duplicate: bool = False
    prefetched: bool = False


@dataclass(slots=True)
class _ActivationGroup:
    index: int
    tokens: list[_ActivationToken] = field(default_factory=list)
    selected: list[_ActivationToken] = field(default_factory=list)
    inside_block: bool = False
    restore_started: bool = False
    selected_index: int = -1
    excluded_ptrs: set[int] = field(default_factory=set)


class ActivationBoundaryOffload:
    """Coordinate one activation-offload instance per trainer."""

    def __init__(
        self,
        *,
        min_tensor_bytes: int = 1 << 20,
        selective: bool = False,
        compiled: bool = False,
        prefetch_depth: int | None = None,
        skip_last_layers: int = 2,
    ) -> None:
        resolved_prefetch_depth = (2 if compiled else 1) if prefetch_depth is None else prefetch_depth
        if min_tensor_bytes < 0:
            raise ValueError("min_tensor_bytes must be non-negative")
        if resolved_prefetch_depth < 1:
            raise ValueError(f"prefetch_depth must be >= 1, got {resolved_prefetch_depth}")
        if skip_last_layers < 0:
            raise ValueError(f"skip_last_layers must be >= 0, got {skip_last_layers}")
        if not compiled and selective and "respect_saved_tensors_hooks" not in inspect.signature(checkpoint).parameters:
            raise ValueError("Selective activation offload requires checkpoint(respect_saved_tensors_hooks=...)")
        self.selective = selective
        self.compiled = compiled
        self.min_tensor_bytes = min_tensor_bytes
        self._prefetch_depth = resolved_prefetch_depth
        self._skip_last_layers = skip_last_layers
        self._patched_compiled: list[tuple[torch.nn.Module, Any]] = []
        self._patched_compiled_ckpt_fns: list[tuple[CheckpointWrapper, Any]] = []
        self._generation = 0
        self._group_counter = 0
        self._active_group: _ActivationGroup | None = None
        self._groups: list[_ActivationGroup] = []
        self._live_names: set[str] = set()
        self._closed = False
        self._running = False
        self._stats: Counter[str] = Counter()
        self._skips: Counter[str] = Counter()
        self._patched_forwards: list[tuple[CheckpointWrapper, Any, Any]] = []
        self._static_module_ptrs_cache: dict[int, tuple[tuple[int, int, int, int, int, int], frozenset[int]]] = {}
        self._active_static_ptrs: frozenset[int] = frozenset()

    @contextmanager
    def microbatch(self) -> Iterator[None]:
        if self._closed:
            raise RuntimeError("activation offload scheduler is closed")
        if self._running:
            raise RuntimeError("activation offload microbatches cannot be nested")
        self._running = True
        self._generation += 1
        self._groups.clear()
        self._active_group = None
        try:
            yield
        finally:
            try:
                self._cleanup()
            finally:
                self._active_group = None
                for group in self._groups:
                    group.selected.clear()
                self._groups.clear()
                self._running = False
                if self._generation == 1:
                    log = logger.info if self._stats["d2h"] else logger.warning
                    log(
                        "Activation offload first microbatch: D2H=%d (%d batches), H2D=%d (%d batches), prefetch=%d, "
                        "SAC D2H=%d, offloaded=%.2f MiB, skipped=%s",
                        self._stats["d2h"],
                        self._stats["d2h_batches"],
                        self._stats["h2d"],
                        self._stats["h2d_batches"],
                        self._stats["prefetch"],
                        self._stats["sac_d2h"],
                        self._stats["bytes"] / (1 << 20),
                        dict(self._skips),
                    )

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._cleanup()
        finally:
            for module, original_forward, checkpoint_fn in reversed(self._patched_forwards):
                module.forward = original_forward
                module.checkpoint_fn = checkpoint_fn
                if getattr(module, "_activation_boundary_offload", False):
                    delattr(module, "_activation_boundary_offload")
            self._patched_forwards.clear()
            for module, orig_compiled in reversed(self._patched_compiled):
                module._compiled_call_impl = orig_compiled
                if getattr(module, "_activation_boundary_offload", False):
                    delattr(module, "_activation_boundary_offload")
            self._patched_compiled.clear()
            for module, orig_ckpt_fn in reversed(self._patched_compiled_ckpt_fns):
                module.checkpoint_fn = orig_ckpt_fn
            self._patched_compiled_ckpt_fns.clear()
            self._static_module_ptrs_cache.clear()
            self._active_static_ptrs = frozenset()
            self._closed = True

    @staticmethod
    def _record_excluded_ptrs(
        module: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        excl: set[int],
    ) -> None:
        """Exclude parameters, buffers, and shared non-hidden inputs from offloading.

        Assumes the primary layer hidden-state activation is passed as the first
        positional argument ``args[0]``. When ``args`` is empty (keyword-only
        invocation), ``kwargs`` are not excluded to avoid silently skipping the
        primary activation.
        """

        def _add_ptrs(t: Tensor) -> None:
            flatten = getattr(t, "__tensor_flatten__", None)
            if callable(flatten):
                with suppress(RuntimeError, AttributeError, TypeError):
                    flattened = flatten()
                    if isinstance(flattened, tuple) and flattened and isinstance(flattened[0], (list, tuple)):
                        for name in flattened[0]:
                            if isinstance(name, str):
                                inner = getattr(t, name, None)
                                if isinstance(inner, Tensor) and inner is not t:
                                    _add_ptrs(inner)
            with suppress(RuntimeError, AttributeError):
                ptr = t.untyped_storage().data_ptr()
                if ptr:
                    excl.add(ptr)

        for tensor in (*module.parameters(), *module.buffers()):
            _add_ptrs(tensor)
        if not args:
            return
        for extra in (*args[1:], *kwargs.values()):
            for value in tree_flatten(extra)[0]:
                if isinstance(value, Tensor):
                    _add_ptrs(value)

    @staticmethod
    def _add_tensor_ptrs(tensor: Tensor, excl: set[int]) -> None:
        flatten = getattr(tensor, "__tensor_flatten__", None)
        if callable(flatten):
            with suppress(RuntimeError, AttributeError, TypeError):
                flattened = flatten()
                if isinstance(flattened, tuple) and flattened and isinstance(flattened[0], (list, tuple)):
                    for name in flattened[0]:
                        if isinstance(name, str):
                            inner = getattr(tensor, name, None)
                            if isinstance(inner, Tensor) and inner is not tensor:
                                ActivationBoundaryOffload._add_tensor_ptrs(inner, excl)
        with suppress(RuntimeError, AttributeError):
            ptr = tensor.untyped_storage().data_ptr()
            if ptr:
                excl.add(ptr)

    @classmethod
    def _first_tensor_ptr(cls, tensor: Tensor | None) -> int:
        if tensor is None:
            return 0
        ptrs: set[int] = set()
        cls._add_tensor_ptrs(tensor, ptrs)
        return min(ptrs) if ptrs else 0

    @classmethod
    def _module_static_ptrs_key(cls, module: torch.nn.Module) -> tuple[int, int, int, int, int, int]:
        params = tuple(module.parameters())
        buffers = tuple(module.buffers())
        first_p = cls._first_tensor_ptr(params[0]) if params else 0
        last_p = cls._first_tensor_ptr(params[-1]) if len(params) > 1 else first_p
        first_b = cls._first_tensor_ptr(buffers[0]) if buffers else 0
        last_b = cls._first_tensor_ptr(buffers[-1]) if len(buffers) > 1 else first_b
        return len(params), len(buffers), first_p, last_p, first_b, last_b

    @classmethod
    def _collect_module_static_ptrs(cls, module: torch.nn.Module) -> frozenset[int]:
        ptrs: set[int] = set()
        for tensor in (*module.parameters(), *module.buffers()):
            cls._add_tensor_ptrs(tensor, ptrs)
        return frozenset(ptrs)

    @staticmethod
    def _collect_output_keys(output: Any) -> tuple[bool, set[tuple[torch.device, int]]]:
        """Flatten layer output once into (device, data_ptr) keys for O(1) alias checks."""
        keys: set[tuple[torch.device, int]] = set()
        try:
            values = tree_flatten(output)[0]
        except Exception:
            return True, keys
        for value in values:
            if isinstance(value, Tensor):
                try:
                    keys.add((value.device, value.untyped_storage().data_ptr()))
                except Exception:
                    return True, keys
            elif not isinstance(value, (type(None), bool, int, float, complex, str, bytes)):
                return True, keys
        return False, keys

    def _attach_backward_prefetch(self, out: Any) -> None:
        """Trigger H2D prefetch of the topmost offloaded layers as soon as backward starts."""
        if not self._groups:
            return
        first_tensor = next(
            (v for v in tree_flatten(out)[0] if isinstance(v, Tensor) and v.requires_grad),
            None,
        )
        if first_tensor is None:
            return
        groups_ref = self._groups
        depth = self._prefetch_depth

        def _start_prefetch(_grad: Tensor) -> None:
            for offset in range(1, depth + 1):
                idx = len(groups_ref) - offset
                if idx >= 0:
                    self._restore_group(groups_ref[idx], prefetch=True)

        first_tensor.register_hook(_start_prefetch)

    @staticmethod
    def _collect_compiled_targets(model_parts: list[torch.nn.Module]) -> list[torch.nn.Module]:
        targets: list[torch.nn.Module] = []
        for model in model_parts:
            layers = getattr(model, "layers", None)
            if isinstance(layers, torch.nn.ModuleDict):
                for block in layers.values():
                    if isinstance(block, torch.nn.Module) and callable(getattr(block, "_compiled_call_impl", None)):
                        targets.append(block)
        if targets:
            return targets
        for model in model_parts:
            for module in model.modules():
                if isinstance(module, CheckpointWrapper) and callable(getattr(module, "_compiled_call_impl", None)):
                    targets.append(module)
        return targets

    @classmethod
    def has_compiled_targets(cls, model_parts: list[torch.nn.Module]) -> bool:
        return bool(cls._collect_compiled_targets(model_parts))

    def _install_compiled(self, model_parts: list[torch.nn.Module]) -> int:
        targets = self._collect_compiled_targets(model_parts)
        if not targets:
            raise ValueError("compiled activation offload requires at least one compiled transformer block")
        supports_sac_hooks = (
            self.selective and "respect_saved_tensors_hooks" in inspect.signature(checkpoint).parameters
        )
        installed = 0
        for layer_idx, module in enumerate(targets):
            if getattr(module, "_activation_boundary_offload", False):
                continue
            orig_compiled: Callable[..., Any] | None = getattr(module, "_compiled_call_impl", None)
            if orig_compiled is None:
                continue
            skip_offload = self._skip_last_layers > 0 and layer_idx >= len(targets) - self._skip_last_layers
            is_last = layer_idx == len(targets) - 1
            mod_id = id(module)

            def wrapped_compiled_call(
                *args: Any,
                _orig: Callable[..., Any] = orig_compiled,
                _module: torch.nn.Module = module,
                _mod_id: int = mod_id,
                _skip: bool = skip_offload,
                _is_last: bool = is_last,
                **kwargs: Any,
            ) -> Any:
                if not self._running:
                    return _orig(*args, **kwargs)
                if _skip:
                    out = _orig(*args, **kwargs)
                    if _is_last:
                        self._attach_backward_prefetch(out)
                    return out
                group = self._begin_group()
                key = self._module_static_ptrs_key(_module)
                cached = self._static_module_ptrs_cache.get(_mod_id)
                if cached is None or cached[0] != key:
                    static_ptrs = self._collect_module_static_ptrs(_module)
                    self._static_module_ptrs_cache[_mod_id] = (key, static_ptrs)
                else:
                    static_ptrs = cached[1]
                self._active_static_ptrs = static_ptrs
                if len(args) > 1 or kwargs:
                    excl = group.excluded_ptrs
                    for extra in (*args[1:], *kwargs.values()):
                        if isinstance(extra, Tensor):
                            self._add_tensor_ptrs(extra, excl)
                        elif extra is not None and not isinstance(extra, (bool, int, float, str, bytes)):
                            for value in tree_flatten(extra)[0]:
                                if isinstance(value, Tensor):
                                    self._add_tensor_ptrs(value, excl)
                try:
                    with saved_tensors_hooks(self.pack, self.unpack):
                        output = _orig(*args, **kwargs)
                except BaseException:
                    self._active_static_ptrs = frozenset()
                    self._discard_group(group)
                    raise
                self._active_static_ptrs = frozenset()
                self._finish_group(group, output)
                if _is_last:
                    self._attach_backward_prefetch(output)
                return output

            if supports_sac_hooks and not skip_offload and isinstance(module, CheckpointWrapper):
                orig_ckpt_fn = module.checkpoint_fn
                module.checkpoint_fn = partial(orig_ckpt_fn, respect_saved_tensors_hooks=True)
                self._patched_compiled_ckpt_fns.append((module, orig_ckpt_fn))
            module._compiled_call_impl = wrapped_compiled_call
            module._activation_boundary_offload = True  # type: ignore[attr-defined]
            self._patched_compiled.append((module, orig_compiled))
            installed += 1
        logger.info(
            "Installed compiled NovaSwap activation offload on %d layers "
            "(skip_last=%d, prefetch_depth=%d, min_mb=%.1f)",
            installed,
            self._skip_last_layers,
            self._prefetch_depth,
            self.min_tensor_bytes / (1 << 20),
        )
        return installed

    def install(self, model_parts: list[torch.nn.Module]) -> int:
        """Install saved-tensor hooks on the model's checkpointed blocks."""
        if self.compiled:
            return self._install_compiled(model_parts)
        installed = 0
        for model in model_parts:
            for module in model.modules():
                if not isinstance(module, CheckpointWrapper):
                    continue
                if getattr(module, "_activation_boundary_offload", False):
                    continue
                original_forward = module.forward
                checkpoint_fn = module.checkpoint_fn
                if self.selective:
                    module.checkpoint_fn = partial(self._checkpoint_selective, checkpoint_fn)

                def wrapped_forward(
                    wrapped_self: CheckpointWrapper,
                    *args: Any,
                    _original_forward=original_forward,
                    **kwargs: Any,
                ) -> Any:
                    if not self._running:
                        return _original_forward(*args, **kwargs)
                    group = self._begin_group()
                    try:
                        with saved_tensors_hooks(self.pack, self.unpack):
                            output = _original_forward(*args, **kwargs)
                    except Exception:
                        self._discard_group(group)
                        raise
                    self._finish_group(group, output)
                    return output

                module.forward = MethodType(wrapped_forward, module)
                module._activation_boundary_offload = True  # type: ignore[attr-defined]
                self._patched_forwards.append((module, original_forward, checkpoint_fn))
                installed += 1
        if installed == 0:
            raise ValueError("activation offload requires at least one CheckpointWrapper")
        logger.info("Installed activation boundary offload on %d checkpointed layers", installed)
        return installed

    def _checkpoint_selective(self, checkpoint_fn, block, *args, **kwargs):
        group = self._active_group
        if group is None:
            return checkpoint_fn(block, *args, **kwargs)

        def run_block(*inputs, **options):
            active_group = self._active_group
            if active_group is None or active_group is not group:  # backward replay
                return block(*inputs, **options)
            active_group.inside_block = True
            try:
                return block(*inputs, **options)
            finally:
                active_group.inside_block = False

        return checkpoint_fn(run_block, *args, respect_saved_tensors_hooks=True, **kwargs)

    def _begin_group(self) -> _ActivationGroup:
        if self._active_group is not None:
            raise RuntimeError("nested activation checkpoint forward is unsupported")
        group = _ActivationGroup(self._group_counter)
        self._group_counter += 1
        self._active_group = group
        return group

    def _discard_group(self, group: _ActivationGroup) -> None:
        if self._active_group is group:
            self._active_group = None
        for token in group.tokens:
            self._remove_token(token)
        group.excluded_ptrs.clear()

    @staticmethod
    def _storage_key(tensor: Tensor) -> tuple[str, int, int]:
        storage = tensor.untyped_storage()
        return str(tensor.device), storage.data_ptr(), storage.size()

    @staticmethod
    def _has_compact_activation_storage(value: Tensor) -> bool:
        # FSDP's RegisterPostBackwardFunction returns identity views of layer
        # inputs. These span the complete storage and are safe to swap together
        # with their base; rejecting every view disables offload under FSDP.
        try:
            base = value
            while base._base is not None:
                base = base._base
            if isinstance(value, torch.nn.Parameter) or isinstance(base, torch.nn.Parameter):
                return False
            if not value.is_contiguous() or value.storage_offset() != 0:
                return False
            if value.is_conj() or value.is_neg():
                return False
            if torch._debug_has_internal_overlap(value) != 0:
                return False
            return value.untyped_storage().size() == value.numel() * value.element_size()
        except Exception:
            # DTensor and unallocated/retired storages may reject metadata
            # queries. Treat them as ineligible instead of breaking training.
            return False

    @staticmethod
    def _is_offload_device(value: Tensor) -> bool:
        return value.device.type == "npu"

    @staticmethod
    def _detach_preserving_version(value: Tensor) -> Tensor:
        with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
            return value.detach()

    @classmethod
    def _pack_resident(cls, value: Any) -> Any:
        if not isinstance(value, Tensor):
            return value
        try:
            detached = cls._detach_preserving_version(value)
            version = detached._version
        except Exception:
            return value
        return _ResidentTensor(tensor=detached, version=version)

    def _candidate(self, value: Any) -> bool:
        reason = None
        if not isinstance(value, Tensor):
            reason = "not_tensor"
        elif not self._is_offload_device(value):
            reason = "not_npu"
        elif (
            not self.compiled
            and not value.requires_grad
            and not (self._active_group and self._active_group.inside_block)
        ):
            reason = "no_grad"
        elif value.numel() == 0 or value.numel() * value.element_size() < self.min_tensor_bytes:
            reason = "too_small"
        elif not self._has_compact_activation_storage(value):
            reason = "unsafe_storage_or_parameter"
        elif self._active_group is not None:
            static_ptrs = self._active_static_ptrs
            dyn_ptrs = self._active_group.excluded_ptrs
            if static_ptrs or dyn_ptrs:
                ptr = value.untyped_storage().data_ptr()
                if ptr in static_ptrs or ptr in dyn_ptrs:
                    reason = "excluded_param_or_shared_input"
        if reason is not None:
            if self._generation == 1:
                self._skips[reason] += 1
            return False
        return True

    def pack(self, value: Any) -> Any:
        group = self._active_group
        if group is None or not self._candidate(value):
            return self._pack_resident(value)

        tensor = self._detach_preserving_version(value)
        is_cache = group.inside_block
        if not is_cache:
            key = self._storage_key(tensor)
            for token in group.tokens:
                if token.tensor is not None and self._storage_key(token.tensor) == key:
                    token.duplicate = True
                    return self._pack_resident(value)

        name = f"activation.{id(self)}.{self._generation}.{group.index}.{len(group.tokens)}"
        token = _ActivationToken(
            tensor=tensor,
            restored=None,
            name=name,
            group=group,
            sac=is_cache,
            version=tensor._version,
        )
        if is_cache:
            # SAC's native version check only sees the packed object. Keep a
            # detached header sharing the original version counter, without
            # keeping the original storage alive after the copy.
            counter = self._detach_preserving_version(value)
            counter.data = value.new_empty(0)
            token.version_counter = counter
            token.version = counter._version
        group.tokens.append(token)
        return token

    def unpack(self, value: Any) -> Any:
        if isinstance(value, _ResidentTensor):
            if value.tensor._version != value.version:
                raise RuntimeError(
                    "one of the variables needed for gradient computation has been modified by an inplace operation"
                )
            return value.tensor
        if not isinstance(value, _ActivationToken):
            return value
        token = value
        if token.version_counter is not None and token.version_counter._version != token.version:
            raise RuntimeError("Tensor cached during selective activation checkpoint has been mutated")
        if token.group.selected and not token.group.restore_started:
            token.group.restore_started = True
            self._restore_group(token.group, prefetch=False)
            for offset in range(1, self._prefetch_depth + 1):
                prev_idx = token.group.selected_index - offset
                if prev_idx >= 0:
                    self._restore_group(self._groups[prev_idx], prefetch=True)
        if token.state == "consumed":
            restored = token.restored() if token.restored is not None else None
            if restored is None:
                raise RuntimeError("activation offload does not support reusing a consumed backward graph")
            return restored
        if token.state in {"candidate", "resident"}:
            tensor = token.tensor
            if tensor is None:
                restored = token.restored() if token.restored is not None else None
                if restored is None:
                    raise RuntimeError(f"Missing resident activation {token.name}")
                if restored._version != token.version:
                    raise RuntimeError(
                        "one of the variables needed for gradient computation has been modified by an inplace operation"
                    )
                return restored
            if tensor._version != token.version:
                raise RuntimeError(
                    "one of the variables needed for gradient computation has been modified by an inplace operation"
                )
            token.restored = weakref.ref(tensor)
            token.tensor = None
            token.state = "consumed"
            return tensor
        if token.state != "offloaded":
            return token.tensor

        swap_api.execute(token.name, "WAIT_DEVICE")
        payload = swap_api.pop_tensor_by_name(token.name, device_waited=True)
        if not isinstance(payload, Tensor):
            raise RuntimeError(f"Missing restored activation {token.name}")
        token.state = "consumed"
        self._live_names.discard(token.name)
        # The checkpoint recomputation now owns the restored tensor. Keeping a
        # strong reference in the scheduler retains every reloaded layer until
        # the end of backward instead of freeing it after layer consumption.
        token.restored = weakref.ref(payload)
        token.tensor = None
        return payload

    def _restore_group(self, group: _ActivationGroup, *, prefetch: bool) -> None:
        pending = [token for token in group.selected if token.state == "offloaded" and not token.prefetched]
        if not pending:
            return
        swap_api.restore_many([token.name for token in pending])
        if self._generation == 1:
            self._stats["h2d_batches"] += 1
        for token in pending:
            token.prefetched = True
            if self._generation == 1:
                self._stats["h2d"] += 1
                self._stats["prefetch"] += int(prefetch)

    @staticmethod
    def _output_aliases(output: Any, candidate: Tensor) -> bool:
        try:
            candidate_key = (candidate.device, candidate.untyped_storage().data_ptr())
            values, _ = tree_flatten(output)
        except Exception:
            # Unknown output containers are retained on device to avoid an
            # unsafe D2H that could invalidate an autograd-visible alias.
            return True
        for value in values:
            if isinstance(value, Tensor):
                try:
                    value_key = (value.device, value.untyped_storage().data_ptr())
                except Exception:
                    return True
                if value_key == candidate_key:
                    return True
            elif not isinstance(value, (type(None), bool, int, float, complex, str, bytes)):
                # torch pytree treats an unregistered custom container as a
                # leaf. Keep the candidate resident rather than assuming the
                # container cannot hold an alias.
                return True
        return False

    def _finish_group(self, group: _ActivationGroup, output: Any) -> None:
        if self._active_group is not group:
            raise RuntimeError("activation checkpoint group is no longer active")
        self._active_group = None
        if self.compiled:
            fail_closed, out_keys = self._collect_output_keys(output)
            pending = []
            for token in group.tokens:
                tensor = token.tensor
                if tensor is None or token.duplicate or fail_closed:
                    self._remove_token(token)
                    continue
                try:
                    t_key = (tensor.device, tensor.untyped_storage().data_ptr())
                except Exception:
                    self._remove_token(token)
                    continue
                if t_key in out_keys or not self._has_compact_activation_storage(tensor):
                    self._remove_token(token)
                    continue
                pending.append(token)
        else:
            boundary = [
                t
                for t in group.tokens
                if not t.sac
                and not t.duplicate
                and t.tensor is not None
                and self._has_compact_activation_storage(t.tensor)
            ]
            selected = max(boundary, key=lambda t: t.tensor.numel() if t.tensor is not None else -1, default=None)
            pending = []
            for token in group.tokens:
                tensor = token.tensor
                if tensor is None:
                    continue
                if (
                    not token.sac and (token is not selected or self._output_aliases(output, tensor))
                ) or not self._has_compact_activation_storage(tensor):
                    self._remove_token(token)
                    continue
                pending.append(token)
        if pending:
            names = [token.name for token in pending]
            tensors: list[Tensor] = [t for t in (token.tensor for token in pending) if t is not None]
            if len(tensors) != len(pending):
                raise RuntimeError("Pending offload tokens must hold resident tensors.")
            if self.selective or self.compiled:
                swap_api.offload_snapshot_many(names, tensors)
            else:
                # FullAC selects at most one boundary. Once registered, cleanup
                # owns the name even if submitting the transfer fails.
                token = pending[0]
                try:
                    swap_api.register_tensor(tensors[0], token.name)
                except ValueError:
                    self._remove_token(token)
                    return
                self._live_names.add(token.name)
                swap_api.offload_many(names)
            if self._generation == 1:
                self._stats["d2h_batches"] += 1
            for token, tensor in zip(pending, tensors, strict=True):
                token.tensor = None
                self._live_names.add(token.name)
                token.state = "offloaded"
                group.selected.append(token)
                if self._generation == 1:
                    self._stats["d2h"] += 1
                    self._stats["sac_d2h"] += int(token.sac)
                    self._stats["bytes"] += tensor.numel() * tensor.element_size()
            if self._generation == 1 and group.index == 0:
                self._log_first_group_summary(tensors)
        group.tokens.clear()
        group.excluded_ptrs.clear()
        if group.selected:
            group.selected_index = len(self._groups)
            self._groups.append(group)

    @staticmethod
    def _log_first_group_summary(tensors: list[Tensor]) -> None:
        total_mib = sum(t.numel() * t.element_size() for t in tensors) / (1 << 20)
        summary = ", ".join(
            f"{tuple(t.shape)}:{str(t.dtype).replace('torch.', '')}({t.numel() * t.element_size() / (1 << 20):.1f}MiB)"
            for t in tensors
        )
        logger.info("Activation offload L0 tensors (%d, %.1f MiB): %s", len(tensors), total_mib, summary)

    def _remove_token(self, token: _ActivationToken) -> None:
        if token.state == "candidate":
            token.state = "resident"

    def _cleanup(self) -> None:
        cleanup_error: Exception | None = None
        for name in tuple(self._live_names):
            try:
                swap_api.remove_tensor(name)
            except Exception as exc:
                cleanup_error = cleanup_error or exc
            else:
                self._live_names.discard(name)
        if cleanup_error is not None:
            raise RuntimeError("Failed to clean one or more activation swaps") from cleanup_error
