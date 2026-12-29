# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This file wraps PyTorch composable FSDP internals
# (torch/distributed/fsdp/_fully_shard/_fsdp_param.py and
# _fsdp_collectives.py, torch 2.14.0.dev+git194fcb011f) as the downstream part
# of https://github.com/pytorch/pytorch/issues/156784.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Mixed-precision and NPU buffer-lifetime adaptations for composable FSDP.

A ``MixedPrecisionPolicy`` holds one dtype for a whole parameter group, but
DeepSeek-V4 keeps a few parameters in FP32 while the rest of the model computes
in the training dtype.  :func:`policy_overrides` installs an exact-FQN policy
mapping for the duration of a block, and every policy built inside that block
carries the mapping, so it reaches ``fully_shard`` through the ordinary
``mp_policy`` argument.  ``init_dtype_attrs`` then resolves each parameter's own
policy during lazy initialization, and ``foreach_reduce`` unifies the resulting
mixed gradients before the native single-dtype reduce-scatter.

The ``all_gather_inputs`` relaxation lets quantized tensor subclasses return
multiple all-gather inputs (data + scales) under uneven sharding: the patched
check requires padded dim0 per input instead of the full padded shape.  Native
torch rejects those payloads; tracked upstream as
https://github.com/pytorch/pytorch/issues/202040, with the same relaxation
proposed in https://github.com/pytorch/pytorch/pull/202101.  Retire this patch
once a released torch carries the fix.

:func:`stage_cpu_offload_all_gather_inputs` batches the CPU-offload unshard:
one ``_foreach_copy_`` stages every high-precision shard of a parameter group
into per-parameter device buffers, and each subclass is then rebuilt around its
buffer instead of paying one ``.to(device)`` dispatch per parameter.

Optional AG/RS compute-stream allocation adapts the pinned FSDP communication
interfaces to NPU stream-local memory reuse. AG enables native asynchronous
unshard, moving allocation, cast and copy-in to the current stream; configure
explicit forward prefetching to overlap communication with compute. This is
the mechanism exposed by upstream pytorch/pytorch#202343. RS redirects its
output allocation and retains native communication streams.
Both options are disabled by default and read once at import time. Backend
requirements and supported paths are documented in
``docs/feature_guides/fsdp_compute_stream_allocation.md``.

:func:`suppress_fsdp_forward_prefetch` temporarily clears explicit forward
prefetch targets on a shared FSDP module (such as ``tok_embeddings`` reused by
MTP after the main transformer stack has finished) so re-entering that module
does not leave an unconsumed all-gather handle on the first transformer block.
"""

from __future__ import annotations

import inspect
import os
from contextlib import contextmanager
from functools import wraps
from typing import TYPE_CHECKING, Any, cast

import torch
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy
from torch.distributed.fsdp._fully_shard import _fsdp_collectives, _fsdp_param_group
from torch.distributed.fsdp._fully_shard._fsdp_param import (
    FSDPParam,
    ShardedState,
    _to_dtype_if_needed,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

_ORIGINAL_POLICY_INIT = MixedPrecisionPolicy.__init__
_ORIGINAL_INIT_DTYPE_ATTRS = FSDPParam.init_dtype_attrs
_ORIGINAL_FOREACH_REDUCE = _fsdp_collectives.foreach_reduce
_ORIGINAL_PARAM_GROUP_INIT = _fsdp_param_group.FSDPParamGroup.__init__
_ORIGINAL_ALL_GATHER_INPUTS = FSDPParam.all_gather_inputs
# ``property.fget`` is statically ``Callable | None``; this named property has a getter.
_ORIGINAL_ALL_GATHER_INPUTS_FGET = cast("Callable[[FSDPParam], Any]", _ORIGINAL_ALL_GATHER_INPUTS.fget)
_FOREACH_REDUCE_SIGNATURE = inspect.signature(_ORIGINAL_FOREACH_REDUCE)
_RS_ALLOC_ON_COMPUTE_STREAM = os.getenv("TORCHTITAN_NPU_FSDP_RS_ALLOC_ON_COMPUTE_STREAM", "0") == "1"
_AG_ALLOC_ON_COMPUTE_STREAM = os.getenv("TORCHTITAN_NPU_FSDP_AG_ALLOC_ON_COMPUTE_STREAM", "0") == "1"


class _ComputeStreamAllocator:
    """Allocate on compute; preserve native copy and communication streams."""

    def __init__(self, comm, device_handle, extra_streams=()):
        self._comm = comm
        self._device_handle = device_handle
        self._compute_stream = device_handle.current_stream()
        self._extra_streams = extra_streams

    def allocate(self, size, *, dtype, device):
        caller = self._device_handle.current_stream()
        with self._device_handle.stream(self._compute_stream):
            output = self._comm.allocate(size, dtype=dtype, device=device)
        if caller != self._compute_stream:
            # Order recycled storage and allocation work before side-stream use.
            caller.wait_stream(self._compute_stream)
            output.record_stream(caller)
            for stream in self._extra_streams:
                if stream is not None and stream != self._compute_stream and stream != caller:
                    output.record_stream(stream)
        return output

    def __call__(self, *args, **kwargs):
        return self._comm(*args, **kwargs)


@wraps(_ORIGINAL_PARAM_GROUP_INIT)
def _patched_param_group_init(self, *args, **kwargs):
    _ORIGINAL_PARAM_GROUP_INIT(self, *args, **kwargs)
    # Same native mode as FSDPModule._set_unshard_async_op(True), for every group.
    self.unshard_async_op = True


@contextmanager
def policy_overrides(overrides: Mapping[str, MixedPrecisionPolicy]) -> Iterator[None]:
    """Attach ``overrides`` to every policy built inside the block."""

    def init(self, *args, **kwargs) -> None:
        _ORIGINAL_POLICY_INIT(self, *args, **kwargs)
        object.__setattr__(self, "overrides", dict(overrides))

    previous, MixedPrecisionPolicy.__init__ = MixedPrecisionPolicy.__init__, init
    try:
        yield
    finally:
        MixedPrecisionPolicy.__init__ = previous


@contextmanager
def suppress_fsdp_forward_prefetch(module: torch.nn.Module) -> Iterator[None]:
    """Temporarily disable explicit FSDP2 forward prefetch on ``module``.

    MTP reuses ``tok_embeddings`` after the main transformer stack has already
    run. Under ``ep_degree > 1``, ``apply_fsdp_to_decoder`` binds
    ``tok_embeddings`` to forward-prefetch ``layers[0]``; letting that prefetch
    fire again during MTP leaves an unconsumed ``_all_gather_result`` on
    ``layers[0]`` (wasting an all-gather in training and causing a subsequent
    forward after a forward-only weight swap to reuse stale layer-0 weights).
    """
    if not isinstance(module, FSDPModule):
        yield
        return
    fsdp_state = module._get_fsdp_state()
    saved_prefetch = fsdp_state._states_to_forward_prefetch
    if not saved_prefetch:
        yield
        return
    fsdp_state._states_to_forward_prefetch = []
    try:
        yield
    finally:
        fsdp_state._states_to_forward_prefetch = saved_prefetch


@wraps(_ORIGINAL_INIT_DTYPE_ATTRS)
def _patched_init_dtype_attrs(self, mp_policy: MixedPrecisionPolicy) -> None:
    overrides = getattr(mp_policy, "overrides", None)
    if not overrides:
        return _ORIGINAL_INIT_DTYPE_ATTRS(self, mp_policy)

    fqn = self._param_fqn
    if "_checkpoint_wrapped_module" in fqn:
        # Activation checkpointing module is prefixed with
        # ``_checkpoint_wrapped_module``
        fqn = ".".join(part for part in fqn.split(".") if part != "_checkpoint_wrapped_module")
    policy = overrides.get(fqn) or mp_policy
    self.mp_policy = policy  # extension hooks read the parameter's own policy
    _ORIGINAL_INIT_DTYPE_ATTRS(self, policy)
    # Use the group's (default) reduce dtype so all parameters in the group
    # share a single reduce-scatter dtype regardless of per-parameter override.
    self.reduce_dtype = mp_policy.reduce_dtype


@wraps(_ORIGINAL_FOREACH_REDUCE)
@torch.no_grad()
def _patched_foreach_reduce(fsdp_params, unsharded_grads, *args, **kwargs):
    # Backward computes in each parameter's own dtype, so the gradients are mixed
    # (FP32 for the overridden families, BF16 for the rest) while native
    # ``foreach_reduce`` asserts a single dtype: unify them first.
    reduce_dtype = fsdp_params[0].reduce_dtype
    if reduce_dtype is not None and len({grad.dtype for grad in unsharded_grads}) > 1:
        unsharded_grads[:] = [grad if grad.dtype == reduce_dtype else grad.to(reduce_dtype) for grad in unsharded_grads]
    if _RS_ALLOC_ON_COMPUTE_STREAM:
        bound = _FOREACH_REDUCE_SIGNATURE.bind(fsdp_params, unsharded_grads, *args, **kwargs)
        values = bound.arguments
        group = values["reduce_scatter_group"]
        if (
            (group is None or group.size() == 1)
            and values["all_reduce_group"] is None
            and values["gradient_divide_factor"] == 1.0
        ):
            # No collective needs SUM scaling; avoid the native divide-by-one temporary.
            values["gradient_divide_factor"] = None
        uses_all_reduce_stream = (
            bool(values["all_reduce_grads"])
            if values["all_reduce_group"] is not None
            else values["all_reduce_hook"] is not None
        )
        extra_streams = (values["all_reduce_stream"],) if uses_all_reduce_stream else ()
        values["reduce_scatter_comm"] = _ComputeStreamAllocator(
            values["reduce_scatter_comm"],
            torch.get_device_module(values["device"]),
            extra_streams,
        )
        return _ORIGINAL_FOREACH_REDUCE(*bound.args, **bound.kwargs)
    return _ORIGINAL_FOREACH_REDUCE(fsdp_params, unsharded_grads, *args, **kwargs)


def _check_all_gather_inputs(fsdp_param: FSDPParam, all_gather_inputs) -> None:
    """Uneven-sharding contract: multi-input payloads (data + scales) are
    checked for padded dim0 only, keeping all-gather buffers equal-sized.

    Stands in for the native check pending upstream pytorch/pytorch#202040
    (fix proposed in pytorch/pytorch#202101).
    """
    local_tensor = fsdp_param._sharded_local_tensor
    padded = fsdp_param.padded_sharded_param_size
    if local_tensor.size() == padded:
        return  # even sharding (or already padded): nothing to check
    if len(all_gather_inputs) == 1:
        ok = all_gather_inputs[0].size() == padded
    else:
        ok = all(t.size(0) == padded[0] for t in all_gather_inputs)
    if not ok:
        # Raised only on padding ranks; elsewhere it manifests as an HCCL timeout.
        raise AssertionError(
            "When a parameter is unevenly sharded by FSDP "
            f"(orig size={fsdp_param._orig_size}, FSDP world size={fsdp_param.mesh_info.mesh.size()}), "
            "fsdp_pre_all_gather must return all-gather inputs padded to the "
            f"padded sharded size {padded} (single input: full shape; multiple "
            f"inputs: dim0) but got {[t.size() for t in all_gather_inputs]}"
        )


# ---------------------------------------------------------------------------
# Batched host-to-device staging of CPU-offload shards
# ---------------------------------------------------------------------------
# ``(fsdp_param, staged_view)`` pairs for the unshard in flight. Membership is
# decided by ``is`` rather than ``id()`` so a recycled object id cannot match a
# stale entry; every gather drops the whole list.
_STAGED_ALL_GATHER_INPUTS: list[tuple[FSDPParam, torch.Tensor]] = []


def _staging_reference(fsdp_param: FSDPParam) -> torch.Tensor | None:
    """Device-shaped stand-in ``all_gather_inputs`` needs, or ``None`` if unsupported.

    For plain parameters the reference is the flat shard itself; for a
    pre-all-gather subclass it is the subclass payload (``_data``), so the
    staged view can be handed to ``_rebuild_with_data`` unchanged.
    """
    source = getattr(fsdp_param, "_sharded_param_data", None)
    if source is None:
        return None
    local = getattr(fsdp_param, "_sharded_local_tensor", None)
    if local is None or not hasattr(local, "fsdp_pre_all_gather"):
        reference = source
    else:
        if not callable(getattr(local, "_rebuild_with_data", None)):
            return None
        reference = getattr(local, "_data", None)
    if (
        reference is None
        or reference.device.type != "cpu"
        or reference.numel() == 0
        or not reference.is_contiguous()
        or not reference.is_pinned()
    ):
        return None
    return reference


def stage_cpu_offload_all_gather_inputs(
    fsdp_params: list[FSDPParam],
    device: torch.device,
) -> bool:
    """Copy every CPU-offload shard of ``fsdp_params`` with one batched H2D.

    Replaces the per-parameter ``sharded_local_tensor.to(device)`` dispatch with
    one ``_foreach_copy_`` per destination dtype (one in practice). Each
    destination is its own freshly allocated tensor -- one per parameter, like
    the ``.to(device)`` it replaces -- so only the *dispatch count* drops; the
    staged shard is then rebuilt into a wrapper *on the device* by
    ``_rebuild_with_data``.  Quantization therefore still runs on NPU (in
    ``fsdp_pre_all_gather``) and only the high-precision shards cross PCIe.

    Staging is all-or-nothing per parameter group: a group that is not entirely
    CPU-offloaded, not ``SHARDED``, or holds a subclass without
    ``_rebuild_with_data`` returns ``False`` and keeps the untouched
    per-parameter path.  Returns ``True`` when the group is staged; the caller
    must run ``all_gather_inputs`` for each staged parameter and then call
    :func:`clear_staged_all_gather_inputs`.

    Call this on the copy-in stream: the copy has to precede the pre-all-gather
    quantization that upstream issues there.
    """
    _STAGED_ALL_GATHER_INPUTS.clear()
    entries: list[tuple[FSDPParam, torch.Tensor]] = []
    for fsdp_param in fsdp_params:
        if not fsdp_param.offload_to_cpu or fsdp_param.sharded_state != ShardedState.SHARDED:
            return False
        reference = _staging_reference(fsdp_param)
        if reference is None or reference.device.type != "cpu":
            return False
        # ``_sharded_param_data`` may carry FSDP's uneven-shard padding. The
        # pre-all-gather hook expects the logical local shard shape, which is
        # what ``reference`` provides for both plain and wrapper params.
        entries.append((fsdp_param, reference))
    if len(entries) < 2:
        return False
    destinations: dict[torch.dtype, list[torch.Tensor]] = {}
    pinned_shards: dict[torch.dtype, list[torch.Tensor]] = {}
    pairs: list[tuple[FSDPParam, torch.Tensor]] = []
    for fsdp_param, reference in entries:
        staged = torch.empty(reference.shape, dtype=reference.dtype, device=device)
        pairs.append((fsdp_param, staged))
        destinations.setdefault(reference.dtype, []).append(staged.view(-1))
        pinned_shards.setdefault(reference.dtype, []).append(reference.view(-1))
    # Grouped by dtype so each dispatch sees one element type on both sides.
    for dtype, staged_shards in destinations.items():
        torch._foreach_copy_(staged_shards, pinned_shards[dtype], non_blocking=True)
    # Publish only after every allocation and copy succeeds.
    _STAGED_ALL_GATHER_INPUTS.extend(pairs)
    return True


def _take_staged_all_gather_input(fsdp_param: FSDPParam) -> torch.Tensor | None:
    """Consume the staged view for ``fsdp_param``, or ``None`` if not staged."""
    for index, (staged_param, staged) in enumerate(_STAGED_ALL_GATHER_INPUTS):
        if staged_param is fsdp_param:
            del _STAGED_ALL_GATHER_INPUTS[index]
            return staged
    return None


def clear_staged_all_gather_inputs() -> None:
    """Drop every staged view (and thus the scratch buffer) after the copy-in."""
    _STAGED_ALL_GATHER_INPUTS.clear()


@wraps(_ORIGINAL_ALL_GATHER_INPUTS_FGET)
def _patched_all_gather_inputs(self: FSDPParam):
    # Mirrors the native property (torch 2.14.0.dev); uneven-sharding check delegated below.
    self._assert_in_states(ShardedState.SHARDED, ShardedState.SHARDED_POST_FORWARD)
    if self.sharded_state == ShardedState.SHARDED:
        if hasattr(self._sharded_local_tensor, "fsdp_pre_all_gather"):
            sharded_local_tensor = self._sharded_local_tensor
            if self.offload_to_cpu:
                staged = _take_staged_all_gather_input(self)
                if staged is None:
                    sharded_local_tensor = sharded_local_tensor.to(self.device, non_blocking=True)
                else:
                    # pyrefly: ignore [missing-attribute]
                    sharded_local_tensor = sharded_local_tensor._rebuild_with_data(staged)
            pre_all_gather_signature = inspect.signature(
                # pyrefly: ignore [missing-attribute]
                sharded_local_tensor.fsdp_pre_all_gather
            )
            num_fn_params = len(pre_all_gather_signature.parameters)
            # Old signature only passes mesh; keep for BC for now
            if num_fn_params not in (1, 5):
                raise AssertionError(
                    f"Invalid fsdp_pre_all_gather: {pre_all_gather_signature}\n"
                    "Expects fsdp_pre_all_gather(self, mesh: DeviceMesh, "
                    "outer_size: torch.Size, outer_stride: tuple[int, ...], "
                    "module: nn.Module, mp_policy: MixedPrecisionPolicy)"
                )
            if num_fn_params == 1:
                (
                    all_gather_inputs,
                    self._extensions_data.all_gather_metadata,
                    # pyrefly: ignore [missing-attribute]
                ) = sharded_local_tensor.fsdp_pre_all_gather(self.shard_mesh_from_root)
            else:
                (
                    all_gather_inputs,
                    self._extensions_data.all_gather_metadata,
                    # pyrefly: ignore [missing-attribute]
                ) = sharded_local_tensor.fsdp_pre_all_gather(
                    self.shard_mesh_from_root,
                    self._orig_size,
                    self._contiguous_orig_stride,
                    self._module_info.module,
                    self.mp_policy,
                )
                _check_all_gather_inputs(self, all_gather_inputs)
            self._extensions_data.all_gather_input_sizes = [t.size() for t in all_gather_inputs]
            return [t.view(-1) for t in all_gather_inputs]
        sharded_param_data = self._sharded_param_data
        if self.offload_to_cpu:
            staged = _take_staged_all_gather_input(self)
            if staged is None:
                sharded_param_data = sharded_param_data.to(self.device, non_blocking=True)
            else:
                sharded_param_data = staged.view(-1)
        return [_to_dtype_if_needed(sharded_param_data, self.param_dtype)]
    return _ORIGINAL_ALL_GATHER_INPUTS_FGET(self)


def apply() -> None:
    FSDPParam.init_dtype_attrs = _patched_init_dtype_attrs
    # ``_fsdp_param_group`` binds ``foreach_reduce`` by value at import time,
    # so both references must be patched.
    _fsdp_collectives.foreach_reduce = _patched_foreach_reduce
    _fsdp_param_group.foreach_reduce = _patched_foreach_reduce
    torch.distributed.fsdp._fully_shard._fsdp_param_group.FSDPParamGroup.__init__ = (
        _patched_param_group_init if _AG_ALLOC_ON_COMPUTE_STREAM else _ORIGINAL_PARAM_GROUP_INIT
    )
    FSDPParam.all_gather_inputs = property(_patched_all_gather_inputs)


apply()
