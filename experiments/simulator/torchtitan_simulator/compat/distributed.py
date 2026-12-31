# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fake collectives and native mesh construction for a logical Meta world."""

import inspect
import math
from contextlib import contextmanager
from datetime import timedelta
from importlib import import_module
from typing import Any

import torch
import torch.distributed as dist

from torchtitan_simulator.capture.collective_facts import install_reduce_scatter_observer
from torchtitan_simulator.compat.device import MetaDeviceModule


def install_meta_fsdp(scope):
    from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

    device_module = MetaDeviceModule()
    scope.replace(torch, "meta", device_module)
    original_device_module = torch.get_device_module

    def get_device_module(device=None):
        # PyTorch caches device modules globally. A cached Meta handle belongs
        # to a previous session and would switch a different stream ContextVar
        # than the one observed by dispatch capture through the current torch.meta.
        if isinstance(device, (str, torch.device)) and torch.device(device).type == "meta":
            return device_module
        return original_device_module(device)

    scope.replace(torch, "get_device_module", get_device_module)
    if hasattr(torch.accelerator, "current_stream"):
        original_stream = torch.accelerator.current_stream

        def current_stream(device=None):
            if device is None or (not isinstance(device, int) and torch.device(device).type == "meta"):
                return device_module.current_stream()
            return original_stream(device)

        scope.replace(torch.accelerator, "current_stream", current_stream)
    original_validate = FSDPParamGroup._validate_no_meta_params

    def validate(group):
        if group.device.type == "meta":
            return
        return original_validate(group)

    scope.replace(FSDPParamGroup, "_validate_no_meta_params", validate)
    original_validate_cpu_offload = FSDPParamGroup._validate_cpu_offload_params

    def validate_cpu_offload(group):
        if group.device.type == "meta":
            return
        return original_validate_cpu_offload(group)

    scope.replace(FSDPParamGroup, "_validate_cpu_offload_params", validate_cpu_offload)
    # CPUOffloadPolicy captures parameter streaming only: the gradient D2H leg
    # (and its optimizer-blocking event) is suppressed during post-backward so
    # optimizer-state semantics match non-offloaded captures. The true policy
    # state is marked per parameter so the transfer observer can still record
    # which groups would stream gradients.
    original_post_backward = FSDPParamGroup.post_backward

    def post_backward_without_grad_offload(group, *args):
        offloaded = [fsdp_param for fsdp_param in group.fsdp_params if getattr(fsdp_param, "offload_to_cpu", False)]
        for fsdp_param in offloaded:
            fsdp_param._simulator_policy_offload = True
            fsdp_param.offload_to_cpu = False
        try:
            return original_post_backward(group, *args)
        finally:
            for fsdp_param in offloaded:
                fsdp_param.offload_to_cpu = True
                del fsdp_param._simulator_policy_offload

    scope.replace(FSDPParamGroup, "post_backward", post_backward_without_grad_offload)
    init = import_module("torch.distributed.fsdp._fully_shard._fsdp_init")
    original_device = init._get_device_from_mesh

    def device_from_mesh(mesh):
        if mesh.device_type == "meta":
            return torch.device("meta")
        return original_device(mesh)

    # The constructor captures this helper by value.
    for name in ("torch.distributed.fsdp._fully_shard._fsdp_init", "torch.distributed.fsdp._fully_shard._fully_shard"):
        owner = import_module(name)
        if getattr(owner, "_get_device_from_mesh", None) is original_device:
            scope.replace(owner, "_get_device_from_mesh", device_from_mesh)
    original_record_stream = torch.Tensor.record_stream

    def record_stream(tensor, stream):
        if tensor.device.type == "meta":
            return
        return original_record_stream(tensor, stream)

    scope.replace(torch.Tensor, "record_stream", record_stream)


@contextmanager
def logical_world(prepared, runtime, *, rank=0):
    from torchtitan.distributed import ParallelDims, parallel_dims, utils
    from torchtitan.distributed import spmd_types as spmd_runtime

    if dist.is_initialized():
        raise RuntimeError("Simulator logical world must own its process group")
    clear_native_cache = getattr(torch._C, "_clear_DTensor_sharding_propagator_cache", None)
    if clear_native_cache is not None:
        clear_native_cache()
    previous_backend = utils.get_spmd_backend()
    mesh_tls = getattr(spmd_runtime, "_MESH_TLS", None)
    previous_mesh_context = dict(vars(mesh_tls)) if mesh_tls is not None else None
    dist.init_process_group(
        "fake",
        store=dist.HashStore(),
        rank=rank,
        world_size=prepared.simulation.world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        utils.set_spmd_backend(prepared.trainer.parallelism.spmd_backend)
        install_meta_fsdp(runtime.patches)
        install_reduce_scatter_observer(runtime.patches)
        # Cached DTensor output specs retain DeviceMesh objects. Equal logical
        # worlds rebuilt in one process must not reuse the previous world's
        # mesh identity (FSDP validates identity, not just rank equality).
        from torch.distributed.tensor import DTensor

        propagator = DTensor._op_dispatcher.sharding_propagator
        cached = propagator.propagate_op_sharding
        if not hasattr(cached, "cache_clear"):
            raise RuntimeError("DTensor sharding cache isolation capability requires review")
        runtime.patches.replace(
            propagator,
            "propagate_op_sharding",
            type(cached)(propagator.propagate_op_sharding_non_cached),
        )
        dims = ParallelDims.from_config(prepared.trainer.parallelism, prepared.simulation.world_size)
        # The NPU CP wrapper delegates to TorchTitan's builder, which reads
        # the device type from its defining module.
        runtime.patches.replace(parallel_dims, "device_type", "meta")
        dims.build_mesh()
        yield dims
    finally:
        utils.set_spmd_backend(previous_backend)
        dist.destroy_process_group()
        if clear_native_cache is not None:
            clear_native_cache()
        if previous_mesh_context is not None:
            vars(mesh_tls).clear()
            vars(mesh_tls).update(previous_mesh_context)


_PARAM_OFFLOAD_GROUPS: list = []


def install_param_offload_registry(scope) -> dict[str, Any]:
    """Record FSDPParamGroup creation through the native init seam.

    Selective AC wrapping hides FSDP modules from ``Module.modules()``, so the
    scope cannot enumerate groups by walking the model; instead every
    ``_init_param_group`` call registers the groups it appends.
    """
    from torch.distributed.fsdp._fully_shard import _fsdp_init, _fully_shard

    original = _fsdp_init._init_param_group

    def record(state, *args, **kwargs):
        before = list(state._fsdp_param_groups)
        result = original(state, *args, **kwargs)
        for group in state._fsdp_param_groups:
            if id(group) not in {id(item) for item in before}:
                _PARAM_OFFLOAD_GROUPS.append(group)
        return result

    # fully_shard binds the helper by value, so the caller namespace is
    # patched alongside the implementation module.
    replaced = []
    for owner in (_fsdp_init, _fully_shard):
        if getattr(owner, "_init_param_group", None) is original:
            replaced.append(owner)
    if not replaced:
        raise RuntimeError("_init_param_group seam not found; review the native FSDP adapter")
    for owner in replaced:
        scope.replace(owner, "_init_param_group", record)
    return {"param_offload_registry": "fsdp_init_param_group_v1"}


def reset_param_offload_registry() -> None:
    _PARAM_OFFLOAD_GROUPS.clear()


def apply_param_offload_scope(scope: str | float, policy=None) -> dict[str, Any]:
    """Deselect CPUOffloadPolicy streaming for groups outside the requested scope.

    Groups arrive through the ``_init_param_group`` registry (selective AC
    wrapping hides them from ``Module.modules()``) and are ordered by their
    registration order; a float scope keeps the earliest
    ``ceil(ratio * groups)`` and flips the rest back to device residency (the
    same behavioral flip the capture-time suppression uses, so Meta captures
    stay valid).
    """
    if scope == "all" and policy is None:
        _PARAM_OFFLOAD_GROUPS.clear()
        return {"param_offload_scope": "all"}
    ratio = 1.0 if scope == "all" else float(scope)
    groups = list(_PARAM_OFFLOAD_GROUPS)
    _PARAM_OFFLOAD_GROUPS.clear()
    if not groups:
        raise RuntimeError("No FSDP groups registered for the parameter offload scope")
    # Registry order is fully_shard call order (per-layer wrapping order), the
    # stable layer ordering the fraction selects from; parameter fqns are not
    # assigned until later init stages.
    keep = math.ceil(ratio * len(groups))
    deselected = 0
    from torchtitan_simulator.capture.stream_groups import selected

    params = selected(policy["param"], len(groups)) if policy else set(range(keep))
    grads = selected(policy["grad"], len(groups)) if policy else params
    for i, group in enumerate(groups):
        for fsdp_param in group.fsdp_params:
            fsdp_param._simulator_group_index = i
            fsdp_param._simulator_grad_offload = i in grads
            if i in params:
                continue
            if getattr(fsdp_param, "offload_to_cpu", False):
                fsdp_param.offload_to_cpu = False
                fsdp_param.pin_memory = False
                deselected += 1
    return {
        "param_offload_scope": ratio,
        "param_offload_groups": len(groups),
        "param_offload_deselected_params": deselected,
    }
