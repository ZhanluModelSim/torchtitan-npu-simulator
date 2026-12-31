# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Annotate native optimizer dispatches from public parameter groups."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from torchtitan_simulator.memory.records import TensorRef


@dataclass(frozen=True)
class FusedAdamwInputs:
    """Native argument bindings before tensor-list flattening loses their roles."""

    tensor_lists: tuple[tuple[torch.Tensor, ...], ...]
    optional_tensors: tuple[tuple[str, torch.Tensor], ...]

    @property
    def tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(tensor for group in self.tensor_lists for tensor in group) + tuple(
            tensor for _, tensor in self.optional_tensors
        )

    def attributes(self) -> dict[str, list[int] | list[str]]:
        return {
            "input_tensor_list_sizes": [len(group) for group in self.tensor_lists],
            "optional_tensor_roles": [name for name, _ in self.optional_tensors],
        }


def bind_fused_adamw_inputs(func: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> FusedAdamwInputs:
    """Bind the supported scalar-LR schema, never infer roles from shape or dtype."""
    list_names = ("self", "grads", "exp_avgs", "exp_avg_sqs", "max_exp_avg_sqs", "state_steps")
    optional_names = ("grad_scale", "found_inf")
    schema = func._schema
    tensor_names = tuple(argument.name for argument in schema.arguments if "Tensor" in str(argument.type))
    if str(func) != "aten._fused_adamw_.default" or tensor_names != list_names + optional_names:
        raise RuntimeError("Unsupported fused AdamW operand schema")
    bound = {
        argument.name: args[index] if index < len(args) else kwargs.get(argument.name, argument.default_value)
        for index, argument in enumerate(schema.arguments)
    }
    groups: list[tuple[torch.Tensor, ...]] = []
    for name in list_names:
        value = bound[name]
        if not isinstance(value, (tuple, list)) or any(not isinstance(item, torch.Tensor) for item in value):
            raise ValueError(f"Fused AdamW {name} must be a tensor list")
        groups.append(tuple(value))
    optional: list[tuple[str, torch.Tensor]] = []
    for name in optional_names:
        value = bound[name]
        if value is not None:
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"Fused AdamW {name} must be a tensor or None")
            optional.append((name, value))
    return FusedAdamwInputs(tuple(groups), tuple(optional))


@dataclass
class _OptimizerParamScope:
    groups: tuple[tuple[torch.Tensor, ...], ...]
    names_by_id: dict[int, str]

    def resolve(self, fused_params: list[torch.Tensor]) -> list[torch.Tensor]:
        """Map actual fused operands to logical params without expanding groups."""
        logical_by_id = {}
        for group in self.groups:
            for parameter in group:
                logical_by_id[id(parameter)] = parameter
                if isinstance(local := getattr(parameter, "_local_tensor", None), torch.Tensor):
                    logical_by_id[id(local)] = parameter
        return [logical_by_id.get(id(parameter), parameter) for parameter in fused_params]


_active_param_scope: ContextVar[_OptimizerParamScope | None] = ContextVar(
    "simulator_optimizer_param_scope",
    default=None,
)

_active_parameter_update: ContextVar[tuple[torch.Tensor, str] | None] = ContextVar(
    "simulator_optimizer_parameter_update", default=None
)


@contextmanager
def capture_parameter_update(parameter: torch.Tensor, fqn: str) -> Iterator[None]:
    """Bind a native per-parameter update to its actual mutable operand."""
    token = _active_parameter_update.set((parameter, fqn))
    try:
        yield
    finally:
        _active_parameter_update.reset(token)


def parameter_update_annotations(raw_op_type: str, mutated_inputs: list[torch.Tensor]) -> dict:
    update = _active_parameter_update.get()
    # DistMuon's native _apply_update ends with add_(direction). Its earlier
    # mul_(weight_decay) alone is not evidence of a complete optimizer update.
    if update is None or raw_op_type != "aten.add_.Tensor":
        return {}
    parameter, fqn = update
    local = getattr(parameter, "_local_tensor", parameter)
    storage = local.untyped_storage()._cdata
    if not any(tensor.untyped_storage()._cdata == storage for tensor in mutated_inputs):
        return {}
    return {"optimizer_updated_parameter_names": [fqn], "optimizer_algorithm": "DistMuon"}


def _optimizer_owners(optimizer_step: Callable) -> tuple:
    owner = getattr(optimizer_step, "__self__", None)
    if owner is None:
        return ()
    nested = getattr(owner, "optimizers", None)
    return tuple(nested) if nested is not None else (owner,)


def optimizer_state_values(optimizer_step: Callable):
    """Read actual optimizer state; None means the callable exposes no public owner."""
    from collections.abc import Mapping

    owners = _optimizer_owners(optimizer_step)
    if not owners or any(not isinstance(getattr(owner, "state", None), Mapping) for owner in owners):
        return None
    return [owner.state for owner in owners]


def split_optimizer_state_residency(states: list) -> tuple[list, list]:
    """Split per-parameter optimizer state maps into device and host parts.

    Host-resident parameters carry the same ``_engram_host_offload`` flag the
    gradient manifest and the memory estimator honor; their state (SparseAdam
    moments of host-offload tables) belongs to the host budget, never to the
    counted device inventory.
    """
    device_states: list[dict] = []
    host_states: list[dict] = []
    for state in states:
        device_map: dict = {}
        host_map: dict = {}
        for parameter, parameter_state in state.items():
            target = host_map if getattr(parameter, "_engram_host_offload", False) else device_map
            target[parameter] = parameter_state
        device_states.append(device_map)
        host_states.append(host_map)
    return device_states, host_states


def _local_parameter_tensor(value: object) -> torch.Tensor | None:
    local_tensor = getattr(value, "_local_tensor", None)
    if isinstance(local_tensor, torch.Tensor):
        return local_tensor
    if isinstance(value, torch.Tensor):
        return value
    return None


def collect_optimizer_state_refs_and_layers(
    states: list[dict[Any, Any]],
    *,
    capture: Any,
    model_parts: Iterable[Any],
    optimizer_step: Callable | None = None,
    name_prefix: str = "optimizer_state",
) -> tuple[list[TensorRef], dict[str, str]]:
    """Keep one reference and one deterministic owner for each optimizer storage."""
    from torchtitan_simulator.capture.dispatch_capture import _flatten_tensors
    from torchtitan_simulator.compat.checkpoint import logical_named_parameters
    from torchtitan_simulator.memory.layer_scope import layer_scope_sort_key, parameter_layer_scope
    from torchtitan_simulator.metadata import iter_metadata_tensors

    by_param_id: dict[int, str] = {}
    by_local_id: dict[int, str] = {}
    by_storage_key: dict[str, str] = {}

    def register(parameter: object, fqn: str) -> None:
        by_param_id.setdefault(id(parameter), fqn)
        local = _local_parameter_tensor(parameter)
        if local is not None:
            by_local_id.setdefault(id(local), fqn)
            by_storage_key.setdefault(str(local.untyped_storage()._cdata), fqn)

    for model in model_parts:
        for fqn, parameter in logical_named_parameters(model):
            register(parameter, fqn)
    if optimizer_step is not None:
        for owner in _optimizer_owners(optimizer_step):
            for group in getattr(owner, "param_groups", ()):
                if "param_names" not in group:
                    continue
                for parameter, fqn in zip(group["params"], group["param_names"], strict=True):
                    register(parameter, fqn)

    def resolve_fqn(parameter: object) -> str | None:
        if (fqn := by_param_id.get(id(parameter))) is not None:
            return fqn
        local = _local_parameter_tensor(parameter)
        if local is None:
            return None
        if (fqn := by_local_id.get(id(local))) is not None:
            return fqn
        return by_storage_key.get(str(local.untyped_storage()._cdata))

    all_refs: list[TensorRef] = []
    storage_layers: dict[str, str] = {}
    refs_by_tensor: dict[int, TensorRef] = {}
    for state_map in states:
        for parameter, parameter_state in state_map.items():
            fqn = resolve_fqn(parameter)
            layer = parameter_layer_scope(fqn) if fqn is not None else "unattributed"
            tensors = _flatten_tensors(list(iter_metadata_tensors(parameter_state)))
            for tensor in tensors:
                identity = id(tensor)
                ref = refs_by_tensor.get(identity)
                if ref is None:
                    ref = capture._memory_ref(tensor, f"{name_prefix}_{len(refs_by_tensor)}", capture.tensor_id(tensor))
                    refs_by_tensor[identity] = ref
                    if not ref.storage_key or ref.storage_key not in storage_layers:
                        all_refs.append(ref)
                if not ref.storage_key:
                    continue
                existing = storage_layers.get(ref.storage_key)
                if existing is None or (
                    layer != "unattributed"
                    and (existing == "unattributed" or layer_scope_sort_key(layer) < layer_scope_sort_key(existing))
                ):
                    storage_layers[ref.storage_key] = layer
    return all_refs, storage_layers


def optimizer_workspace_values(optimizer_step: Callable) -> list[torch.Tensor]:
    """Read native Muon runtime allocations, which are not checkpoint state."""
    from torchtitan.distributed.flex_shard.dist_muon import DistMuon

    tensors: list[torch.Tensor] = []
    for owner in _optimizer_owners(optimizer_step):
        if not isinstance(owner, DistMuon):
            continue
        runtime = owner._redistribution_runtime
        slots = [runtime._local_slot]
        if runtime._context is not None:
            slots.extend(slot.buffers for slot in runtime._context.slots)
        for slot in slots:
            for reserved in slot.buffers.values():
                for name in ("storage_exchange", "compute_exchange", "compute_scratch", "storage_scratch"):
                    tensor = getattr(reserved, name)
                    if tensor is not None:
                        tensors.append(tensor)
    return tensors


def optimizer_parameter_manifest(optimizer_step: Callable) -> list[dict]:
    """Read the native mixed container's parameter ownership, without regex inference."""
    return [
        {"algorithm": type(owner).__name__, "parameter_names": list(group.get("param_names", ()))}
        for owner in _optimizer_owners(optimizer_step)
        for group in owner.param_groups
    ]


def optimizer_group_state_bytes(optimizer_step: Callable) -> list[int | None]:
    """Per parameter-group observed state payload in the same manifest order.

    Bytes come from the live state mapping (parameter object identity), so
    state dtype and moment count stay the observed truth. A group without
    materialized state reports None; the transfer insertion falls back to the
    aggregate payload when any group is unmeasured.
    """
    from collections.abc import Mapping

    owners = _optimizer_owners(optimizer_step)
    if not owners or any(not isinstance(getattr(owner, "state", None), Mapping) for owner in owners):
        return [None] * sum(len(getattr(owner, "param_groups", ())) for owner in owners)
    result: list[int | None] = []
    for owner in owners:
        state = owner.state
        for group in owner.param_groups:
            total = 0
            measured = False
            for param in group.get("params", ()):
                if not isinstance(param, torch.Tensor):
                    continue
                parameter_state = state.get(param)
                if not parameter_state:
                    continue
                measured = True
                for tensor in parameter_state.values():
                    if isinstance(tensor, torch.Tensor):
                        local = getattr(tensor, "_local_tensor", tensor)
                        total += local.numel() * local.element_size()
            result.append(total if measured else None)
    return result


def _optimizer_param_groups(optimizer_step: Callable) -> tuple[tuple[torch.Tensor, ...], ...]:
    """Read optimizer-owned trainable parameters through public attributes."""
    optimizers = _optimizer_owners(optimizer_step)
    groups: list[tuple[torch.Tensor, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for optimizer in optimizers:
        for param_group in getattr(optimizer, "param_groups", ()):
            params = tuple(
                param
                for param in param_group.get("params", ())
                if isinstance(param, torch.Tensor) and param.requires_grad
            )
            key = tuple(id(param) for param in params)
            if params and key not in seen:
                groups.append(params)
                seen.add(key)
    return tuple(groups)


@contextmanager
def capture_optimizer_param_groups(optimizer_step: Callable) -> Iterator[None]:
    """Expose complete public param groups to native optimizer dispatch."""
    groups = _optimizer_param_groups(optimizer_step)
    if not groups:
        yield
        return
    names_by_id = {
        id(parameter): name
        for owner in _optimizer_owners(optimizer_step)
        for group in owner.param_groups
        if "param_names" in group
        for parameter, name in zip(group["params"], group["param_names"], strict=True)
    }
    token = _active_param_scope.set(_OptimizerParamScope(groups, names_by_id))
    try:
        yield
    finally:
        _active_param_scope.reset(token)


def optimizer_annotations(params):
    scope = _active_param_scope.get()
    logical_params = scope.resolve(params) if scope is not None else params
    annotations: dict[str, Any] = {
        "optimizer_updated_parameter_count": len(logical_params),
        "optimizer_declared_group_sizes": [len(group) for group in scope.groups] if scope is not None else [],
        "optimizer_logical_parameter_shapes": [tuple(parameter.shape) for parameter in logical_params],
        "optimizer_work_scope": "actual_updated_parameters",
    }
    if scope is not None and all(id(parameter) in scope.names_by_id for parameter in logical_params):
        annotations["optimizer_updated_parameter_names"] = [scope.names_by_id[id(p)] for p in logical_params]
        annotations["optimizer_algorithm"] = "AdamW"
    return annotations
