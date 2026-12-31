# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Versioned semantic facts captured while native collective objects are live."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import lru_cache, wraps
from math import isfinite
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from collections.abc import Iterator

    from torchtitan_simulator.compat.patches import PatchScope

_FUNCTIONAL_AG = "_c10d_functional.all_gather_into_tensor.default"
_FUNCTIONAL_RS = "_c10d_functional.reduce_scatter_tensor.default"
_DTENSOR_A2A = "_dtensor.shard_dim_alltoall.default"
_SUPPORTED = {
    _FUNCTIONAL_AG,
    _FUNCTIONAL_RS,
    "c10d._allgather_base_.default",
    "c10d._reduce_scatter_base_.default",
    "c10d.allreduce_.default",
    "_c10d_functional.all_reduce.default",
    "_c10d_functional.all_to_all_single.default",
    "c10d.alltoall_.default",
    "c10d.alltoall_base_.default",
    _DTENSOR_A2A,
}
_A2A = {
    "_c10d_functional.all_to_all_single.default",
    "c10d.alltoall_.default",
    "c10d.alltoall_base_.default",
    _DTENSOR_A2A,
}
_FUNCTIONAL_REDUCTIONS = {"sum", "avg", "product", "min", "max", "band", "bor", "bxor"}
_PROOF_METADATA_KEY = "torchtitan_simulator.collective_facts.v1"
_exchange_facts: ContextVar[dict[str, Any] | None] = ContextVar("simulator_collective_facts", default=None)


_rs_pre_scale: ContextVar[tuple[torch.Tensor, torch.Tensor, float] | None] = ContextVar(
    "simulator_rs_pre_scale", default=None
)


def install_reduce_scatter_observer(scope: PatchScope) -> None:
    """Carry the native scalar across the Python-to-TorchBind call boundary."""
    name = "reduce_scatter_single" if hasattr(dist, "reduce_scatter_single") else "reduce_scatter_tensor"
    original = getattr(dist, name)

    @wraps(original)
    def observe(output, input, op=dist.ReduceOp.SUM, group=None, async_op=False):
        if output.device.type != "meta" or input.device.type != "meta":
            return original(output, input, op, group, async_op)
        scale = None
        if isinstance(op, dist.ReduceOp) and getattr(op, "op", None) == dist.ReduceOp.PREMUL_SUM:
            try:
                factor = getattr(op, "factor", None)
            except (AttributeError, RuntimeError):
                factor = None
            if type(factor) is float and isfinite(factor):
                scale = (output, input, factor)
        token = _rs_pre_scale.set(scale)
        try:
            return original(output, input, op, group, async_op)
        finally:
            _rs_pre_scale.reset(token)

    scope.replace(dist, name, observe)
    # Back-compat entry points on newer torch call the implementation module.
    if getattr(dist.distributed_c10d, name, None) is original:
        scope.replace(dist.distributed_c10d, name, observe)


def reduction_name(value: object) -> str | None:
    """Decode installed named enums before TorchBind objects are stringified."""
    if isinstance(value, torch.ScriptObject):
        try:
            value = value.op()
        except (AttributeError, RuntimeError):
            return None
    elif isinstance(value, dist.ReduceOp):
        value = getattr(value, "op", value)
    # TorchBind op() returns an integer in some builds. Compare against this
    # installation's enum identity, never a hardcoded integer or an opaque
    # print value; integers are matched against the enum ordinal.
    if isinstance(value, (str, bool)):
        return None
    for name in ("SUM", "AVG", "MAX", "MIN", "PRODUCT", "PREMUL_SUM", "BAND", "BOR", "BXOR"):
        named = getattr(dist.ReduceOp, name, None)
        if named is None:
            continue
        try:
            if int(value) == int(named):
                return name
        except (TypeError, ValueError):
            if value == named:
                return name
    return None


def _schema_argument(func: Any, args: tuple[Any, ...], kwargs: dict[str, Any], name: str) -> Any:
    for index, argument in enumerate(func._schema.arguments):
        if argument.name == name:
            return args[index] if index < len(args) else kwargs.get(name, argument.default_value)
    return None


@lru_cache(maxsize=16)
def _uniform_rows(size: int, count: int) -> tuple[tuple[int, ...], ...]:
    return ((count,) * size,) * size


def uniform_split_rows(size: int, count: int):
    """Share large, immutable split plans across layers, keeping per-rank row order."""
    if size < 32:
        return [[count] * size for _ in range(size)]
    return _uniform_rows(size, count)


def _uniform_matrix(value) -> bool:
    return (
        type(value) is tuple
        and bool(value)
        and type(value[0]) is tuple
        and len(value[0]) == len(value)
        and type(value[0][0]) is int
        and all(x is value[0][0] for x in value[0])
        and all(row is value[0] for row in value)
    )


def _copy_facts(facts):
    # deepcopy walks every cell of a tuple even if all ranks share one row.
    memo = {id(rows): rows for rows in (facts.get("send_rows"), facts.get("recv_rows")) if _uniform_matrix(rows)}
    return deepcopy(facts, memo)


@contextmanager
def collective_fact_scope(facts: dict[str, Any]) -> Iterator[None]:
    """Bind producer-proven full-group geometry for one native exchange."""
    token = _exchange_facts.set(_copy_facts(facts))
    try:
        yield
    finally:
        _exchange_facts.reset(token)


_pending_op_attributes: ContextVar[dict[str, Any] | None] = ContextVar("simulator_pending_op_attributes", default=None)
_OP_ATTRIBUTES_METADATA_KEY = "torchtitan_simulator.op_attributes.v1"


@contextmanager
def op_attribute_scope(
    attributes: dict[str, Any], *, raw_name: str, reported_raw_name: str | None = None
) -> Iterator[None]:
    """Attach producer-known scalar attributes to the next captured op.

    Ops whose schema cannot carry a value (a grouped-mm ``offs`` is a meta
    tensor, split lists live inside a collective) still need their static
    values on the node for downstream prediction. Callers wrap the exact
    op invocation; the recorder merges the mapping into the node's
    attributes when the recorded ``raw_name`` matches ``raw_name``, and
    ``retain_op_attributes`` carries the same mapping to the generated
    backward node. The raw-name guard keeps the mapping off the internal
    decomposition ops that run inside the wrapped call or its backward.
    """
    payload = {"raw_name": raw_name, "attributes": dict(attributes)}
    if reported_raw_name is not None:
        payload["reported_raw_name"] = reported_raw_name
    token = _pending_op_attributes.set(payload)
    try:
        yield
    finally:
        _pending_op_attributes.reset(token)


def active_op_attributes() -> dict[str, Any] | None:
    """Attributes for the op being recorded: scope-bound, else the autograd
    node's retained mapping (generated backward nodes).

    Returns a payload containing ``raw_name`` and ``attributes``.  An optional
    ``reported_raw_name`` lets a compatibility implementation expose the
    established identity of an equivalent native operator.
    """
    pending = _pending_op_attributes.get()
    if pending is not None:
        return deepcopy(pending)
    current_node = getattr(torch._C, "_current_autograd_node", None)
    node = current_node() if current_node is not None else None
    if node is None or _OP_ATTRIBUTES_METADATA_KEY not in node.metadata:
        return None
    return deepcopy(node.metadata[_OP_ATTRIBUTES_METADATA_KEY])


def retain_op_attributes(result: torch.Tensor, attributes: dict[str, Any], *, raw_name: str) -> None:
    """Keep attribute evidence on the forward autograd node for its backward."""
    grad_fn = getattr(result, "grad_fn", None)
    if grad_fn is not None:
        grad_fn.metadata[_OP_ATTRIBUTES_METADATA_KEY] = {
            "raw_name": raw_name,
            "attributes": deepcopy(attributes),
        }


def retain_backward_facts(
    result: torch.Tensor, facts: dict[str, Any], *, source: torch.Tensor | None = None
) -> tuple[str, ...] | None:
    """Attach evidence to the native node, or return observed node names for diagnosis."""
    pending = [result.grad_fn]
    seen = {}
    boundary = None if source is None else source.grad_fn
    while pending:
        node = pending.pop()
        if node is None or node is boundary or node in seen:
            continue
        seen[node] = None
        if node.name() == "GeneratedBackwardFor__c10d_functional_all_to_all_single_defaultBackward" or (
            source is not None
            and getattr(getattr(node, "_forward_cls", None), "__module__", "") == "spmd_types._collectives"
            and node.name() == "_AllToAllUnevenBackward"
        ):
            node.metadata[_PROOF_METADATA_KEY] = _copy_facts(facts)
            return None
        # wait_tensor / wrapping nodes can sit above the real collective node.
        # Stop at the first native collective; do not attach to an older input.
        pending.extend(function for function, _index in node.next_functions if function is not None)
    names = []
    for node in seen:
        owner = getattr(node, "_forward_cls", None) or type(node)
        name = f"{owner.__module__}.{node.name()}"
        if name not in names:
            names.append(name)
        if len(names) == 8:
            break
    return tuple(names)


def _active_exchange_facts() -> dict[str, Any] | None:
    facts = _exchange_facts.get()
    if facts is not None:
        return _copy_facts(facts)
    current_node = getattr(torch._C, "_current_autograd_node", None)
    node = current_node() if current_node is not None else None
    if node is None or _PROOF_METADATA_KEY not in node.metadata:
        return None
    facts = _copy_facts(node.metadata[_PROOF_METADATA_KEY])
    if "a2a_proof" in facts:
        proof = facts["a2a_proof"]
        proof["direction"] = "combine" if proof["direction"] == "dispatch" else "dispatch"
    for name in ("send_rows", "recv_rows"):
        if name in facts and not _uniform_matrix(facts[name]):
            facts[name] = [list(column) for column in zip(*facts[name], strict=True)]
    input_shapes = facts.pop("rank_input_shapes", None)
    output_shapes = facts.pop("rank_output_shapes", None)
    if output_shapes is not None:
        facts["rank_input_shapes"] = output_shapes
    if input_shapes is not None:
        facts["rank_output_shapes"] = input_shapes
    return facts


def _buffer_relation(primitive, inputs, outputs, group, capture_rank):
    if primitive == "c10d.allreduce_.default":
        return "inplace"
    if primitive in {"_c10d_functional.all_reduce.default", _FUNCTIONAL_AG, _FUNCTIONAL_RS}:
        return "distinct"
    # This field describes every participant. A single rank's alias observation
    # cannot prove that other ranks also placed their shard in the output.
    if group is None or len(group) != 1 or len(inputs) != 1 or len(outputs) != 1:
        return "distinct"
    source, target = inputs[0], outputs[0]
    if source.dtype != target.dtype or source.untyped_storage()._cdata != target.untyped_storage()._cdata:
        return "distinct"
    if primitive == "c10d._allgather_base_.default":
        expected_offset = target.storage_offset() + group.index(capture_rank) * source.numel()
        if source.storage_offset() == expected_offset:
            return "same_region"
    elif len(group) == 1 and source.storage_offset() == target.storage_offset():
        return "same_region"
    return "distinct"


def _dtensor_exchange_facts(func, args, kwargs, operands, result, group: list[int]) -> dict[str, Any]:
    """Prove uniform packets from the native shard-dimension transpose."""
    source = operands.inputs[0]
    src_dim = _schema_argument(func, args, kwargs, "gather_dim")
    dst_dim = _schema_argument(func, args, kwargs, "shard_dim")
    if type(src_dim) is not int or type(dst_dim) is not int:
        raise ValueError("DTensor A2A requires integer shard dimensions")
    if source.ndim == 0 or result.ndim != source.ndim:
        raise ValueError("DTensor A2A requires equal-rank non-scalar tensors")
    if not -source.ndim <= src_dim < source.ndim or not -source.ndim <= dst_dim < source.ndim:
        raise ValueError("DTensor gather/shard axis is outside the tensor rank")
    src_dim, dst_dim = src_dim % source.ndim, dst_dim % source.ndim
    if src_dim == dst_dim:
        raise ValueError("DTensor A2A requires distinct source and destination shard dimensions")
    size = len(group)
    if (
        source.numel() % size
        or result.shape[src_dim] != source.shape[src_dim] * size
        or result.shape[dst_dim] * size != source.shape[dst_dim]
        or any(
            result.shape[axis] != source.shape[axis] for axis in range(source.ndim) if axis not in {src_dim, dst_dim}
        )
    ):
        raise ValueError("DTensor A2A shape contradicts the native shard-dimension transpose")
    # Every peer receives the source shard with its own equal head chunk. The
    # same proof applies to the autograd call with src/dst reversed.
    rows = _uniform_rows(size, source.numel() // size)
    return {
        "source": "native_dtensor_shard_dim_alltoall_v1",
        "uniform_across_ranks": True,
        "send_rows": rows,
        "recv_rows": rows,
        "rank_input_shapes": [tuple(source.shape)] * size,
        "rank_output_shapes": [tuple(result.shape)] * size,
    }


def native_collective_facts(func, args, kwargs, operands, result) -> dict[str, Any] | None:
    """Deliver facts, with missing inputs explicit rather than inferred defaults."""
    primitive = str(func)
    if primitive not in _SUPPORTED:
        return None
    from torchtitan_simulator.capture.comm_events import _resolve_comm_ranks, get_active_recorder

    capture_rank = dist.get_rank() if dist.is_initialized() else None
    groups = _resolve_comm_ranks(operands.group)
    recorder = get_active_recorder()
    if recorder is not None and capture_rank is not None:
        group = recorder.ordered_group(groups, capture_rank)
    else:
        matching = [row for row in groups if capture_rank in row]
        group = list(matching[0]) if len(matching) == 1 else None
    outputs = (result,) if operands.outputs is None else operands.outputs
    dense = all(tensor.layout == torch.strided and tensor.is_contiguous() for tensor in (*operands.inputs, *outputs))
    facts: dict[str, Any] = {
        "schema_version": 2,
        "primitive": primitive,
        "capture_rank": capture_rank,
        "ordered_group": group,
        "source": "native_collective_contract_v1",
        "tensor_contract": {
            "dense": dense,
            "uniform_across_ranks": primitive not in _A2A,
            "source": "native_collective_contract_v1",
        },
        "buffer_relation": _buffer_relation(primitive, operands.inputs, outputs, group, capture_rank),
    }
    missing = []
    if capture_rank is None:
        missing.append("capture_rank")
    if group is None:
        missing.append("ordered_group")
    if primitive in {_FUNCTIONAL_AG, _FUNCTIONAL_RS}:
        group_size = _schema_argument(func, args, kwargs, "group_size")
        # The native overload packs equal shards along dimension zero. A wrapper
        # may subsequently unpack them along a different model dimension.
        shard, full = (operands.inputs[0], result) if primitive == _FUNCTIONAL_AG else (result, operands.inputs[0])
        if type(group_size) is not int or group_size < 1 or (group is not None and group_size != len(group)):
            missing.append("group_size")
        elif shard.ndim < 1 or full.shape != (shard.shape[0] * group_size, *shard.shape[1:]):
            missing.append("tensor_contract.uniform_across_ranks")
        facts["tensor_contract"]["uniform_across_ranks"] = not missing
    if primitive in {"c10d._allgather_base_.default", "c10d._reduce_scatter_base_.default"} and group is not None:
        # The c10d overload returns a work object; the buffers are the native operands.
        source, target = operands.inputs[0], outputs[0]
        shard, full = (source, target) if primitive == "c10d._allgather_base_.default" else (target, source)
        if shard.ndim < 1 or full.shape != (shard.shape[0] * len(group), *shard.shape[1:]):
            missing.append("tensor_contract.uniform_across_ranks")
            facts["tensor_contract"]["uniform_across_ranks"] = False
    if primitive in {
        "c10d.allreduce_.default",
        "_c10d_functional.all_reduce.default",
        "c10d._reduce_scatter_base_.default",
        _FUNCTIONAL_RS,
    }:
        value = _schema_argument(func, args, kwargs, "reduce_op")
        if primitive in {"_c10d_functional.all_reduce.default", _FUNCTIONAL_RS}:
            # This schema takes a native string literal; legacy c10d takes a TorchBind enum.
            operation = value.upper() if value in _FUNCTIONAL_REDUCTIONS else None
            source = "native_functional_reduce_op_v1"
        else:
            operation = reduction_name(value)
            source = "installed_torch_named_reduceop_v1"
        pre_scale: float | None = 1.0
        if operation == "PREMUL_SUM":
            observed = _rs_pre_scale.get() if primitive == "c10d._reduce_scatter_base_.default" else None
            if observed is not None and outputs[0] is observed[0] and operands.inputs[0] is observed[1]:
                pre_scale = observed[2]
                source = "native_reduceop_factor_v1"
                facts["source"] = source
            else:
                pre_scale = None
                missing.append("reduction.pre_scale")
        facts["reduction"] = {
            "operation": operation,
            "pre_scale": pre_scale,
            "post_scale": 1.0,
            "scale_implemented_by_nodes": False,
            "source": source,
        }
        if operation is None:
            missing.append("reduction.operation")
    if primitive in _A2A:
        exchange = (
            _dtensor_exchange_facts(func, args, kwargs, operands, result, group)
            if primitive == _DTENSOR_A2A and group is not None
            else _active_exchange_facts()
        )
        if exchange is None:
            if primitive == "c10d.alltoall_.default":
                # A rank-local list establishes neither remote chunks nor their buffer relation.
                return None
            missing.append("a2a_full_group_split_facts")
        else:
            uniform = exchange.pop("uniform_across_ranks", False)
            facts.update(exchange)
            # Autograd has already reversed the direction. Count one EP domain,
            # including self, without expanding the balanced proof into peer rows.
            proof = exchange.get("a2a_proof")
            if proof is not None and proof.get("kind") == "torchtitan_balanced_ep_v1":
                assignments = sum(proof["num_tokens_per_rank"]) * proof["top_k"]
                facts["moe_uniform"] = ("uniform_moe_v1", proof["direction"], assignments, 0)
            facts["tensor_contract"] = {
                **facts["tensor_contract"],
                "uniform_across_ranks": uniform,
                "source": exchange.get("source", facts["source"]),
            }
    if missing:
        facts["unresolved_fields"] = missing
    return facts
