# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""L0 op-level capture via TorchDispatchMode.

Dependencies are keyed by tensor identity. View/base aliases additionally
share a mutation frontier so writes such as FSDP ``chunk_cat(..., out=view)``
remain visible when a later collective reads the base flat buffer.
"""

from __future__ import annotations

import itertools
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode

from torchtitan_simulator.capture.checkpoint_execution import current_execution_kind
from torchtitan_simulator.capture.op_mapping import is_metadata_view_op, to_canonical_op_type
from torchtitan_simulator.capture.operator_arguments import operator_attributes
from torchtitan_simulator.capture.tensor_semantics import attach_tensor_semantics
from torchtitan_simulator.capture.tensor_utils import dtype_to_str, tensor_volume_bytes, to_tensor_meta
from torchtitan_simulator.compat.torchao_capture import mx_matmul_types
from torchtitan_simulator.ir.op_node import OpNode
from torchtitan_simulator.memory.records import (
    AutogradSavedTensorEvent,
    CheckpointBoundaryEvent,
    RawMemoryEvent,
    TensorRef,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from torchtitan_simulator.capture.comm_events import CommEvent
    from torchtitan_simulator.capture.module_path import ModulePathTracker
    from torchtitan_simulator.ir.tensor_meta import TensorMeta

_MX_MATMUL_OPS = frozenset((torch.ops.aten.mm.default, torch.ops.aten.bmm.default, torch.ops.aten._grouped_mm.default))

_id_counter = itertools.count(1)
_seq_counter = itertools.count()
_memory_event_counter = itertools.count()

_host_only_work: ContextVar[bool] = ContextVar("torchtitan_simulator_host_only_work", default=False)


_MIXED_PRECISION_PROJECTIONS = frozenset(
    {
        "aten.mm.default",
        "aten.bmm.default",
        "aten.matmul.default",
        "aten.addmm.default",
    }
)


def _mixed_precision_compute(raw_op_type: str, args: tuple[Any, ...]) -> str | None:
    """Compute-precision fact for mixed-dtype projections under autocast.

    The parameter view (FSDP2 ``param_dtype``) is the autocast target, so when
    matmul operands mix master float32 activations with bf16 parameter views the
    real kernel computes in the narrower dtype. Returns None when operands are
    uniform (no ambiguity) or the mix is not the master-vs-view pattern.
    """
    tensors = [arg for arg in args if isinstance(arg, torch.Tensor) and arg.is_floating_point() and arg.dim() >= 1]
    if len(tensors) < 2:
        return None
    dtypes = {str(tensor.dtype).removeprefix("torch.") for tensor in tensors}
    if len(dtypes) < 2 or "bfloat16" not in dtypes or "float32" not in dtypes:
        return None
    return "bfloat16"


@contextmanager
def host_only_work():
    """Execute host-side bookkeeping without recording device-graph facts.

    Production runs host-offload bookkeeping (sparse gradient accumulation,
    host clipping rescale, SparseAdam state materialization) on CPU tensors
    outside the device graph; the meta twins keep the same split by
    suppressing L0 and memory recording in here. Outside an active capture
    the flag is inert -- the ops simply dispatch normally.
    """
    token = _host_only_work.set(True)
    try:
        yield
    finally:
        _host_only_work.reset(token)


_attention_geometry: ContextVar[tuple[str, dict[str, Any]] | None] = ContextVar("attention_geometry", default=None)


@contextmanager
def capture_attention_geometry(primitive: str, **facts: Any) -> Iterator[None]:
    """Record host-known attention facts on exactly one native operator kind."""
    token = _attention_geometry.set((primitive, facts))
    try:
        yield
    finally:
        _attention_geometry.reset(token)


def _smla_host_geometry(func: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """Read document lengths carried from the host metadata builder."""
    bound = dict(kwargs)
    for index, argument in enumerate(func._schema.arguments):
        if index < len(args):
            bound[argument.name] = args[index]

    def lengths(bank: str) -> tuple[int, ...] | None:
        used = getattr(bound.get(f"seqused_{bank}"), "_sim_host_attention_values", None)
        if used is not None:
            return used
        offsets = getattr(bound.get(f"cu_seqlens_{bank}"), "_sim_host_attention_values", None)
        if offsets is None:
            return None
        return tuple(right - left for left, right in itertools.pairwise(offsets))

    fields = {
        "query_lens": "q",
        "kv_lens": "ori_kv",
        "compressed_lens": "cmp_kv",
    }
    return {name: value for name, bank in fields.items() if (value := lengths(bank)) is not None}


@contextmanager
def annotate_active_capture_events(provenance: str) -> Iterator[None]:
    """Annotate dispatch events of the active capture, if any.

    Compat seams that run inside the runner's framework scopes (gradient
    clipping, the optimizer step) use this to label work whose provenance
    the runner cannot name, e.g. the host-sparse dense correction rescale.
    Outside an active capture the context is inert.
    """
    capture = _active_capture
    if capture is None:
        yield
        return
    with capture.annotate_dispatch_events(provenance):
        yield


def record_host_boundary(sources, derived: torch.Tensor) -> None:
    """Register explicit cross-boundary data dependencies.

    Host-only bookkeeping (see :func:`host_only_work`) is suppressed from the
    graph, so the tensors it produces -- sparse index/value rows, host norm
    squares -- would otherwise reach their device consumers producer-less.
    This records the device-side tensors the host value was derived from
    (the backward gradient rows, the clip coefficient) so predecessors
    resolve across the boundary and the O-phase update stays connected to
    the backward that fed it (PR #19 review). No-op outside an active
    capture.
    """
    capture = _active_capture
    if capture is None:
        return
    derived_id = capture.tensor_id(derived)
    parents = capture._boundary_parents.setdefault(derived_id, set())
    for source in sources:
        if source is not None:
            parents.add(capture.tensor_id(source))


def _next_op_id() -> int:
    return next(_id_counter)


def _flatten_tensors(value: Any, *, localize_dtensor: bool = True) -> list[torch.Tensor]:
    """Recursively extract all tensors from nested lists/tuples/dicts.

    PyTorch operator arguments can nest tensors inside dicts (e.g. some
    custom ops pass ``{"mask": tensor}``), so we recurse into dict values
    too -- otherwise those tensors are missed, breaking producer/consumer
    edge construction and producing incomplete IR dependencies. DTensors are
    localized by default because dependency and memory tracking are per-rank;
    callers may retain them to read logical global metadata instead.
    Sparse-layout tensors are skipped: their storage identity is not
    accessible (SparseTensorImpl), and in production they carry host-side
    facts that never belong to the per-device graph. Only their dense
    index/value operands participate in tracking.
    """
    tensors: list[torch.Tensor] = []

    from torch.distributed.tensor import DTensor

    if isinstance(value, DTensor):
        if localize_dtensor:
            local_tensor = getattr(value, "_local_tensor", None)
            tensors.append(local_tensor if isinstance(local_tensor, torch.Tensor) else value.to_local())
        else:
            tensors.append(value)
    elif isinstance(value, torch.Tensor):
        if value.layout is torch.strided:
            tensors.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            tensors.extend(_flatten_tensors(item, localize_dtensor=localize_dtensor))
    elif isinstance(value, (list, tuple)):
        for item in value:
            tensors.extend(_flatten_tensors(item, localize_dtensor=localize_dtensor))
    return tensors


def _schema_mutated_tensors(
    func: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> list[torch.Tensor]:
    """Return tensor arguments marked writable by the operator schema."""
    schema = getattr(func, "_schema", None)
    if schema is None:
        return []

    mutated: list[torch.Tensor] = []
    # c10d's legacy schemas omit alias annotations for their explicit output
    # buffers. Record the native write contract, including void Work returns.
    if str(func).startswith("c10d."):
        from torchtitan_simulator.capture.op_mapping import communication_primitive

        if communication_primitive(str(func)) is not None:
            mutated.extend(_flatten_tensors(args[0]))
    for index, argument in enumerate(schema.arguments):
        alias_info = getattr(argument, "alias_info", None)
        if alias_info is None or not alias_info.is_write:
            continue
        value = args[index] if index < len(args) else kwargs.get(argument.name)
        mutated.extend(_flatten_tensors(value))
    return mutated


@dataclass(slots=True)
class _RawEvent:
    op_id: int
    raw_op_type: str
    op_type: str
    inputs: list[TensorMeta]
    outputs: list[TensorMeta]
    predecessors: list[int]
    module_path: str = ""
    phase: str = "forward"
    execution_kind: str = "original_forward"
    group_name: str = ""
    raw_group_name: str = ""
    comm_dim: str = ""
    comm_ranks: Sequence[Sequence[int]] = ()
    group_key: str | None = None
    seq_idx: int = 0
    pp_stage: int = -1
    pp_mb_idx: int = -1
    # Fine-grained compute-graph class (mirrors
    # torch.distributed.pipelining.schedules._ComputationType):
    # "F" forward, "B" full backward, "I" input-grad only, "W" weight-grad
    # only, "F_RECOMPUTE" recompute forward, "OPTIMIZER". For non-PP steps
    # this derives from `phase` (F/B/OPTIMIZER). Used by build_step_graphs
    # to bucket L0 ops into per-(stage, comp_type) StepGraphs instead of
    # the coarse forward/backward/optimizer triple.
    comp_type: str = "F"
    # FSDP sharding state active when this op ran ("SHARDED"/"UNSHARDED"/"NA").
    fsdp_state: str = "NA"
    tensor_shape_scope: str = "local"
    # Non-tensor operator arguments (for example layout and head count on a
    # fused attention kernel). They become OpNode.attrs.
    attrs: dict[str, Any] | None = None
    extra_annotations: dict[str, Any] | None = None


def _to_tensor_ref(
    tensor: torch.Tensor,
    name: str,
    tensor_id: int,
    *,
    alias_of: int | None = None,
    storage_key: str = "",
    storage_bytes: int = 0,
) -> TensorRef:
    dtype = dtype_to_str(tensor.dtype)
    shape = tuple(int(d) for d in tensor.shape)
    return TensorRef(
        tensor_id=tensor_id,
        name=name,
        shape=shape,
        dtype=dtype,
        device=str(tensor.device),
        num_bytes=tensor_volume_bytes(shape, dtype),
        requires_grad=tensor.requires_grad,
        alias_of=alias_of,
        storage_key=storage_key,
        storage_bytes=storage_bytes,
    )


def _balanced_group_offsets_from_proof(
    events: list[_RawEvent],
    args: tuple[Any, ...],
    result: Any,
) -> tuple[int, ...] | None:
    """Derive ``aten._grouped_mm`` offs ends from the certified balanced-EP facts.

    Meta captures carry no tensor values, so the offs ends cannot be read at
    dispatch time. Two certified fact sources exist: the dispatcher
    instrumentation (``torchtitan_balanced_ep_v1``) and the router forward
    hooks (``debug_round_robin_balanced_v1``), both proving that expert ids
    are the round-robin balanced assignment. That fixes the per-expert token
    counts: the ends are the cumulative balanced split of the routed
    assignments. The fact is recorded with that provenance rather than
    guessed from shapes alone: a proof with any other geometry (multi-rank
    EP groups, mismatched assignments) keeps the node unfactored.
    """
    tensors = [value for value in args if isinstance(value, torch.Tensor)]
    if len(tensors) < 2:
        return None
    lhs, rhs = tensors[0], tensors[1]
    count: int | None
    rows: int | None
    if len(lhs.shape) == 2 and len(rhs.shape) == 3:
        rows, count = lhs.shape[0], rhs.shape[0]
    elif len(lhs.shape) == 2 and len(rhs.shape) == 2 and isinstance(result, torch.Tensor) and len(result.shape) == 3:
        rows, count = lhs.shape[1], result.shape[0]
    else:
        return None
    if not rows or not count:
        return None
    proof = None
    from torchtitan_simulator.compat.routing import certified_balanced_proofs

    for candidate in certified_balanced_proofs():
        if not candidate.get("all_routers_force_load_balance"):
            continue
        experts = candidate.get("num_experts")
        if type(experts) is not int or experts != count:
            continue
        kind = candidate.get("kind")
        if kind == "torchtitan_balanced_ep_v1":
            group = candidate.get("ordered_group") or []
            per_rank = candidate.get("num_tokens_per_rank") or []
            top_k = candidate.get("top_k")
            if len(group) != 1 or not per_rank or type(top_k) is not int:
                continue
            if per_rank[0] * top_k != rows:
                continue
        elif kind == "debug_round_robin_balanced_v1":
            assignments = candidate.get("assignments")
            if type(assignments) is not int or assignments != rows:
                continue
        else:
            continue
        proof = candidate
        break
    if proof is None:
        return None
    quotient, remainder = divmod(rows, experts)
    counts = [quotient + 1] * remainder + [quotient] * (experts - remainder)
    ends: list[int] = []
    running = 0
    for value in counts:
        running += value
        ends.append(running)
    return tuple(ends)


class OpDispatchCapture(TorchDispatchMode):
    """Records one L0 op stream. Usage::

    capture = OpDispatchCapture()
    with capture:
        out = model(x)
        out.sum().backward()
    nodes = capture.build_nodes()
    """

    def __init__(
        self,
        module_path_tracker: ModulePathTracker | None = None,
        phase_provider: Callable[[], str] | None = None,
        record_memory: bool = True,
    ) -> None:
        super().__init__()
        self.module_path_tracker = module_path_tracker
        self.phase_provider = phase_provider
        self.record_memory = record_memory
        self._events: list[_RawEvent] = []
        self._memory_events: list[RawMemoryEvent] = []
        self._initial_memory_tensors: list[TensorRef] = []
        self._checkpoint_boundary_events: list[CheckpointBoundaryEvent] = []
        self._autograd_saved_tensor_events: list[AutogradSavedTensorEvent] = []
        self._pending_saved_tensor_unpacks: list[int] = []
        self._producer: dict[int, int] = {}
        self._mutation_frontier: dict[int, int] = {}
        self._tensor_identities: dict[int, tuple[weakref.ReferenceType[torch.Tensor], int]] = {}
        self._reused_tensor_ids = itertools.count(1)
        self._storage_identities: dict[int, tuple[StorageWeakRef, str]] = {}
        self._storage_generations = itertools.count()
        self._saved_value_ids: dict[tuple, int] = {}
        self._value_aliases: dict[int, int] = {}
        self._saved_tensor_unpack_aliases: dict[int, weakref.ReferenceType[torch.Tensor]] = {}
        self.saved_tensor_unpack_detach_count = 0
        self._storage_mutation_frontier: dict[str, int] = {}
        self._stream_ids: dict[object, int] = {}
        self._stream_frontiers: dict[object, int] = {}
        self._previous_active_capture: OpDispatchCapture | None = None
        self._capture_l0: bool = True  # pass-through when False (duplicate class)
        self._compute_instances: dict[tuple[int, int, str], dict[str, Any]] = {}
        self._dispatch_annotation_scopes: list[str] = []
        self._boundary_parents: dict[int, set[int]] = {}
        self._pending_comm_links: dict[str, CommEvent] = {}  # output storage → first consumer
        # All compute classes on a stage share one representative microbatch.
        # Other microbatches remain pass-through schedule instances.
        self._captured_classes: set[tuple[int, str]] = set()
        self._representative_microbatches: dict[int, int] = {}
        self._class_instance_counts: dict[tuple[int, str], int] = {}
        self._chunk_class_key: tuple[int, str] | None = None
        from torchtitan_simulator.capture.storage_lifetimes import StorageLifetimeTracker

        self._storage_lifetimes = StorageLifetimeTracker()

    def begin_chunk(self, class_key: tuple[int, str]) -> None:
        """Mark the start of one pipeline compute chunk (one
        forward_one_chunk / backward_one_chunk / backward_weight_one_chunk
        call). `class_key = (pp_stage, comp_type)`. Capture each compute class
        from the stage's first forward microbatch so its backward inputs
        remain paired. Other microbatches pass through while contributing
        instance counts for L2. Pairs with `end_chunk`."""
        from torchtitan_simulator.meta_env import _pp_context

        stage, comp_type = class_key
        microbatch = int(_pp_context.get("mb_idx", 0))
        if comp_type == "F":
            self._representative_microbatches.setdefault(stage, microbatch)
        if stage not in self._representative_microbatches:
            raise ValueError(f"Cannot capture {class_key} without a paired forward microbatch")
        self._chunk_class_key = class_key
        self._class_instance_counts[class_key] = self._class_instance_counts.get(class_key, 0) + 1
        self._capture_l0 = (
            microbatch == self._representative_microbatches[stage] and class_key not in self._captured_classes
        )
        if self._capture_l0:
            self._captured_classes.add(class_key)

    def end_chunk(self) -> None:
        """Mark the end of a compute chunk. Restores L0 capture so that
        inter-chunk communication / the optimizer phase (which run outside
        any chunk) are still recorded, matching the pre-existing behavior."""
        self._capture_l0 = True
        self._chunk_class_key = None

    def compute_instance_events(self) -> list[dict[str, Any]]:
        """Return non-pipeline instance spans independently of L1 templates."""
        return list(self._compute_instances.values())

    def release_operator_tracking(self) -> None:
        """Release capture-only indices once nodes and instance spans are built."""
        self._events.clear()
        self._stream_ids.clear()
        self._stream_frontiers.clear()
        self._producer.clear()
        self._mutation_frontier.clear()
        self._storage_mutation_frontier.clear()
        self._tensor_identities.clear()
        self._value_aliases.clear()
        self._saved_tensor_unpack_aliases.clear()
        self._pending_comm_links.clear()
        self._boundary_parents.clear()

    @contextmanager
    def suspend_recording(self) -> Iterator[None]:
        """Temporarily execute dispatches without adding capture events."""
        previous = self._capture_l0
        self._capture_l0 = False
        try:
            yield
        finally:
            self._capture_l0 = previous

    @contextmanager
    def annotate_dispatch_events(self, provenance: str) -> Iterator[None]:
        """Label framework work without discarding graph or memory events."""
        self._dispatch_annotation_scopes.append(provenance)
        try:
            yield
        finally:
            self._dispatch_annotation_scopes.pop()

    @property
    def class_instance_counts(self) -> dict[tuple[int, str], int]:
        """Per-class instance counts (number of microbatches that executed
        each captured template). Consumed by the L2 schedule builder to
        instantiate StepInstances for every microbatch."""
        return self._class_instance_counts

    def __torch_dispatch__(self, func, types, args: tuple[Any, ...] = (), kwargs=None):
        kwargs = kwargs or {}
        if not _host_only_work.get() and func in _MX_MATMUL_OPS and types:
            for tensor_type in types:
                if issubclass(tensor_type, mx_matmul_types()):
                    # The subclass dispatches the real NPU kernel, so capture only that inner operation.
                    # Calling self.__enter__ would reset active capture and close storage tracking on exit.
                    TorchDispatchMode.__enter__(self)
                    try:
                        return tensor_type.__torch_dispatch__(func, types, args, kwargs)
                    finally:
                        TorchDispatchMode.__exit__(self, None, None, None)
        if _host_only_work.get():
            # Host-side bookkeeping executes structurally but never enters
            # the captured device graph (see host_only_work).
            return func(*args, **kwargs)
        if self.record_memory and self._capture_l0:
            self._storage_lifetimes.poll()
        if self._capture_l0 and func is torch.ops.aten.detach.default:
            source = args[0]
            pending = self._saved_tensor_unpack_aliases.pop(id(source), None)
            if pending is not None and pending() is source:
                # SavedVariable restores autograd metadata by detaching the
                # exact object returned by our unpack hook. The restored value
                # has a new identity, so a subsequent model detach is retained.
                result = func(*args, **kwargs)
                source_id, result_id = self.tensor_id(source), self.tensor_id(result)
                while source_id in self._value_aliases:
                    source_id = self._value_aliases[source_id]
                if result_id != source_id:
                    self._value_aliases[result_id] = source_id
                self.saved_tensor_unpack_detach_count += 1
                return result
        mutated_inputs = _schema_mutated_tensors(func, args, kwargs) if self._capture_l0 else []
        # Sparse-layout operands cannot enter mutation/storage tracking for
        # the same reason as _flatten_tensors skips them.
        mutated_inputs = [tensor for tensor in mutated_inputs if tensor.layout is torch.strided]
        result = func(*args, **kwargs)
        from torchtitan_simulator.capture.native_transport import (
            record_native_transport,
            transport_dependencies,
            transport_operands,
        )

        if not self._capture_l0:
            return result

        flat_inputs = _flatten_tensors(args) + _flatten_tensors(tuple(kwargs.values()))
        flat_outputs = _flatten_tensors(result if isinstance(result, (tuple, list)) else (result,))
        # Void-returning mutable operators (including fused AdamW) still write
        # real operands. Expose those values to memory and producer tracking.
        output_ids = {id(tensor) for tensor in flat_outputs}
        flat_outputs.extend(tensor for tensor in mutated_inputs if id(tensor) not in output_ids)
        annotations: dict[str, Any] = {}
        from torchtitan_simulator.capture.optimizer import parameter_update_annotations

        annotations.update(parameter_update_annotations(str(func), mutated_inputs))
        if self._dispatch_annotation_scopes:
            annotations["framework_scopes"] = list(self._dispatch_annotation_scopes)
        # AdamW inputs use schema order for its six list roles; keep generic
        # tensor occurrence bindings in that same order after normalization.
        attribute_kwargs = kwargs
        if str(func) == "aten._fused_adamw_.default":
            attribute_kwargs = {
                argument.name: kwargs[argument.name] for argument in func._schema.arguments if argument.name in kwargs
            }
        attrs = operator_attributes(func, args, attribute_kwargs)
        if str(func) in _MIXED_PRECISION_PROJECTIONS:
            compute_precision = _mixed_precision_compute(str(func), args)
            if compute_precision is not None:
                # Autocast semantics: FSDP2 materializes the bf16 parameter view
                # while the captured activation stream keeps master fp32; the
                # real kernel computes in the parameter-view dtype. Record the
                # fact explicitly so the cost model never guesses precision.
                attrs["compute_precision"] = compute_precision
        from torchtitan_simulator.capture.operator_arguments import grouped_mm_group_offsets

        attrs.update(grouped_mm_group_offsets(func, args, kwargs or {}))
        if str(func) in {"aten._grouped_mm.default", "aten._grouped_mm"} and "group_offsets" not in attrs:
            offsets = _balanced_group_offsets_from_proof(self._events, args, result)
            if offsets is not None:
                attrs["group_offsets"] = offsets
        if str(func) == "aten._grouped_mm.default":
            from torchtitan_simulator.capture.grouped_matmul import grouped_matmul_attributes

            # Meta tensors carry no data: the MotVLA compat seam retains the
            # EP-balanced expert sizes on the offsets tensor and the dispatch
            # promotes them to a node attr the cost model can consume.
            attrs.update(grouped_matmul_attributes(args, kwargs))
        geometry = _attention_geometry.get()
        if geometry is not None and str(func) == geometry[0]:
            attrs["attention_geometry"] = tuple(sorted(geometry[1].items()))
        elif str(func) in (
            "cann_ops_transformer.sparse_flash_mla.default",
            "cann_ops_transformer.sparse_flash_mla_grad.default",
        ):
            host_geometry = _smla_host_geometry(func, args, kwargs)
            if host_geometry:
                attrs["attention_geometry"] = tuple(sorted(host_geometry.items()))
        if str(func) == "aten._fused_adamw_.default":
            from torchtitan_simulator.capture.optimizer import bind_fused_adamw_inputs, optimizer_annotations

            binding = bind_fused_adamw_inputs(func, args, kwargs)
            # Canonical schema order also covers calls using reordered keyword arguments.
            flat_inputs = _flatten_tensors(binding.tensors)
            attrs.update(binding.attributes())
            annotations.update(optimizer_annotations(list(binding.tensor_lists[0])))
        operands = transport_operands(func, args)
        source_op_id = self.producer_op(operands.inputs[0]) if operands is not None else None
        from torchtitan_simulator.capture.collective_facts import native_collective_facts

        collective_facts = (
            native_collective_facts(func, args, kwargs, operands, result) if operands is not None else None
        )
        if operands is not None:
            attrs.update(operands.attributes())
        if collective_facts is not None:
            attrs["collective_facts"] = collective_facts
        from torchtitan_simulator.capture.collective_facts import active_op_attributes

        op_attribute_payload = active_op_attributes()
        recorded_raw_name = str(func)
        if op_attribute_payload and op_attribute_payload.get("raw_name") == str(func):
            for key, value in op_attribute_payload["attributes"].items():
                attrs.setdefault(key, value)
            reported_raw_name = op_attribute_payload.get("reported_raw_name")
            if isinstance(reported_raw_name, str):
                recorded_raw_name = reported_raw_name
        # ``aten.eq.Scalar`` accepts a Python bool, while the predictor's
        # scalar contract is numeric.  0/1 preserves the comparison value and
        # lets the existing Eq adaptor price the node.
        if recorded_raw_name == "aten.eq.Scalar" and type(attrs.get("other")) is bool:
            attrs["other"] = float(attrs["other"])
        if recorded_raw_name == "aten.nonzero.default":
            # ``nonzero_static`` exposes its fixed output contract as schema
            # arguments.  The established aten.nonzero adaptor infers the
            # count from the captured output shape and has no such attrs.
            attrs.pop("size", None)
            attrs.pop("fill_value", None)
        module_path = self.module_path_tracker.current_path() if self.module_path_tracker else ""
        op_id = self._record_event(
            recorded_raw_name,
            flat_inputs,
            flat_outputs,
            module_path,
            mutated_inputs=mutated_inputs,
            attrs=attrs,
            extra_annotations=annotations,
            dependency_flat_inputs=list(transport_dependencies(func, operands)),
        )
        record_native_transport(func, operands, result, captured_op_id=op_id, source_op_id=source_op_id)

        return result

    def expect_saved_tensor_unpack_detach(self, tensor: torch.Tensor) -> None:
        """Identify the hook-owned alias used to restore a differentiable save."""
        if self._capture_l0:
            for local in _flatten_tensors(tensor):
                self._saved_tensor_unpack_aliases[id(local)] = weakref.ref(local)

    def record_synthetic_op(
        self,
        raw_op_type: str,
        inputs: list[torch.Tensor],
        outputs: list[torch.Tensor],
        module_path: str = "",
        *,
        logical_dtensor_shapes: bool = False,
        memory_inputs: list[torch.Tensor] | None = None,
        memory_outputs: list[torch.Tensor] | None = None,
        dependency_inputs: list[torch.Tensor] | None = None,
        operation_input_metas: list[TensorMeta] | None = None,
        operation_output_metas: list[TensorMeta] | None = None,
        attrs: dict[str, Any] | None = None,
        extra_annotations: dict[str, Any] | None = None,
    ) -> int | None:
        """Manually register one synthetic L0 event, as if `raw_op_type` had
        gone through __torch_dispatch__ normally. Used by
        framework residency markers and low-level legacy trace fixtures.
        Native compute and transport operators are recorded by dispatch. Participates in
        the same producer/consumer identity wiring
        and phase tagging as real dispatched events.

        ``logical_dtensor_shapes`` keeps local tensors for dependency and
        memory tracking, but uses DTensor global shapes in the OpNode metadata.
        This is intended for logical fused ops such as optimizer updates.

        ``memory_inputs`` and ``memory_outputs`` may expose additional operands
        to tensor-lifetime tracking without adding them to the logical OpNode.
        ``dependency_inputs`` adds producer edges without changing the op's
        tensor metadata or memory records. ``operation_*_metas`` overrides the
        displayed/costed metadata while retaining ``inputs``/``outputs`` for
        dependency wiring; transport shims use this when wire dtype differs
        from the logical activation dtype.
        ``attrs`` carries non-tensor operator kwargs into ``OpNode.attrs``.
        """
        if not self._capture_l0:
            return None
        logical_input_metas = None
        logical_output_metas = None
        if logical_dtensor_shapes:
            logical_input_metas = [
                to_tensor_meta(tensor, name=f"in_{idx}")
                for idx, tensor in enumerate(_flatten_tensors(inputs, localize_dtensor=False))
            ]
            logical_output_metas = [
                to_tensor_meta(tensor, name=f"out_{idx}")
                for idx, tensor in enumerate(_flatten_tensors(outputs, localize_dtensor=False))
            ]
        if operation_input_metas is not None:
            logical_input_metas = operation_input_metas
        if operation_output_metas is not None:
            logical_output_metas = operation_output_metas
        return self._record_event(
            raw_op_type,
            _flatten_tensors(inputs),
            _flatten_tensors(outputs),
            module_path,
            input_metas=logical_input_metas,
            output_metas=logical_output_metas,
            tensor_shape_scope="global" if logical_dtensor_shapes else "local",
            memory_flat_inputs=(_flatten_tensors(memory_inputs) if memory_inputs is not None else None),
            memory_flat_outputs=(_flatten_tensors(memory_outputs) if memory_outputs is not None else None),
            dependency_flat_inputs=(_flatten_tensors(dependency_inputs) if dependency_inputs is not None else None),
            attrs=attrs,
            extra_annotations=extra_annotations,
        )

    def record_synthetic_ac_cache_hit(
        self,
        raw_op_type: str,
        outputs: Any,
        *,
        module_path: str = "",
    ) -> None:
        """Record a memory-only use of outputs restored by synthetic SAC."""
        self._record_event(
            f"simulator.synthetic_ac_cache_hit[{raw_op_type}]",
            _flatten_tensors(outputs),
            [],
            module_path,
            visible_in_ir=False,
        )

    def record_checkpoint_boundary(
        self,
        checkpoint_id: str,
        inputs: Any,
        outputs: Any,
    ) -> None:
        """Record the tensors crossing one original-forward AC boundary."""
        if not self.record_memory or not self._capture_l0:
            return

        def refs(value: Any, role: str) -> tuple[TensorRef, ...]:
            result: list[TensorRef] = []
            seen: set[int] = set()
            for tensor in _flatten_tensors(value):
                tensor_id = self.tensor_id(tensor)
                if tensor_id in seen:
                    continue
                seen.add(tensor_id)
                result.append(
                    self._memory_ref(
                        tensor,
                        name=f"{role}_{len(result)}",
                        tensor_id=tensor_id,
                    )
                )
            return tuple(result)

        pp_stage = -1
        pp_mb_idx = -1
        comp_type = "F"
        try:
            from torchtitan_simulator.meta_env import _pp_context

            pp_stage = int(_pp_context.get("stage", -1))
            pp_mb_idx = int(_pp_context.get("mb_idx", -1))
            comp_type = str(_pp_context.get("comp_type", "F")) or "F"
        except Exception:
            pass

        self._checkpoint_boundary_events.append(
            CheckpointBoundaryEvent(
                checkpoint_id=checkpoint_id,
                seq_idx=self._memory_events[-1].seq_idx if self._memory_events else -1,
                inputs=refs(inputs, "input"),
                outputs=refs(outputs, "output"),
                pp_stage=pp_stage,
                pp_mb_idx=pp_mb_idx,
                comp_type=comp_type,
            )
        )

    def stream_id(self, stream: object) -> int:
        """Capture-local stream identity; retain objects to avoid Python ID reuse."""
        return self._stream_ids.setdefault(stream, len(self._stream_ids))

    def stream_frontier(self, stream: object) -> tuple[int, ...]:
        """Snapshot only work already submitted on this stream."""
        frontier = self._stream_frontiers.get(stream)
        return (frontier,) if frontier is not None else ()

    def record_stream_wait(
        self,
        stream: object,
        source_frontier: tuple[int, ...],
        *,
        kind: str,
        source_stream_id: int | None,
    ) -> None:
        """A zero-duration join orders future stream work without tensor operands."""
        self._record_event(
            "simulator.stream_wait",
            [],
            [],
            "",
            attrs={"kind": kind, "source_stream_id": source_stream_id},
            extra_annotations={"control_node": True, "zero_duration": True},
            execution_stream=stream,
            control_predecessors=source_frontier,
        )

    def _record_event(
        self,
        raw_op_type: str,
        flat_inputs: list[torch.Tensor],
        flat_outputs: list[torch.Tensor],
        module_path: str,
        *,
        input_metas: list[TensorMeta] | None = None,
        output_metas: list[TensorMeta] | None = None,
        tensor_shape_scope: str = "local",
        memory_flat_inputs: list[torch.Tensor] | None = None,
        memory_flat_outputs: list[torch.Tensor] | None = None,
        dependency_flat_inputs: list[torch.Tensor] | None = None,
        attrs: dict[str, Any] | None = None,
        extra_annotations: dict[str, Any] | None = None,
        mutated_inputs: list[torch.Tensor] | None = None,
        visible_in_ir: bool = True,
        execution_stream: object | None = None,
        control_predecessors: tuple[int, ...] = (),
    ) -> int | None:
        if not self._capture_l0:
            return  # pass-through: duplicate (stage, comp_type) class skips L0 capture
        # Skip the framework metadata-inference forward (DYNAMIC-mode
        # `_compute_outputs` and the FSDP _lazy_init/unshard setup it triggers),
        # which is a shape-inference artifact, not a training microbatch — see
        # meta_env._in_metadata_inference (set around _prepare_forward_infra /
        # _prepare_backward_infra / _compute_outputs).
        try:
            from torchtitan_simulator.meta_env import _in_metadata_inference

            if _in_metadata_inference:
                return
        except Exception:
            pass
        # Metadata aliases execute on the host, not on a device stream. Making
        # them stream submissions would turn an async buffer view into a barrier.
        if execution_stream is None and visible_in_ir and not is_metadata_view_op(raw_op_type):
            from torchtitan_simulator.compat.device import MetaDeviceModule

            device = getattr(torch, "meta", None)
            if isinstance(device, MetaDeviceModule) and any(
                tensor.device.type == "meta" for tensor in (*flat_inputs, *flat_outputs)
            ):
                execution_stream = device.current_stream()
        stream_predecessors = self.stream_frontier(execution_stream) if execution_stream is not None else ()
        input_ids = [self.tensor_id(tensor) for tensor in flat_inputs]
        output_ids = [self.tensor_id(tensor) for tensor in flat_outputs]
        dependency_input_ids = [self.tensor_id(tensor) for tensor in (dependency_flat_inputs or [])]
        alias_frontier_ids = {
            frontier
            for tensor in flat_inputs
            if (frontier := self._mutation_frontier.get(self._alias_root_id(tensor))) is not None
        }
        alias_frontier_ids.update(
            frontier
            for tensor in flat_inputs
            if (frontier := self._storage_mutation_frontier.get(self._storage_identity(tensor)[0])) is not None
        )
        memory_flat_inputs = flat_inputs if memory_flat_inputs is None else memory_flat_inputs
        memory_flat_outputs = flat_outputs if memory_flat_outputs is None else memory_flat_outputs
        memory_input_ids = [self.tensor_id(tensor) for tensor in memory_flat_inputs]
        memory_output_ids = [self.tensor_id(tensor) for tensor in memory_flat_outputs]
        predecessors = sorted(
            {
                predecessor
                for tensor_id in (*input_ids, *dependency_input_ids)
                for predecessor in self._predecessors_for_tensor_id(tensor_id)
            }
            | alias_frontier_ids
            | set(control_predecessors)
            | set(stream_predecessors)
        )
        if input_metas is None:
            input_metas = (
                [to_tensor_meta(t, name=f"in_{i}") for i, t in enumerate(flat_inputs)] if visible_in_ir else []
            )
        if output_metas is None:
            output_metas = (
                [to_tensor_meta(t, name=f"out_{i}") for i, t in enumerate(flat_outputs)] if visible_in_ir else []
            )
        if visible_in_ir and (len(input_metas) != len(flat_inputs) or len(output_metas) != len(flat_outputs)):
            raise ValueError("Logical and local synthetic-op tensor counts must match")

        if visible_in_ir:
            attrs = attach_tensor_semantics(raw_op_type, attrs or {}, input_metas, output_metas)

        op_type = to_canonical_op_type(raw_op_type)
        phase = self.phase_provider() if self.phase_provider else "forward"
        execution_kind = current_execution_kind(phase)

        # Read PP context for this op's stage/mb/comp_type/fsdp_state attribution.
        # `comp_type` is set per-chunk by the patched forward_one_chunk /
        # backward_one_chunk / backward_weight_one_chunk (see meta_env.py).
        # For non-PP steps (no chunk patches run), derive comp_type from phase.
        pp_stage = -1
        pp_mb_idx = -1
        comp_type = ""
        fsdp_state = "NA"
        _pp_context = {}
        try:
            from torchtitan_simulator.meta_env import _pp_context

            pp_stage = int(_pp_context.get("stage", -1))
            pp_mb_idx = int(_pp_context.get("mb_idx", -1))
            comp_type = str(_pp_context.get("comp_type", ""))
            fsdp_state = str(_pp_context.get("fsdp_state", "NA"))
        except Exception:
            pass
        if phase == "optimizer":
            comp_type = "OPTIMIZER"
        elif _pp_context.get("compute_owner"):
            comp_type = str(_pp_context["compute_owner"])
        elif not comp_type or comp_type == "F":
            # Only honor an explicit "F" during forward; otherwise derive from
            # phase so non-PP backward ops are not mislabeled "F" (the default).
            comp_type = "B" if phase == "backward" else "F"

        seq_idx = next(_seq_counter)
        op_id = _next_op_id()
        key = (pp_stage, pp_mb_idx, comp_type)
        instance = self._compute_instances.get(key)
        if instance is None:
            instance = {
                "pp_stage": pp_stage,
                "pp_mb_idx": pp_mb_idx,
                "comp_type": comp_type,
                "start_seq_idx": seq_idx,
            }
            self._compute_instances[key] = instance
        instance["end_seq_idx"] = seq_idx
        if visible_in_ir:
            extra_annotations = dict(extra_annotations or {})
            if self._dispatch_annotation_scopes:
                extra_annotations["framework_scopes"] = list(self._dispatch_annotation_scopes)
            if execution_stream is not None:
                extra_annotations["stream_id"] = self.stream_id(execution_stream)
                extra_annotations["stream_predecessors"] = list(stream_predecessors)
            if control_predecessors:
                extra_annotations["event_predecessors"] = list(control_predecessors)
            candidate = _RawEvent(
                op_id=op_id,
                raw_op_type=raw_op_type,
                op_type=op_type,
                inputs=input_metas,
                outputs=output_metas,
                predecessors=predecessors,
                module_path=module_path,
                phase=phase,
                execution_kind=execution_kind,
                seq_idx=seq_idx,
                pp_stage=pp_stage,
                pp_mb_idx=pp_mb_idx,
                comp_type=comp_type,
                fsdp_state=fsdp_state,
                tensor_shape_scope=tensor_shape_scope,
                attrs=dict(attrs) if attrs is not None else None,
                extra_annotations=(dict(extra_annotations) if extra_annotations is not None else None),
            )
            self._events.append(candidate)
            if execution_stream is not None:
                self._stream_frontiers[execution_stream] = op_id

        if self.record_memory and raw_op_type != "simulator.stream_wait":
            self._memory_events.append(
                RawMemoryEvent(
                    event_id=next(_memory_event_counter),
                    op_id=op_id,
                    seq_idx=seq_idx,
                    raw_op_type=raw_op_type,
                    op_type=op_type,
                    phase=phase,
                    execution_kind=execution_kind,
                    module_path=module_path,
                    inputs=tuple(
                        self._memory_ref(tensor, name=f"in_{idx}", tensor_id=memory_input_ids[idx])
                        for idx, tensor in enumerate(memory_flat_inputs)
                    ),
                    outputs=tuple(
                        self._memory_ref(tensor, name=f"out_{idx}", tensor_id=memory_output_ids[idx])
                        for idx, tensor in enumerate(memory_flat_outputs)
                    ),
                    pp_stage=pp_stage,
                    pp_mb_idx=pp_mb_idx,
                    comp_type=comp_type,
                    mutated_storage_keys=tuple(
                        sorted({self._storage_identity(tensor)[0] for tensor in mutated_inputs or ()})
                    ),
                )
            )

        if self._pending_saved_tensor_unpacks:
            for slot_id in self._pending_saved_tensor_unpacks:
                self._autograd_saved_tensor_events[slot_id].unpack_seq = seq_idx
            self._pending_saved_tensor_unpacks.clear()

        # Resolve pending comm links: if any input tensor was produced by a
        # comm op (e.g. recv/unshard), this op is the dst_entry_op consumer.
        for tensor in flat_inputs:
            storage_key = self._storage_identity(tensor)[0]
            if storage_key in self._pending_comm_links:
                event = self._pending_comm_links.pop(storage_key)
                if not event.dst_entry_op:
                    event.dst_entry_op = op_id

        for tid in output_ids:
            self._producer[tid] = op_id
        for tensor in mutated_inputs or ():
            self._mutation_frontier[self._alias_root_id(tensor)] = op_id
            self._storage_mutation_frontier[self._storage_identity(tensor)[0]] = op_id
        return op_id

    def tensor_id(self, tensor: torch.Tensor) -> int:
        tensor = _flatten_tensors(tensor)[0]
        raw_id = id(tensor)
        identity = self._tensor_identities.get(raw_id)
        if identity is not None and identity[0]() is tensor:
            return identity[1]

        stable_id = raw_id if identity is None else -next(self._reused_tensor_ids)
        self._tensor_identities[raw_id] = (weakref.ref(tensor), stable_id)
        source_id = self._saved_value_ids.get(self._saved_value_key(tensor))
        if source_id is not None and source_id != stable_id:
            self._value_aliases[stable_id] = source_id
        return stable_id

    def _storage_identity(self, tensor: torch.Tensor) -> tuple[str, int]:
        tensor = _flatten_tensors(tensor)[0]
        storage = tensor.untyped_storage()
        pointer = int(storage._cdata)
        identity = self._storage_identities.get(pointer)
        if identity is None or identity[0].expired():
            identity = (StorageWeakRef(storage), f"{pointer}:{next(self._storage_generations)}")
            self._storage_identities[pointer] = identity
        if self.record_memory and self._capture_l0:
            self._storage_lifetimes.register(identity[1], identity[0], storage=storage)
        return identity[1], int(storage.nbytes())

    def _saved_value_key(self, tensor: torch.Tensor) -> tuple:
        tensor = _flatten_tensors(tensor)[0]
        # Storage identifies allocation; layout identifies the saved value.
        # A different view of that storage must keep its own producer.
        return (
            self._storage_identity(tensor)[0],
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.storage_offset(),
            tensor.dtype,
        )

    def _memory_ref(self, tensor: torch.Tensor, name: str, tensor_id: int) -> TensorRef:
        storage_key, storage_bytes = self._storage_identity(tensor)
        return _to_tensor_ref(
            tensor,
            name,
            tensor_id,
            alias_of=self._value_aliases.get(tensor_id),
            storage_key=storage_key,
            storage_bytes=storage_bytes,
        )

    def record_autograd_saved_tensor_pack(self, tensor: torch.Tensor, *, source: str = "autograd") -> int | None:
        """Record a real autograd save without adding a synthetic L0 op."""
        if not self.record_memory or not self._capture_l0:
            return None
        tensor = _flatten_tensors(tensor)[0]
        storage_key, storage_bytes = self._storage_identity(tensor)
        phase = self.phase_provider() if self.phase_provider else "forward"
        execution_kind = current_execution_kind(phase)
        pp_stage = -1
        pp_mb_idx = -1
        comp_type = ""
        try:
            from torchtitan_simulator.meta_env import _pp_context

            pp_stage = int(_pp_context.get("stage", -1))
            pp_mb_idx = int(_pp_context.get("mb_idx", -1))
            comp_type = str(_pp_context.get("comp_type", ""))
        except Exception:
            pass
        slot_id = len(self._autograd_saved_tensor_events)
        saved_id = self.tensor_id(tensor)
        self._saved_value_ids[self._saved_value_key(tensor)] = saved_id
        self._autograd_saved_tensor_events.append(
            AutogradSavedTensorEvent(
                slot_id=slot_id,
                tensor_id=saved_id,
                storage_key=storage_key,
                storage_bytes=storage_bytes,
                num_bytes=tensor.numel() * tensor.element_size(),
                shape=tuple(int(dim) for dim in tensor.shape),
                dtype=dtype_to_str(tensor.dtype),
                pack_seq=(self._memory_events[-1].seq_idx if self._memory_events else -1),
                phase=phase,
                execution_kind=execution_kind,
                module_path=(self.module_path_tracker.current_path() if self.module_path_tracker is not None else ""),
                pp_stage=pp_stage,
                pp_mb_idx=pp_mb_idx,
                comp_type=comp_type,
                source=source,
                release_tracking=True,
            )
        )
        return slot_id

    def record_autograd_saved_tensor_unpack(self, slot_id: int | None) -> None:
        if slot_id is not None and self.record_memory:
            self._pending_saved_tensor_unpacks.append(slot_id)

    def record_autograd_saved_tensor_release(self, slot_id: int | None) -> None:
        """Observe packed-slot destruction separately from its unpack/read."""
        if slot_id is None or not self.record_memory or not self._capture_l0:
            return
        saved = self._autograd_saved_tensor_events[slot_id]
        saved.release_seq = next(_seq_counter)
        if slot_id in self._pending_saved_tensor_unpacks:
            saved.unpack_seq = saved.release_seq
            self._pending_saved_tensor_unpacks = [
                slot for slot in self._pending_saved_tensor_unpacks if slot != slot_id
            ]

    def finalize_autograd_saved_tensors(self) -> None:
        """Anchor unpacks that occur after the final dispatcher-visible op."""
        fallback_seq = (self._memory_events[-1].seq_idx + 1) if self._memory_events else 0
        for slot_id in self._pending_saved_tensor_unpacks:
            self._autograd_saved_tensor_events[slot_id].unpack_seq = fallback_seq
        self._pending_saved_tensor_unpacks.clear()

    def autograd_saved_tensor_events(self) -> list[AutogradSavedTensorEvent]:
        return list(self._autograd_saved_tensor_events)

    def storage_lifetime_events(self):
        return self._storage_lifetimes.records()

    def record_initial_memory_tensors(self, value):
        """Declare actual caller-owned tensors that predate the first op."""
        if self._memory_events:
            raise ValueError("Initial memory inputs must be recorded before the first dispatcher event")
        if not self.record_memory:
            return
        self._initial_memory_tensors = self.memory_tensor_refs(value, name_prefix="initial")

    def memory_tensor_refs(self, value, *, name_prefix: str) -> list[TensorRef]:
        """Snapshot local metadata with the same storage generations as dispatch."""
        from torchtitan_simulator.metadata import iter_metadata_tensors

        tensors = _flatten_tensors(list(iter_metadata_tensors(value)))
        return [
            self._memory_ref(tensor, f"{name_prefix}_{index}", self.tensor_id(tensor))
            for index, tensor in enumerate(tensors)
        ]

    def initial_memory_tensors(self):
        return list(self._initial_memory_tensors)

    def _alias_root_id(self, tensor: torch.Tensor) -> int:
        root = tensor
        seen: set[int] = set()
        while isinstance(base := getattr(root, "_base", None), torch.Tensor):
            raw_id = id(root)
            if raw_id in seen:
                break
            seen.add(raw_id)
            root = base
        return self.tensor_id(root)

    def producer_op(self, tensor: torch.Tensor) -> int | None:
        """Return the op after which the tensor's current value is ready."""
        mutation = self._storage_mutation_frontier.get(self._storage_identity(tensor)[0])
        if mutation is None:
            mutation = self._mutation_frontier.get(self._alias_root_id(tensor))
        if mutation is not None:
            return mutation
        predecessors = self._predecessors_for_tensor_id(self.tensor_id(tensor))
        return next(iter(predecessors)) if len(predecessors) == 1 else None

    def _predecessors_for_tensor_id(self, tensor_id: int) -> set[int]:
        if tensor_id in self._producer:
            return {self._producer[tensor_id]}
        if tensor_id in self._value_aliases:
            return self._predecessors_for_tensor_id(self._value_aliases[tensor_id])
        if tensor_id in self._boundary_parents:
            # Cross-boundary parents are recorded as source tensor ids; the
            # producing op is resolved at query time.
            return {
                producer
                for source_id in self._boundary_parents[tensor_id]
                if (producer := self._producer.get(source_id)) is not None
            }
        return set()

    def __enter__(self) -> OpDispatchCapture:
        super().__enter__()
        global _active_capture
        self._previous_active_capture = _active_capture
        _active_capture = self
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        global _active_capture
        self._storage_lifetimes.close()
        _active_capture = self._previous_active_capture
        super().__exit__(exc_type, exc_val, exc_tb)
        self._storage_identities.clear()
        self._saved_value_ids.clear()
        self._saved_tensor_unpack_aliases.clear()

    def build_nodes(self) -> dict[int, OpNode]:
        """Assemble captured events into load-only OpNode objects."""
        nodes: dict[int, OpNode] = {}
        for event in self._events:
            annotations: dict[str, Any] = {
                "raw_op_type": event.raw_op_type,
                "phase": event.phase,
                "execution_kind": event.execution_kind,
                "is_recompute": event.execution_kind == "recompute",
                # Always stamp comp_type/fsdp_state so build_step_graphs can
                # bucket by (stage, comp_type) regardless of capture order.
                "comp_type": event.comp_type,
                "fsdp_state": event.fsdp_state,
            }
            if event.module_path:
                annotations["module_path"] = event.module_path
            if event.tensor_shape_scope != "local":
                annotations["tensor_shape_scope"] = event.tensor_shape_scope
            if is_metadata_view_op(event.raw_op_type):
                annotations["metadata_view"] = True
            if event.comm_dim:
                annotations["comm_dim"] = event.comm_dim
            if event.group_name:
                annotations["group_name"] = event.group_name
            if event.raw_group_name:
                annotations["raw_group_name"] = event.raw_group_name
            if event.group_key is not None:
                annotations["group_key"] = event.group_key
            if event.comm_ranks:
                annotations["comm_ranks"] = event.comm_ranks
            if event.pp_stage >= 0:
                annotations["pp_stage"] = event.pp_stage
            if event.pp_mb_idx >= 0:
                annotations["pp_mb_idx"] = event.pp_mb_idx
            if event.extra_annotations:
                annotations.update(event.extra_annotations)
            nodes[event.op_id] = OpNode(
                op_id=event.op_id,
                op_type=event.op_type,
                inputs=event.inputs,
                outputs=event.outputs,
                attrs=dict(event.attrs or {}),
                predecessors=list(event.predecessors),
                successors=[],
                annotations=annotations,
                seq_idx=event.seq_idx,
            )
        for op_id, node in nodes.items():
            for pred_id in node.predecessors:
                if pred_id in nodes:
                    nodes[pred_id].successors.append(op_id)

        return nodes

    def apply_comm_groups(self, groups_by_op: dict[int, CommEvent]) -> None:
        """Propagate the resolved communication identity to the captured L0 node."""
        for event in self._events:
            comm = groups_by_op.get(event.op_id)
            if comm is not None:
                event.group_name = event.comm_dim = comm.group_name
                event.raw_group_name = comm.raw_group_name
                event.group_key = comm.group_key

    def sac_position(self):
        return len(self._memory_events), self._memory_events[-1] if self._memory_events else None

    def memory_events(self) -> list[RawMemoryEvent]:
        """Return the captured operator events used by static memory planning."""
        return list(self._memory_events)

    def checkpoint_boundary_events(self) -> list[CheckpointBoundaryEvent]:
        """Return original-forward activation-checkpoint boundary metadata."""
        return list(self._checkpoint_boundary_events)


_active_capture: OpDispatchCapture | None = None


def get_active_capture() -> OpDispatchCapture | None:
    """Returns the `OpDispatchCapture` instance currently inside its `with`
    block (there is at most one active at a time -- one step is captured at
    a time), or `None` if no capture is active. Lets code that has no
    direct reference to the capture instance (for example residency
    nn.Module replacements, which run deep inside a model's forward/backward
    with no capture parameter threaded through) reach it to call
    `record_synthetic_op`."""
    return _active_capture
