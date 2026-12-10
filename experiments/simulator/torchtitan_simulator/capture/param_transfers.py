# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Parameter H2D facts and modeled transfers for native CPUOffloadPolicy captures.

Meta capture cannot record same-device copies (``Tensor.to`` short-circuits on
identical devices), so the sharded-parameter H2D that native CPUOffloadPolicy
issues before every all-gather is invisible in the dispatch graph. The
observer records the real machinery's per-all-gather facts (which parameters,
shard bytes, phase) at the ``foreach_all_gather`` seam — one call equals one
captured all-gather — and the insertion places one modeled ``param_h2d`` op
immediately before each all-gather at the recorded issue position.
"""

from __future__ import annotations

import logging
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import wraps
from importlib import import_module
from typing import TYPE_CHECKING

from torchtitan_simulator.ir.op_node import OpNode

if TYPE_CHECKING:
    from collections.abc import Iterator

    from torchtitan_simulator.ir.workload_graph import WorkloadGraph

_PARAM_OFFLOAD_EVENTS: ContextVar[list[dict] | None] = ContextVar("simulator_param_offload_events", default=None)


@contextmanager
def observe_param_offload(phase_provider) -> Iterator[list[dict]]:
    """Record per-all-gather parameter H2D facts while native CPUOffloadPolicy runs.

    Active only inside the capture window: the warmup iteration and any other
    execution stay unrecorded, so facts align one-to-one with the captured
    all-gather ops. Without offloaded parameters the observer records nothing.
    The phase provider is the capture's own phase source (boundary tracker with
    the PP context override), so facts use the same phase semantics as ops.
    """
    from torch.distributed.fsdp._fully_shard import _fsdp_collectives

    original = _fsdp_collectives.foreach_all_gather
    events: list[dict] = []

    @wraps(original)
    def observe(fsdp_params, group, async_op, all_gather_copy_in_stream, all_gather_stream, device, all_gather_comm):
        offloaded = [fsdp_param for fsdp_param in fsdp_params if getattr(fsdp_param, "offload_to_cpu", False)]
        if offloaded:
            events.append(
                {
                    "phase": phase_provider(),
                    "async_op": bool(async_op),
                    "params": [
                        {
                            "fqn": fsdp_param._param_fqn,
                            "bytes": fsdp_param._sharded_param_data.numel()
                            * fsdp_param._sharded_param_data.element_size(),
                        }
                        for fsdp_param in offloaded
                    ],
                }
            )
        return original(
            fsdp_params, group, async_op, all_gather_copy_in_stream, all_gather_stream, device, all_gather_comm
        )

    # unshard binds the helper by value, so the consumer namespace is patched
    # alongside the implementation module (see _get_device_from_mesh precedent).
    replaced: list[tuple[object, str]] = []
    for owner_name in (
        "torch.distributed.fsdp._fully_shard._fsdp_collectives",
        "torch.distributed.fsdp._fully_shard._fsdp_param_group",
    ):
        owner = import_module(owner_name)
        if getattr(owner, "foreach_all_gather", None) is original:
            replaced.append((owner, owner_name))
    if not replaced:
        raise RuntimeError("foreach_all_gather seam not found; review the native FSDP adapter")
    token = _PARAM_OFFLOAD_EVENTS.set(events)
    try:
        for owner, _ in replaced:
            owner.foreach_all_gather = observe
        yield events
    finally:
        for owner, _ in replaced:
            owner.foreach_all_gather = original
        _PARAM_OFFLOAD_EVENTS.reset(token)


def _common_module_path(fqns: list[str]) -> str:
    modules = [fqn.rsplit(".", 1)[0] if "." in fqn else fqn for fqn in fqns]
    parts = [module.split(".") for module in modules]
    prefix: list[str] = []
    for group in zip(*parts, strict=False):
        if all(part == group[0] for part in group):
            prefix.append(group[0])
        else:
            break
    return ".".join(prefix) if prefix else modules[0]


def insert_param_transfers(workload: WorkloadGraph) -> WorkloadGraph:
    """Place one modeled ``param_h2d`` before each captured all-gather at its real issue position.

    The all-gather op's recorded sequence position already reflects the native
    machinery's issue timing (inline unshard or early prefetch issue), so no
    additional prefetch modeling is synthesized here. The static memory plan is
    unchanged: parameters stay device-counted and the residency decision plus
    pricing belong to the platform.
    """
    annotations = workload.iteration.schedule.annotations
    if "param_transfer_plan" in annotations:
        raise ValueError("Param transfers have already been inserted")
    facts = annotations.get("param_offload_facts") or []
    if not facts:
        raise ValueError("Param offload capture recorded no all-gather facts; CPUOffloadPolicy was not active")
    events_by_phase: dict[str, deque[dict]] = {}
    for fact in facts:
        phase = fact["phase"]
        if phase in {"forward", "backward"}:
            events_by_phase.setdefault(phase, deque()).append(fact)
    source = {key: node for step in workload.step_templates.values() for key, node in step.nodes.items()}
    owner = {key: step_id for step_id, step in workload.step_templates.items() for key in step.nodes}
    bindings: list[tuple[str, int, dict]] = []
    for step_id, step in workload.step_templates.items():
        ags = sorted(
            (node for node in step.nodes.values() if node.op_type == "allgather"), key=lambda node: node.seq_idx
        )
        for ag in ags:
            phase = ag.annotations.get("phase", "")
            queue = events_by_phase.get(phase)
            if not queue:
                raise ValueError(
                    f"All-gather {ag.op_id} in {step_id} has no matching parameter offload fact "
                    f"(phase={phase!r}); capture facts and collectives are misaligned"
                )
            bindings.append((step_id, ag.op_id, queue.popleft()))
    unmatched = {phase: len(queue) for phase, queue in events_by_phase.items() if queue}
    if unmatched:
        raise ValueError(f"Parameter offload facts without matching all-gather ops: {unmatched}")

    nodes = {
        key: replace(
            node,
            predecessors=list(node.predecessors),
            successors=[],
            attrs=dict(node.attrs),
            annotations=dict(node.annotations),
        )
        for key, node in source.items()
    }
    captured = workload.captured_workload or workload
    raw_ids = [key for step in captured.step_templates.values() for key in step.nodes]
    first_id = max([*raw_ids, *nodes]) + 1
    modeled_ids: list[int] = []
    total_bytes = 0
    for step_id, ag_key, fact in bindings:
        ag = nodes[ag_key]
        params = fact["params"]
        bytes_total = sum(param["bytes"] for param in params)
        total_bytes += bytes_total
        key = first_id + len(modeled_ids)
        nodes[key] = OpNode(
            key,
            "param_h2d",
            [],
            [],
            {"param_transfer": {"direction": "h2d", "bytes": bytes_total, "params": params}},
            sorted(ag.predecessors),
            [],
            seq_idx=ag.seq_idx,
            annotations={
                "raw_op_type": "simulator.param_h2d",
                "module_path": _common_module_path([param["fqn"] for param in params]),
                "phase": ag.annotations.get("phase", ""),
                "execution_kind": ag.annotations.get("execution_kind", ""),
                "comp_type": ag.annotations.get("comp_type", ""),
                "stream_id": ag.annotations.get("stream_id", 0),
                "modeling_source": "param_offload_cpu_policy_v1",
            },
        )
        modeled_ids.append(key)
        ag.predecessors = sorted({*ag.predecessors, key})
    for node in nodes.values():
        for parent in node.predecessors:
            nodes[parent].successors.append(node.op_id)
    steps = {
        key: replace(
            step,
            nodes={node_id: nodes[node_id] for node_id in (*step.nodes, *(modeled_ids if key == step_id else []))},
            entry_nodes=[],
            exit_nodes=[],
            annotations=dict(step.annotations),
        )
        for key, step in workload.step_templates.items()
    }
    step_modes = sorted({owner[ag_key] for _, ag_key, _ in bindings})
    updated = {
        **annotations,
        "param_transfer_plan": {
            "policy": "cpu_policy_anchored_v1",
            "modeled_op_ids": modeled_ids,
            "all_gather_op_ids": sorted(ag_key for _, ag_key, _ in bindings),
            "templates": step_modes,
            "approximation": "one modeled H2D per captured all-gather at the native issue position; "
            "per-parameter shard bytes recorded from the live CPUOffloadPolicy machinery",
            "memory_policy": "parameters stay device-counted in the static plan; "
            "residency decision and pricing are platform-side",
            "transfer_bytes": total_bytes,
        },
    }
    if workload.schedule_plan is None:
        raise ValueError("Param transfers require a SchedulePlan")
    logging.getLogger(__name__).info(
        "Param offload: %d modeled H2D ops, %d bytes per iteration across templates %s",
        len(modeled_ids),
        total_bytes,
        step_modes,
    )
    return replace(
        workload,
        step_templates=steps,
        schedule_plan=replace(workload.schedule_plan, step_templates=steps),
        iteration=replace(
            workload.iteration, schedule=replace(workload.iteration.schedule, step_templates=steps, annotations=updated)
        ),
    )
