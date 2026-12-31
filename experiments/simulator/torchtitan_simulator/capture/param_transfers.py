# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Parameter and gradient host-streaming facts for native CPUOffloadPolicy captures.

Meta capture cannot record same-device copies (``Tensor.to`` short-circuits on
identical devices), so the sharded-parameter H2D that native CPUOffloadPolicy
issues before every all-gather is invisible in the dispatch graph. The
observer records the real machinery's per-all-gather facts (which parameters,
shard bytes, phase) at the ``foreach_all_gather`` seam — one call equals one
captured all-gather — and the insertion places one modeled ``param_h2d`` op
immediately before each all-gather at the recorded issue position.

The gradient D2H leg of the same policy streams each group's sharded
gradient to pinned host memory inside ``foreach_reduce`` (one call equals one
captured reduce-scatter; the copy rides the post-reduce stream right behind
the collective). The observer records per-call facts with an offloaded flag —
every group produces one reduce-scatter, but only offloaded groups stream —
and the insertion places one modeled ``grad_d2h`` op immediately after the
matching reduce-scatter on the same stream, with no downstream edges to keep
the async overlap semantics of ``non_blocking`` copies.
"""

from __future__ import annotations

import logging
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


def _policy_offloaded(fsdp_params) -> list:
    """Parameters whose CPUOffloadPolicy would stream, regardless of suppression.

    The capture-time post-backward patch flips ``offload_to_cpu`` off inside
    its window to suppress the real gradient D2H; it marks the true policy
    state on ``_simulator_policy_offload`` so observers stay accurate.
    """

    return [
        fsdp_param
        for fsdp_param in fsdp_params
        if getattr(fsdp_param, "_simulator_policy_offload", False) or getattr(fsdp_param, "offload_to_cpu", False)
    ]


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
        offloaded = _policy_offloaded(fsdp_params)
        events.append(
            {
                "kind": "param_ag",
                "phase": phase_provider(),
                "async_op": bool(async_op),
                "group": getattr(fsdp_params[0], "_simulator_group_index", None),
                "offloaded": bool(offloaded),
                "params": [
                    {
                        "fqn": fsdp_param._param_fqn,
                        "bytes": fsdp_param._sharded_param_data.numel() * fsdp_param._sharded_param_data.element_size(),
                    }
                    for fsdp_param in offloaded
                ],
            }
        )
        return original(
            fsdp_params, group, async_op, all_gather_copy_in_stream, all_gather_stream, device, all_gather_comm
        )

    # The gradient D2H rides the post-reduce stream inside foreach_reduce: one
    # call equals one captured reduce-scatter, and only offloaded groups issue
    # the copy (every group still reduces, hence the offloaded flag).
    original_reduce = _fsdp_collectives.foreach_reduce

    @wraps(original_reduce)
    def observe_reduce(fsdp_params, *args):
        offloaded = _policy_offloaded(fsdp_params)
        if fsdp_params and hasattr(fsdp_params[0], "_simulator_grad_offload"):
            offloaded = [p for p in fsdp_params if p._simulator_grad_offload]
        events.append(
            {
                "kind": "grad_rs",
                "phase": phase_provider(),
                "group": getattr(fsdp_params[0], "_simulator_group_index", None),
                "offloaded": bool(offloaded),
                "params": [
                    {
                        "fqn": fsdp_param._param_fqn,
                        "bytes": fsdp_param.sharded_size.numel() * fsdp_param.sharded_param.element_size(),
                    }
                    for fsdp_param in offloaded
                ],
            }
        )
        return original_reduce(fsdp_params, *args)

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
    reduce_replaced: list[object] = []
    for owner, _ in replaced:
        if getattr(owner, "foreach_reduce", None) is original_reduce:
            reduce_replaced.append(owner)
    if not reduce_replaced:
        raise RuntimeError("foreach_reduce seam not found; review the native FSDP adapter")
    token = _PARAM_OFFLOAD_EVENTS.set(events)
    try:
        for owner, _ in replaced:
            owner.foreach_all_gather = observe
        for owner in reduce_replaced:
            owner.foreach_reduce = observe_reduce
        yield events
    finally:
        for owner, _ in replaced:
            owner.foreach_all_gather = original
        for owner in reduce_replaced:
            owner.foreach_reduce = original_reduce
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
    """Place modeled ``param_h2d`` ops at their real all-gather issue positions.

    Every captured all-gather is matched to its recorded call; only groups
    whose CPUOffloadPolicy actually streams (``offloaded`` flag, false for
    scope-deselected groups) receive one modeled op before the all-gather.
    The all-gather op's recorded sequence position already reflects the native
    machinery's issue timing (inline unshard or early prefetch issue), so no
    additional prefetch modeling is synthesized here. The static memory plan is
    unchanged: parameters stay device-counted and the residency decision plus
    pricing belong to the platform.
    """
    annotations = workload.iteration.schedule.annotations
    if "param_transfer_plan" in annotations:
        raise ValueError("Param transfers have already been inserted")
    if "grad_transfer_plan" in annotations:
        raise ValueError("Grad transfers have already been inserted")
    facts = annotations.get("param_offload_facts") or []
    if not facts:
        raise ValueError("Param offload capture recorded no all-gather facts; CPUOffloadPolicy was not active")
    ag_facts = [fact for fact in facts if fact.get("kind") == "param_ag"]
    grad_facts = [fact for fact in facts if fact.get("kind") == "grad_rs"]
    source = {key: node for step in workload.step_templates.values() for key, node in step.nodes.items()}
    owner = {key: step_id for step_id, step in workload.step_templates.items() for key in step.nodes}
    # Every captured all-gather corresponds to one recorded foreach_all_gather
    # call in the same temporal order (the capture records ops as they
    # dispatch), so the two sequences zip one-to-one globally; phase
    # agreement is validated per pair.
    all_gathers = sorted(
        (
            node
            for step in workload.step_templates.values()
            for node in step.nodes.values()
            if node.op_type == "allgather"
        ),
        key=lambda node: node.seq_idx,
    )
    if len(all_gathers) != len(ag_facts):
        raise ValueError(
            f"All-gather count {len(all_gathers)} disagrees with recorded "
            f"foreach_all_gather facts {len(ag_facts)}; capture facts and collectives are misaligned"
        )
    phase_by_comp = {"F": "forward", "B": "backward"}
    bindings = []
    for ag, fact in zip(all_gathers, ag_facts, strict=True):
        phase = ag.annotations.get("phase", "")
        if fact["phase"] != phase:
            raise ValueError(
                f"All-gather {ag.op_id} phase {phase!r} disagrees with the recorded "
                f"fact phase {fact['phase']!r}; capture facts and collectives are misaligned"
            )
        if phase not in {"forward", "backward"}:
            raise ValueError(f"All-gather {ag.op_id} carries unrecognized phase {phase!r}")
        expected_phase = phase_by_comp.get(ag.annotations.get("comp_type", ""))
        if expected_phase is not None and expected_phase != phase:
            raise ValueError(f"All-gather {ag.op_id} comp_type contradicts its phase")
        bindings.append((owner[ag.op_id], ag.op_id, fact))
    # Gradient D2H: every captured reduce-scatter corresponds to one recorded
    # foreach_reduce call in the same temporal order (the capture records ops
    # as they dispatch), so the two sequences zip one-to-one globally.
    reduce_scatters = sorted(
        (
            node
            for step in workload.step_templates.values()
            for node in step.nodes.values()
            if node.op_type == "reduce_scatter"
        ),
        key=lambda node: node.seq_idx,
    )
    if len(reduce_scatters) != len(grad_facts):
        raise ValueError(
            f"Reduce-scatter count {len(reduce_scatters)} disagrees with recorded "
            f"foreach_reduce facts {len(grad_facts)}; capture facts and collectives are misaligned"
        )
    grad_bindings = [(rs, fact) for rs, fact in zip(reduce_scatters, grad_facts, strict=True)]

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
    modeled_ids_by_step: dict[int, list[int]] = {}
    total_bytes = 0
    for step_id, ag_key, fact in bindings:
        ag = nodes[ag_key]
        params = fact["params"]
        if not fact["offloaded"]:
            continue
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
        modeled_ids_by_step.setdefault(step_id, []).append(key)
        ag.predecessors = sorted({*ag.predecessors, key})
    grad_ids: list[int] = []
    grad_ids_by_step: dict[int, list[int]] = {}
    grad_bytes_total = 0
    for rs, fact in grad_bindings:
        params = fact["params"]
        if not fact["offloaded"]:
            continue
        bytes_total = sum(param["bytes"] for param in params)
        grad_bytes_total += bytes_total
        key = first_id + len(modeled_ids) + len(grad_ids)
        nodes[key] = OpNode(
            key,
            "grad_d2h",
            [],
            [],
            {"grad_transfer": {"direction": "d2h", "bytes": bytes_total, "params": params}},
            [rs.op_id],
            [],
            seq_idx=rs.seq_idx,
            annotations={
                "raw_op_type": "simulator.grad_d2h",
                "module_path": _common_module_path([param["fqn"] for param in params]),
                "phase": "backward",
                "execution_kind": rs.annotations.get("execution_kind", ""),
                "comp_type": rs.annotations.get("comp_type", ""),
                "stream_id": rs.annotations.get("stream_id", 0),
                "modeling_source": "grad_offload_cpu_policy_v1",
            },
        )
        grad_ids.append(key)
        grad_ids_by_step.setdefault(owner[rs.op_id], []).append(key)
    copies = {}
    if annotations.get("stream_policy"):
        from torchtitan_simulator.capture.stream_groups import inventory, optimizer_copies

        step, added = optimizer_copies(nodes, owner, inventory(facts), first_id + len(modeled_ids) + len(grad_ids))
        copies[step] = added
    for node in nodes.values():
        for parent in node.predecessors:
            nodes[parent].successors.append(node.op_id)
    steps = {
        key: replace(
            step,
            nodes={
                node_id: nodes[node_id]
                for node_id in (
                    *step.nodes,
                    *modeled_ids_by_step.get(key, []),
                    *grad_ids_by_step.get(key, []),
                    *copies.get(key, []),
                )
            },
            entry_nodes=[],
            exit_nodes=[],
            annotations=dict(step.annotations),
        )
        for key, step in workload.step_templates.items()
    }
    step_modes = sorted(modeled_ids_by_step)
    grad_modes = sorted(grad_ids_by_step)

    def reloads(purpose):
        return [k for ids in copies.values() for k in ids if purpose + "_transfer" in nodes[k].attrs]

    updated = {
        **annotations,
        "param_transfer_plan": {
            "policy": "cpu_policy_anchored_v1",
            "modeled_op_ids": modeled_ids + reloads("param"),
            "all_gather_op_ids": sorted(ag_key for _, ag_key, fact in bindings if fact["offloaded"]),
            "templates": step_modes,
            "approximation": "one modeled H2D per captured all-gather at the native issue position; "
            "per-parameter shard bytes recorded from the live CPUOffloadPolicy machinery",
            "memory_policy": "parameters stay device-counted in the static plan; "
            "residency decision and pricing are platform-side",
            "transfer_bytes": total_bytes,
        },
        "grad_transfer_plan": {
            "policy": "cpu_policy_anchored_v1",
            "modeled_op_ids": grad_ids + reloads("grad"),
            "reduce_scatter_op_ids": [rs.op_id for rs, fact in grad_bindings if fact["offloaded"]],
            "templates": grad_modes,
            "approximation": "one modeled D2H per offloaded group's captured reduce-scatter on the "
            "post-reduce stream with no downstream edges (async non_blocking copy semantics); "
            "per-parameter shard bytes recorded from the live CPUOffloadPolicy machinery",
            "memory_policy": "gradients stay device-counted in the static plan; "
            "residency decision and pricing are platform-side",
            "transfer_bytes": grad_bytes_total,
        },
    }
    if copies:
        for purpose in ("param", "grad"):
            plan = updated[purpose + "_transfer_plan"]
            plan["policy"] = "fsdp_group_device_optimizer_v1"
            plan["memory_policy"] = "Selected shards in O, selected gradients through last B use plus O."
            plan["update_transfer_ids"] = reloads(purpose)
            plan["update_transfer_bytes"] = sum(
                nodes[k].attrs[purpose + "_transfer"]["bytes"] for k in reloads(purpose)
            )
    if workload.schedule_plan is None:
        raise ValueError("Param transfers require a SchedulePlan")
    logging.getLogger(__name__).info(
        "Param offload: %d modeled H2D ops (%d bytes) and %d modeled grad D2H ops (%d bytes) "
        "per iteration across templates %s",
        len(modeled_ids),
        total_bytes,
        len(grad_ids),
        grad_bytes_total,
        sorted({*step_modes, *grad_modes}),
    )
    return replace(
        workload,
        step_templates=steps,
        schedule_plan=replace(workload.schedule_plan, step_templates=steps),
        iteration=replace(
            workload.iteration, schedule=replace(workload.iteration.schedule, step_templates=steps, annotations=updated)
        ),
    )
