# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Aggregate full-duplex state transfers around the native optimizer update block."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING

from torchtitan_simulator.ir.op_node import OpNode
from torchtitan_simulator.memory.optimizer_offload import apply_optimizer_offload_budget

if TYPE_CHECKING:
    from torchtitan_simulator.ir.workload_graph import WorkloadGraph


def insert_optimizer_transfers(workload: WorkloadGraph, keys: frozenset[str] | None = None) -> WorkloadGraph:
    """Join load, update and writeback paths without changing native compute costs.

    The copies represent an ideal per-tensor pipeline, not a dependency claim
    that one tensor can be written back before it is loaded or updated.
    """
    annotations = workload.iteration.schedule.annotations
    if "optimizer_transfer_plan" in annotations:
        raise ValueError("Optimizer transfers have already been inserted")
    memory = apply_optimizer_offload_budget(annotations["memory_plan"], keys)
    state_bytes = memory.optimizer_state_bytes
    assert state_bytes is not None
    selected_ids = annotations.get("stream_policy", {}).get("optimizer", "all")
    if selected_ids != "all":
        if keys is None:
            raise ValueError("Selected optimizer groups need verified storage keys")
        state_bytes = sum(annotations["optimizer_parameter_groups"][i]["state_bytes"] for i in selected_ids)
    source = {key: node for step in workload.step_templates.values() for key, node in step.nodes.items()}
    updates = {
        key
        for key, node in source.items()
        if node.annotations.get("optimizer_work_scope") == "actual_updated_parameters"
    }
    if not updates or any(source[key].annotations.get("comp_type") != "OPTIMIZER" for key in updates):
        raise ValueError("Optimizer offload requires identified native optimizer update nodes in O")
    owner = {key: step_id for step_id, step in workload.step_templates.items() for key in step.nodes}
    template_ids = {owner[key] for key in updates}
    if len(template_ids) != 1:
        raise ValueError("Optimizer offload requires a single optimizer update template")
    template_id = next(iter(template_ids))
    has_muon = any(group["algorithm"] == "DistMuon" for group in annotations.get("optimizer_parameter_groups", ()))
    window = updates
    native_window = has_muon or keys is not None
    if native_window:
        window = {
            key
            for key, node in source.items()
            if "native_optimizer_step" in node.annotations.get("framework_scopes", ())
        }
        if not updates <= window or any(owner[key] != template_id for key in window):
            raise ValueError("Muon offload requires the complete native optimizer step scope in one O template")

    def _closure(seeds: set[int], edges) -> set[int]:
        """Non-window nodes reachable from ``seeds`` across the whole graph."""
        seen: set[int] = set(window)
        pending = list(seeds)
        while pending:
            key = pending.pop()
            for neighbor in edges(key):
                if neighbor in seen:
                    continue
                seen.add(neighbor)
                pending.append(neighbor)
        return seen - window

    # Grouped optimizers interleave non-update work (per-group step counters and
    # clip scalars) between updates on one stream, so those nodes both descend
    # from and feed window nodes. The shared gates must not claim them: the
    # native edges already order them, and gating would create a silent cycle.
    downstream = _closure(set(window), lambda key: source[key].successors)
    upstream = _closure(set(window), lambda key: source[key].predecessors)
    external_parents = {parent for key in window for parent in source[key].predecessors if parent not in window}
    entry_parents = external_parents - downstream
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
    stream_base = max((node.annotations.get("stream_id", 0) for node in nodes.values()), default=0) + 1
    modeled_ids: list[int] = []
    start_seq = min(source[key].seq_idx for key in window)
    end_seq = max(source[key].seq_idx for key in window)

    def add_node(
        name: str,
        parents: set[int],
        *,
        direction: str | None = None,
        exit_node: bool = False,
        bytes_override: int | None = None,
        group: int | None = None,
    ) -> int:
        key = first_id + len(modeled_ids)
        transfer = None
        if direction:
            transfer = {"direction": direction, "bytes": state_bytes if bytes_override is None else bytes_override}
            if group is not None:
                transfer["group"] = group
        nodes[key] = OpNode(
            key,
            name,
            [],
            [],
            {"optimizer_transfer": transfer} if transfer else {},
            sorted(parents),
            [],
            seq_idx=end_seq if exit_node else start_seq,
            annotations={
                "raw_op_type": f"simulator.{name}",
                "module_path": "",
                "phase": "optimizer",
                "execution_kind": "optimizer",
                "comp_type": "OPTIMIZER",
                "stream_id": stream_base + len(modeled_ids),
                "modeling_source": "optimizer_offload_full_duplex_v1",
            },
        )
        modeled_ids.append(key)
        return key

    group_inventory = [
        group for group in annotations.get("optimizer_parameter_groups", ()) if group.get("state_bytes") is not None
    ]
    per_group = bool(group_inventory) and all(
        group.get("state_bytes") is not None for group in annotations.get("optimizer_parameter_groups", ())
    )
    if state_bytes and per_group and any(group["state_bytes"] > 0 for group in group_inventory):
        entry = add_node("stream_wait", external_parents)
        for key in window:
            nodes[key].predecessors = sorted(set(nodes[key].predecessors) | {entry})
        active_groups = [
            index
            for index, group in enumerate(group_inventory)
            if group["state_bytes"] > 0 and (selected_ids == "all" or index in selected_ids)
        ]
        # Route each update to its parameter groups through the captured names so
        # group i's writeback only claims group i's update, letting independent
        # groups pipeline their load/store transfers.
        name_to_groups: dict[str, list[int]] = {}
        for index, group in enumerate(group_inventory):
            for name in group.get("parameter_names", ()):
                name_to_groups.setdefault(name, []).append(index)
        group_updates: dict[int, set[int]] = {index: set() for index in active_groups}
        unmapped_updates: set[int] = set()
        for key in updates:
            mapped = {
                index
                for name in source[key].annotations.get("optimizer_updated_parameter_names", ())
                for index in name_to_groups.get(name, ())
            }
            if mapped:
                for index in mapped.intersection(group_updates):
                    group_updates[index].add(key)
            else:
                unmapped_updates.add(key)
        group_loads: dict[int, int] = {}
        group_stores: dict[int, int] = {}
        for index in active_groups:
            group_loads[index] = add_node(
                "optimizer_h2d",
                {entry},
                direction="h2d",
                bytes_override=group_inventory[index]["state_bytes"],
                group=index,
            )
            group_stores[index] = add_node(
                "optimizer_d2h",
                {entry},
                direction="d2h",
                bytes_override=group_inventory[index]["state_bytes"],
                group=index,
            )
        # Updates consume on-device state, so they wait for the matching group
        # load; updates without captured names conservatively wait for every
        # active load.
        for index, load_id in group_loads.items():
            for key in group_updates[index]:
                nodes[key].predecessors = sorted(set(nodes[key].predecessors) | {load_id})
        if unmapped_updates:
            for key in unmapped_updates:
                nodes[key].predecessors = sorted(set(nodes[key].predecessors) | set(group_loads.values()))
        # Writeback follows the update that produced the state. Groups without
        # mapped updates chain load -> store so the modeled transfer keeps its
        # causal slot without claiming a false update dependency.
        for index, store_id in group_stores.items():
            store_parents = set(group_updates[index]) | unmapped_updates
            if not store_parents:
                store_parents = {group_loads[index]}
            nodes[store_id].predecessors = sorted(store_parents)
        exit_id = add_node("stream_wait", window | set(group_stores.values()), exit_node=True)
        for key in window:
            for successor in source[key].successors:
                if successor not in window:
                    nodes[successor].predecessors = sorted(set(nodes[successor].predecessors) | {exit_id})
    elif state_bytes:
        entry = add_node("stream_wait", entry_parents)

        for key in window:
            nodes[key].predecessors = sorted(set(nodes[key].predecessors) | {entry})
        load = add_node("optimizer_h2d", {entry}, direction="h2d")
        interleaved = any(
            parent in downstream
            for key in window
            for parent in source[key].predecessors
        )
        for key in window:
            if not any(parent in downstream for parent in source[key].predecessors):
                nodes[key].predecessors = sorted(set(nodes[key].predecessors) | {load})
        store = add_node("optimizer_d2h", set(window), direction="d2h")
        exit_parents = window | {store}
        if interleaved:
            exit_parents.add(load)
        exit_id = add_node("stream_wait", exit_parents, exit_node=True)
        for key in window:
            for successor in source[key].successors:
                if successor not in window and successor not in upstream:
                    nodes[successor].predecessors = sorted(set(nodes[successor].predecessors) | {exit_id})
    for node in nodes.values():
        for parent in node.predecessors:
            nodes[parent].successors.append(node.op_id)
    summary = memory.to_summary_dict()
    steps = {
        key: replace(
            step,
            nodes={node_id: nodes[node_id] for node_id in (*step.nodes, *(modeled_ids if key == template_id else []))},
            entry_nodes=[],
            exit_nodes=[],
            annotations=dict(step.annotations),
        )
        for key, step in workload.step_templates.items()
    }
    updated = {
        **annotations,
        "memory_plan": memory,
        "memory_summary": summary,
        "optimizer_transfer_plan": {
            "policy": "full_duplex_group_v2" if per_group else "full_duplex_aggregate_v2",
            "modeled_op_ids": modeled_ids,
            "update_op_ids": sorted(updates),
            "window_op_ids": sorted(window),
            "window_scope": "native_optimizer_step" if native_window else "actual_updated_parameters",
            "group_count": len(group_inventory) if per_group else None,
            "approximation": (
                "per-group load-before-update and update-before-writeback dependencies; "
                "independent groups pipeline load/store overlap"
                if per_group
                else "aggregate load-before-update and update-before-writeback dependency chain"
            ),
            "memory_policy": "host-resident state; staging omitted; native workspace and temporaries retained",
            "transfer_bytes_per_direction": state_bytes,
        },
    }
    if workload.schedule_plan is None:
        raise ValueError("Optimizer transfers require a SchedulePlan")
    logging.getLogger(__name__).info(
        "Optimizer offload: %d bytes per direction, %d update operators; aggregate full-duplex window, "
        "device state and modeled state staging excluded; native workspace retained",
        state_bytes,
        len(updates),
    )
    return replace(
        workload,
        step_templates=steps,
        schedule_plan=replace(workload.schedule_plan, step_templates=steps),
        iteration=replace(
            workload.iteration, schedule=replace(workload.iteration.schedule, step_templates=steps, annotations=updated)
        ),
    )
