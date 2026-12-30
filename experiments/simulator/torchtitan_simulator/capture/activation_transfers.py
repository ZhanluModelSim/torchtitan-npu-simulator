# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model activation copies on the consumer graph without changing capture facts."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from torchtitan_simulator.capture.fsdp_communication_view import _frontiers, is_fsdp_bookkeeping
from torchtitan_simulator.capture.op_mapping import communication_primitive, is_metadata_view_op
from torchtitan_simulator.ir.op_node import OpNode
from torchtitan_simulator.memory.layer_scope import activation_layer_scope

if TYPE_CHECKING:
    from torchtitan_simulator.ir.workload_graph import WorkloadGraph
    from torchtitan_simulator.memory.records import MemoryPlan


@dataclass(frozen=True)
class ExecutionBlock:
    """An observed compute block; boundaries are DAG frontiers, not serial edges."""

    layer: str
    node_ids: tuple[int, ...]
    start_seq: int
    end_seq: int


@dataclass(frozen=True)
class ActivationTransferPlan:
    layer: str
    storage_bytes: tuple[tuple[str, int], ...]
    producer_ids: tuple[int, ...]
    ready_seq: int
    forward_release_seq: int
    forward: ExecutionBlock
    forward_window: ExecutionBlock | None
    forward_wait: ExecutionBlock | None
    backward: ExecutionBlock
    backward_window: ExecutionBlock | None
    backward_start_seq: int
    invocation: int = 1

    @property
    def transfer_label(self) -> str:
        return self.layer if self.invocation == 1 else f"{self.layer}#{self.invocation}"


def _is_host_metadata(node: OpNode) -> bool:
    raw = node.annotations.get("raw_op_type", "")
    return node.annotations.get("stream_id") is None and (
        is_metadata_view_op(raw) or raw.startswith("profiler._record_function_")
    )


def _blocks(
    nodes: dict[int, OpNode], phase: str, *, input_producers: dict[str, set[int]] | None = None
) -> list[ExecutionBlock]:
    groups: list[tuple[str, list[OpNode]]] = []
    for node in sorted(nodes.values(), key=lambda item: item.seq_idx):
        expected_comp = "F" if phase == "forward" else "B"
        if node.annotations.get("comp_type") != expected_comp or is_fsdp_bookkeeping(node):
            continue
        raw = node.annotations.get("raw_op_type", "")
        if node.op_type == "stream_wait" or communication_primitive(raw) is not None:
            continue
        path = node.annotations.get("module_path", "")
        if not path:
            continue
        layer = activation_layer_scope(path)
        # Unattributed autograd bridges belong to the surrounding non-layer block.
        if not groups or groups[-1][0] != layer:
            groups.append((layer, []))
        groups[-1][1].append(node)
    blocks = []
    for index, (layer, members) in enumerate(groups):
        if phase == "forward" and not layer:
            work = [node for node in members if not _is_host_metadata(node)]
            if not work:
                continue
            # Checkpoint input copies (e.g. Omni PLE) between decoder layers
            # must not consume the next layer's D2H overlap window. Keep the
            # copies in the DAG and count their real producers and readers.
            if (
                0 < index < len(groups) - 1
                and groups[index - 1][0].startswith("layers.")
                and groups[index + 1][0].startswith("layers.")
                and input_producers is not None
                and all(
                    node.annotations.get("raw_op_type") == "aten.clone.default"
                    and node.op_id in input_producers.get(groups[index + 1][0], set())
                    for node in work
                )
            ):
                continue
        blocks.append(ExecutionBlock(layer, tuple(n.op_id for n in members), members[0].seq_idx, members[-1].seq_idx))
    return blocks


def _neighbor_plans(workload: WorkloadGraph) -> list[ActivationTransferPlan]:
    memory: MemoryPlan = workload.iteration.schedule.annotations["memory_plan"]
    if not memory.offload_ac_saved_tensors:
        return []
    source = workload.captured_workload or workload
    nodes = {key: node for step in source.step_templates.values() for key, node in step.nodes.items()}
    input_producers: dict[str, set[int]] = {}
    lifetimes = {item.tensor_id: item for item in memory.tensor_lifetimes}
    payloads: dict[str, dict[str, int]] = {}
    producers: dict[str, set[int]] = {}
    storage_producer: dict[str, dict[str, int]] = {}
    readers: dict[str, set[int]] = {}
    for record in memory._activation_prefetch_records():
        scope = record.checkpoint_id.partition(":")[2] or record.checkpoint_id
        layer = activation_layer_scope(scope)
        if not layer:
            raise ValueError(f"Activation offload candidate has no layer: {record.checkpoint_id}")
        lifetime = lifetimes[record.tensor_id]
        if lifetime.num_bytes == 0:
            continue
        storage = lifetime.storage_key or record.tensor_id
        if storage not in readers:
            readers[storage] = {
                seq
                for seq, phase in zip(lifetime.consumer_seqs, lifetime.consumer_phases, strict=True)
                if phase == "backward"
            }
        sizes = payloads.setdefault(layer, {})
        sizes[storage] = max(sizes.get(storage, 0), lifetime.num_bytes)
        if lifetime.producer_op > 0 and lifetime.producer_op not in nodes:
            raise ValueError(f"Activation payload producer is absent from the captured graph: {lifetime.producer_op}")
        if lifetime.producer_op in nodes:
            producers.setdefault(layer, set()).add(lifetime.producer_op)
            storage_producer.setdefault(layer, {})[storage] = lifetime.producer_op
            if record.role == "input":
                input_producers.setdefault(layer, set()).add(lifetime.producer_op)
    forward = _blocks(nodes, "forward", input_producers=input_producers)
    backward = _blocks(nodes, "backward")
    # The last forward write suffices for the copy-after-write check. Do
    # not rescan every memory event and graph node for every payload.
    last_write: dict[str, int] = {}
    for event in memory.raw_events:
        if event.comp_type == "F":
            for storage in event.mutated_storage_keys:
                last_write[storage] = max(event.seq_idx, last_write.get(storage, -1))
    phase_end = max((node.seq_idx for node in nodes.values() if node.annotations.get("comp_type") == "F"), default=0)
    # Per layer: storage -> (bytes, producer op).  Recursive blocks invoke
    # the same layer several times per step; every invocation gets its own
    # D2H/H2D window pair, with payloads assigned to the invocation whose
    # forward block contains their producer op.
    plans = []
    for layer, sizes in payloads.items():
        if not sum(sizes.values()):
            continue
        fmatches = [i for i, block in enumerate(forward) if block.layer == layer]
        bmatches = [i for i, block in enumerate(backward) if block.layer == layer]
        if not fmatches or not bmatches:
            raise ValueError(f"Activation offload requires forward and backward boundaries for {layer}")
        if len(fmatches) != len(bmatches):
            raise ValueError(
                f"Activation offload forward/backward invocation mismatch for {layer}: "
                f"{len(fmatches)} forward vs {len(bmatches)} backward boundaries"
            )
        layer_storage_producer = storage_producer.get(layer, {})

        payloads_by_invocation: dict[int, dict[str, int]] = {}
        for storage, size in sizes.items():
            producer = layer_storage_producer.get(storage)
            seq = nodes[producer].seq_idx if producer is not None and producer in nodes else -1
            # Inputs between windows feed the next call.
            target = next(
                (pos for pos, fi in enumerate(fmatches) if seq <= forward[fi].end_seq), len(fmatches) - 1
            )
            bucket = payloads_by_invocation.setdefault(target, {})
            bucket[storage] = max(bucket.get(storage, 0), size)
        if len(fmatches) > 1:
            # Recurrent calls can execute in a different order in backward.
            # Match each saved activation to the block actually reading it.
            # Common inputs (tokens, positions, mask) have no local producer.
            # Restore those once per layer at its earliest backward call.
            matched: dict[int, int] = {}
            shared = {}
            for position, bucket in payloads_by_invocation.items():
                candidates = set()
                for key in list(bucket):
                    if key not in layer_storage_producer:
                        shared[key] = bucket.pop(key)
                        continue
                    hits = {
                        index
                        for index in bmatches
                        if any(backward[index].start_seq <= seq <= backward[index].end_seq for seq in readers[key])
                    }
                    if len(hits) == 1:
                        candidates.update(hits)
                    elif len(hits) > 1:
                        shared[key] = bucket.pop(key)
                if len(candidates) != 1:
                    raise ValueError(f"Cannot identify backward activation reader for {layer} call {position + 1}")
                matched[position] = candidates.pop()
            if set(matched.values()) != set(bmatches) or len(matched) != len(bmatches):
                raise ValueError(f"Ambiguous backward activation readers for {layer}")
            first_reader = next(pos for pos, idx in matched.items() if idx == bmatches[0])
            payloads_by_invocation[first_reader].update(shared)
            bmatches = [matched[pos] for pos in range(len(fmatches))]
        for position, (fi, bi) in enumerate(zip(fmatches, bmatches, strict=True)):
            fblock, bblock = forward[fi], backward[bi]
            inv_sizes = payloads_by_invocation.get(position, {})
            inv_producers = {
                layer_storage_producer[storage]
                for storage in inv_sizes
                if storage in layer_storage_producer
            }
            if not sum(inv_sizes.values()):
                continue
            ready_seq = max([fblock.end_seq, *(nodes[key].seq_idx for key in inv_producers)])
            if any(last_write.get(storage, -1) > ready_seq for storage in inv_sizes):
                raise ValueError(f"Activation offload storage is mutated after its layer copy: {layer}")
            window_index = next((i for i in range(fi + 1, len(forward)) if forward[i].end_seq >= ready_seq), None)
            window = forward[window_index] if window_index is not None else None
            wait = forward[window_index + 1] if window_index is not None and window_index + 1 < len(forward) else None
            if ready_seq > fblock.end_seq:
                # Late unscoped head producers cannot meet the original neighbor
                # window. Drain at the F barrier and retain their buffers to F end.
                window = wait = None
            plans.append(
                ActivationTransferPlan(
                    layer,
                    tuple(sorted(inv_sizes.items())),
                    tuple(sorted(inv_producers)),
                    ready_seq,
                    window.end_seq if window is not None else phase_end,
                    fblock,
                    window,
                    wait,
                    bblock,
                    backward[bi - 1] if bi else None,
                    backward[bi - 1].start_seq
                    if bi
                    else min(node.seq_idx for node in nodes.values() if node.annotations.get("comp_type") == "B"),
                    invocation=position + 1,
                )
            )
    return sorted(plans, key=lambda plan: plan.forward.start_seq)


def _plan_with_budget(workload: WorkloadGraph) -> tuple[list[ActivationTransferPlan], MemoryPlan, list[str]]:
    """Allow a copy to span a short Engram block and the following decoder when it fits."""
    from torchtitan_simulator.memory.activation_transfer_budget import apply_activation_transfer_budget

    annotations = workload.iteration.schedule.annotations
    memory = annotations["memory_plan"]
    plans = _neighbor_plans(workload)
    if not plans:
        return plans, memory, []
    baseline = apply_activation_transfer_budget(memory, plans)
    short_layers = set(annotations.get("model_configuration", {}).get("engram_without_ffn", ()))
    if not short_layers:
        return plans, baseline, []

    # Move only the buffer reuse fence. The copy still starts at the original
    # producer frontier. Never jump across a gap, head, MTP or phase drain.
    expanded = plans.copy()
    extended = []
    for i, plan in enumerate(plans[:-1]):
        neighbor = plans[i + 1]
        window = plan.forward_wait
        wait = neighbor.forward_wait
        if (
            plan.layer.startswith("layers.")
            and neighbor.layer in short_layers
            and plan.forward_window == neighbor.forward
            and window is not None
            and window.layer.startswith("layers.")
            and neighbor.forward_window == window
            and wait is not None
            and wait.layer.startswith("layers.")
        ):
            expanded[i] = replace(plan, forward_window=window, forward_release_seq=window.end_seq, forward_wait=wait)
            extended.append(plan.layer)
    if not extended:
        return plans, baseline, []

    # The platform selects hardware and optional residency after capture.
    # Reuse known F/B headroom without assuming any additional HBM capacity.
    forward = baseline.steady_state_forward_peak_active_bytes
    backward = baseline.steady_state_backward_peak_active_bytes
    if forward is None or backward is None:
        return plans, baseline, []
    candidate = apply_activation_transfer_budget(memory, expanded)
    peak = candidate.steady_state_forward_peak_active_bytes
    if peak is None or peak > max(forward, backward):
        return plans, baseline, []
    return expanded, candidate, extended


def build_activation_transfer_plan(workload: WorkloadGraph) -> list[ActivationTransferPlan]:
    return _plan_with_budget(workload)[0]


def _block_frontiers(
    raw: dict[int, OpNode],
    blocks: set[ExecutionBlock],
    order: dict[int, set[int]],
    anchors: dict[int, set[int]],
    *,
    entry: bool,
) -> dict[ExecutionBlock, set[int]]:
    """Find every disjoint block's entry or exit in one topological traversal.

    Each bit marks a block reachable through any number of intervening
    nodes, including collectives and hidden FSDP bookkeeping. A node is a
    frontier exactly when its own block is absent from its strict ancestors
    (or descendants for exits). Project only those frontiers to visible anchors.
    """
    members = {key: (block, 1 << i) for i, block in enumerate(blocks) for key in block.node_ids}
    result: dict[ExecutionBlock, set[int]] = {block: set() for block in blocks}
    reachable: dict[int, int] = {}
    for key in order:
        node = raw[key]
        mask = 0
        for parent in node.predecessors if entry else node.successors:
            mask |= reachable[parent]
        if key in members:
            block, own = members[key]
            if not mask & own:
                result[block].update(anchors[key])
            mask |= own
        reachable[key] = mask
    return result


def insert_activation_transfers(workload: WorkloadGraph) -> WorkloadGraph:
    """Insert modeled copies after FSDP projection; phase barriers drain copies."""
    plans, budget, extended = _plan_with_budget(workload)
    if not plans:
        return workload
    annotations = workload.iteration.schedule.annotations
    if "activation_transfer_plan" in annotations:
        raise ValueError("Activation transfers have already been inserted")
    source = workload.captured_workload or workload
    raw = {key: node for step in source.step_templates.values() for key, node in step.nodes.items()}
    visible = {key: node for step in workload.step_templates.values() for key, node in step.nodes.items()}
    hidden = raw.keys() - visible.keys()
    before = _frontiers(raw, hidden)
    after = _frontiers(raw, hidden, reverse=True)
    nodes = {
        key: replace(
            node,
            predecessors=list(node.predecessors),
            successors=[],
            attrs=dict(node.attrs),
            annotations=dict(node.annotations),
        )
        for key, node in visible.items()
    }
    templates = {key: dict(step.nodes) for key, step in workload.step_templates.items()}
    owner = {node_id: key for key, step in workload.step_templates.items() for node_id in step.nodes}
    stream_base = max((node.annotations.get("stream_id", 0) for node in raw.values()), default=0) + 1
    next_id = max(raw) + 1
    previous_copy: dict[str, int] = {}
    modeled_ids: list[int] = []
    blocks = {
        block
        for plan in plans
        for block in (plan.forward, plan.backward, plan.forward_wait, plan.backward_window)
        if block is not None
    }
    entries_by_block = _block_frontiers(raw, blocks, before, after, entry=True)
    exits_by_block = _block_frontiers(raw, {plan.forward for plan in plans}, after, before, entry=False)

    def add_node(
        plan: ActivationTransferPlan, direction: str, parents: set[int], block: ExecutionBlock, *, wait: bool = False
    ) -> int:
        nonlocal next_id
        op_id = next_id
        next_id += 1
        name = "stream_wait" if wait else f"activation_{direction}"
        phase = "forward" if direction == "d2h" else "backward"
        anchor = next(iter(entries_by_block[block]))
        key = owner[anchor]
        node = OpNode(
            op_id,
            name,
            [],
            [],
            {}
            if wait
            else {
                "activation_transfer": {
                    "direction": direction,
                    "bytes": sum(size for _, size in plan.storage_bytes),
                    "layer": plan.transfer_label,
                }
            },
            sorted(parents),
            [],
            annotations={
                "raw_op_type": f"simulator.{name}",
                "module_path": plan.layer,
                "phase": phase,
                "execution_kind": phase,
                "comp_type": "F" if direction == "d2h" else "B",
                "stream_id": stream_base + (direction == "h2d") + (2 if wait else 0),
                "modeling_source": "activation_offload_neighbor_v1",
            },
            seq_idx=block.start_seq if wait or direction == "h2d" else block.end_seq,
        )
        nodes[op_id] = node
        templates[key][op_id] = node
        owner[op_id] = key
        modeled_ids.append(op_id)
        return op_id

    for direction in ("d2h", "h2d"):
        ordered = sorted(plans, key=lambda item: item.ready_seq if direction == "d2h" else item.backward.start_seq)
        for plan in ordered:
            block = plan.forward if direction == "d2h" else plan.backward
            window = plan.backward_window
            if direction == "d2h":
                parents = exits_by_block[block].copy()
                for producer in plan.producer_ids:
                    parents.update(before[producer])
            elif window is None:
                parents = set()
            else:
                entries = entries_by_block[window]
                parents = {
                    parent
                    for entry in entries
                    for parent in visible[entry].predecessors
                    if owner[parent] == owner[entry]
                }
            if direction in previous_copy:
                parents.add(previous_copy[direction])
            copy_id = add_node(plan, direction, parents, block)
            previous_copy[direction] = copy_id
            target = plan.forward_wait if direction == "d2h" else plan.backward
            if target is not None:
                wait_id = add_node(plan, direction, {copy_id}, target, wait=True)
                for entry in entries_by_block[target]:
                    nodes[entry].predecessors = sorted(set(nodes[entry].predecessors) | {wait_id})
    for node in nodes.values():
        for parent in node.predecessors:
            nodes[parent].successors.append(node.op_id)
    steps = {
        key: replace(
            step,
            nodes={node_id: nodes[node_id] for node_id in templates[key]},
            entry_nodes=[],
            exit_nodes=[],
            annotations=dict(step.annotations),
        )
        for key, step in workload.step_templates.items()
    }
    updated = dict(annotations)
    updated["memory_plan"] = budget
    updated["memory_summary"] = updated["memory_plan"].to_summary_dict()
    updated["activation_transfer_plan"] = {
        "policy": "neighbor_v1_phase_barrier",
        "extended_d2h_layers": extended,
        "modeled_op_ids": modeled_ids,
        "layers": [plan.layer for plan in plans],
        "phase_drain_layers": [plan.layer for plan in plans if plan.ready_seq > plan.forward.end_seq],
    }
    logger = logging.getLogger(__name__)
    logger.info(
        "Activation offload: %d transfers, %d bytes per direction; independent F/B phase barriers",
        2 * len(plans),
        sum(size for plan in plans for _, size in plan.storage_bytes),
    )
    late_layers = updated["activation_transfer_plan"]["phase_drain_layers"]
    if late_layers:
        logger.warning(
            "Activation offload late_payload_phase_drain for %s: whole-layer copies wait for late "
            "producers and drain at F end; conservative overlap and potentially more than two resident layers",
            ", ".join(late_layers),
        )
    if workload.schedule_plan is None:
        raise ValueError("Activation transfers require a SchedulePlan")
    return replace(
        workload,
        step_templates=steps,
        schedule_plan=replace(workload.schedule_plan, step_templates=steps),
        iteration=replace(
            workload.iteration, schedule=replace(workload.iteration.schedule, step_templates=steps, annotations=updated)
        ),
    )
