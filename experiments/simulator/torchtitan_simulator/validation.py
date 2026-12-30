# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Validate captured graph references and independently reconcile memory bytes."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING

from torchtitan_simulator.capture.op_mapping import communication_primitive
from torchtitan_simulator.capture.schedule_validation import validate_schedule_plan
from torchtitan_simulator.capture.tensor_utils import tensor_volume_bytes

if TYPE_CHECKING:
    from torchtitan_simulator.ir.workload_graph import WorkloadGraph


def _require(condition, message):
    if not condition:
        raise RuntimeError(f"Capture validation failed: {message}")


def validate_workload(workload: WorkloadGraph) -> dict:
    """Check the recorded single-microbatch execution, without expanding ranks."""
    if workload.captured_workload is not None:
        validate_workload(workload.captured_workload)
        from torchtitan_simulator.capture.fsdp_communication_view import is_fsdp_bookkeeping

        original = workload.captured_workload.iteration.schedule.annotations
        visible = {key for step in workload.step_templates.values() for key in step.nodes}
        expected = {
            key
            for step in workload.captured_workload.step_templates.values()
            for key, node in step.nodes.items()
            if not is_fsdp_bookkeeping(node)
        }
        plans = {
            family: workload.iteration.schedule.annotations.get(f"{family}_transfer_plan", {})
            for family in ("activation", "optimizer", "param", "grad")
        }
        modeled = [key for plan in plans.values() for key in plan.get("modeled_op_ids", [])]
        _require(
            len(modeled) == len(set(modeled)) and not expected.intersection(modeled),
            "modeled transfer IDs overlap captured nodes",
        )
        _require(visible == expected | set(modeled), "FSDP view hid a model or communication node")
        by_id = {key: node for step in workload.step_templates.values() for key, node in step.nodes.items()}
        for family, transfer_plan in plans.items():
            for key in transfer_plan.get("modeled_op_ids", []):
                node = by_id[key]
                expected_sources = {
                    "activation": "activation_offload_neighbor_v1",
                    "optimizer": "optimizer_offload_full_duplex_v1",
                    "param": "param_offload_cpu_policy_v1",
                    "grad": "grad_offload_cpu_policy_v1",
                }
                reload_copy = node.annotations.get("modeling_source") == "device_optimizer_group_reload"
                if reload_copy:
                    _require(
                        family in {"param", "grad"}
                        and node.annotations.get("phase") == "optimizer"
                        and "stream_policy" in workload.iteration.schedule.annotations,
                        "unrecognized optimizer reload",
                    )
                _require(
                    reload_copy or node.annotations.get("modeling_source") == expected_sources[family],
                    "unrecognized modeled transfer node",
                )
                raw_name = node.annotations.get("raw_op_type")
                _require(
                    raw_name in {f"simulator.{family}_h2d", f"simulator.{family}_d2h", "simulator.stream_wait"},
                    "invalid modeled transfer operation",
                )
                if raw_name != "simulator.stream_wait":
                    transfer = node.attrs.get(f"{family}_transfer", {})
                    direction = transfer.get("direction")
                    _require(
                        direction in {"h2d", "d2h"} and raw_name == f"simulator.{family}_{direction}",
                        "transfer direction mismatch",
                    )
                    _require(
                        type(transfer.get("bytes")) is int and transfer["bytes"] > 0,
                        "transfer byte count must be positive",
                    )
                    if family == "optimizer" or reload_copy:
                        expected_comp = "OPTIMIZER"
                    elif family == "param":
                        phase_by_comp = {"F": "forward", "B": "backward"}
                        expected_comp = node.annotations.get("comp_type")
                        _require(
                            expected_comp in phase_by_comp
                            and node.annotations.get("phase") == phase_by_comp[expected_comp],
                            "param transfer belongs to the wrong phase",
                        )
                    elif family == "grad":
                        # The D2H follows the group's reduce-scatter, which the
                        # capture can place in the forward template when that
                        # group's backward interleaves (head/loss in F); the
                        # semantic phase stays backward, the comp type follows
                        # the anchoring template.
                        expected_comp = node.annotations.get("comp_type")
                        _require(
                            expected_comp in {"F", "B"} and node.annotations.get("phase") == "backward",
                            "grad transfer belongs to the wrong phase",
                        )
                    else:
                        expected_comp = "F" if direction == "d2h" else "B"
                    _require(node.annotations.get("comp_type") == expected_comp, "transfer belongs to the wrong phase")
        _require(
            workload.iteration.schedule.annotations["memory_plan"].raw_events is original["memory_plan"].raw_events
            and workload.iteration.schedule.annotations["memory_plan"].tensor_lifetimes
            is original["memory_plan"].tensor_lifetimes,
            "FSDP view replaced captured memory observations",
        )
    schedule = workload.iteration.schedule
    annotations = schedule.annotations
    plan = workload.schedule_plan
    _require(plan is not None, "missing authoritative SchedulePlan")
    if plan is None:
        raise RuntimeError("Missing SchedulePlan")
    validate_schedule_plan(plan)
    coordinates = annotations["capture_coordinates"]
    worker_rank = coordinates["capture_process_rank"]
    _require(plan.annotations["capture_process_rank"] == worker_rank, "plan capture worker differs")
    _require(schedule.annotations["capture_process_rank"] == worker_rank, "schedule capture worker differs")
    for action in plan.action_map.values():
        _require(action.annotations["capture_process_rank"] == worker_rank, "action capture worker differs")
        _require(action.rank == coordinates["logical_rank"], "action logical rank differs")
    templates = workload.step_templates
    _require(set(templates) == set(plan.step_templates) == set(schedule.step_templates), "template sets differ")
    nodes = {}
    for key, template in templates.items():
        _require(key == template.step_id, "template key/id differs")
        for op_id, node in template.nodes.items():
            _require(op_id == node.op_id and op_id not in nodes, "duplicate or mismatched op ID")
            nodes[op_id] = node
    _require(bool(nodes), "empty graph")
    degree = {}
    successors = defaultdict(list)
    for op_id, node in nodes.items():
        predecessors = set(node.predecessors)
        _require(predecessors <= nodes.keys(), f"missing predecessor for {op_id}")
        degree[op_id] = len(predecessors)
        for predecessor in predecessors:
            successors[predecessor].append(op_id)
    ready = [op_id for op_id, count in degree.items() if count == 0]
    visited = 0
    while ready:
        op_id = ready.pop()
        visited += 1
        for successor in successors[op_id]:
            degree[successor] -= 1
            if degree[successor] == 0:
                ready.append(successor)
    _require(visited == len(nodes), "cross-template dependency cycle")
    for op_id, node in nodes.items():
        _require(set(node.successors) == set(successors[op_id]), f"nonreciprocal graph edges for {op_id}")
    for action in plan.action_map.values():
        if action.template_ref:
            _require(action.template_ref in templates, "action references missing template")
        for slot_id in action.consumes:
            _require(action.action_id in plan.data_slots[slot_id].consumer_action_ids, "nonreciprocal consumer")
        for slot_id in action.produces:
            _require(plan.data_slots[slot_id].producer_action_id == action.action_id, "nonreciprocal producer")
        if action.comm_op_id:
            _require(action.comm_op_id in nodes, "action references missing communication op")
        if action.comm is not None and action.comm.comm_op_id:
            _require(action.comm.comm_op_id in nodes, "communication descriptor references missing op")
    instances = {instance.instance_id: instance for instance in schedule.instances}
    _require(len(instances) == len(schedule.instances), "duplicate StepInstance")
    for instance in instances.values():
        _require(instance.step_ref in templates, "instance references missing template")
    for data_pass in schedule.data_passes:
        _require(data_pass.src_instance in instances and data_pass.dst_instance in instances, "invalid DataPass")
    for slot in plan.data_slots.values():
        _require(not slot.src_exit_op or slot.src_exit_op in nodes, "slot source references a missing op")
        _require(not slot.dst_entry_op or slot.dst_entry_op in nodes, "slot destination references a missing op")
    for action in plan.action_map.values():
        if action.comm is not None:
            _require(not action.comm.src_exit_op or action.comm.src_exit_op in nodes, "comm source missing")
            _require(not action.comm.dst_entry_op or action.comm.dst_entry_op in nodes, "comm destination missing")
    for data_pass in (*schedule.data_passes, *workload.cross_iter_passes):
        for slot in data_pass.slots:
            _require(not slot.src_exit_op or slot.src_exit_op in nodes, "data pass source missing")
            _require(not slot.dst_entry_op or slot.dst_entry_op in nodes, "data pass destination missing")
    native_ids = annotations["native_dispatch_op_ids"]
    _require(all(op_id in nodes for op_id in native_ids), "native dispatch node lost or duplicated")
    communication = annotations["communication_events"]
    checked_rows: set[tuple[int, int]] = set()
    for event in communication:
        _require(event["op_id"] in nodes, "communication source missing or duplicated")
        _require(event["capture_process_rank"] == worker_rank, "communication capture worker differs")
        rows = event["comm_ranks"]
        _require(bool(rows), "communication group lost its ranks")
        key = event.get("group_key")
        node = nodes[event["op_id"]]
        _require(key == node.annotations.get("group_key"), "communication layout differs")
        if key is not None:
            _require(key in annotations["rank_table"]["groups"], "communication layout missing")
            observation = node.annotations["comm_ranks"]
            _require(len(rows) == len(observation) == 1, "expected one observed group")
            identity = (id(rows[0]), id(observation[0]))
            if identity in checked_rows:
                continue
            _require(tuple(rows[0]) == tuple(observation[0]), "communication member order differs")
            checked_rows.add(identity)
        _require(
            any(coordinates["logical_rank"] in ranks for ranks in rows), "communication group excludes logical rank"
        )
    expected_dp_reduction = any(
        any(
            name in {"fsdp", "efsdp", "dp_replicate"} and size > 1
            for name, size in zip(layout["mesh_dim_names"], layout["mesh_shape"], strict=True)
        )
        for layout in annotations["parameter_layouts"].values()
    )
    if expected_dp_reduction:
        _require(any(event["gradient_reduction"] for event in communication), "missing actual DP gradient reduction")
    for event in communication:
        node = nodes[event["op_id"]]
        _require(
            communication_primitive(node.annotations["raw_op_type"]) == event["comm_primitive"],
            "communication descriptor differs from native operator",
        )
        _require(
            not node.annotations["raw_op_type"].startswith("comm."), "synthetic transport replaced native dispatch"
        )
        if event["comm_dim"] == "tp":
            _require(not event["gradient_reduction"], "TP reduction classified as DP reduction")
    if any(
        any(
            name == "ep" and size > 1 for name, size in zip(layout["mesh_dim_names"], layout["mesh_shape"], strict=True)
        )
        for layout in annotations["parameter_layouts"].values()
    ):
        _require(
            any(event["comm_primitive"] == "all_to_all" for event in communication), "missing native EP all-to-all"
        )
    ownership = plan.annotations["communication_ownership"]
    _require(
        ownership["internal_gradient_reductions"] + ownership["external_gradient_reductions"]
        == sum(event["gradient_reduction"] for event in communication),
        "gradient reduction ownership count differs",
    )
    optimizers = [node for node in nodes.values() if node.annotations.get("optimizer_updated_parameter_names")]
    _require(bool(optimizers), "missing native optimizer")
    gradients = annotations["gradient_validation"]
    clipped = [
        node
        for node in nodes.values()
        if node.annotations.get("raw_op_type") == "aten.mul_.Tensor"
        and node.annotations.get("comp_type") == "OPTIMIZER"
        and "gradient_clip" in node.annotations.get("framework_scopes", ())
        and "gradient_clip_sparse_correction" not in node.annotations.get("framework_scopes", ())
    ]
    _require(len(clipped) == len(gradients), "clip set differs from gradient set")
    # The host-sparse clip wrapper rescales the dense gradients by the
    # combined (dense + sparse-squares) coefficient: production branches on
    # the read scalar, the meta twin records the rescale unconditionally
    # under a distinct scope (PR #19 review). It exists exactly when host
    # tables participate, mirrors the dense clip one-for-one and stays
    # connected to the optimizer like the dense clip.
    corrections = [
        node
        for node in nodes.values()
        if node.annotations.get("raw_op_type") == "aten.mul_.Tensor"
        and node.annotations.get("comp_type") == "OPTIMIZER"
        and "gradient_clip_sparse_correction" in node.annotations.get("framework_scopes", ())
    ]
    host_sparse_tables = bool(annotations.get("sparse_optimizer_validation"))
    _require(
        len(corrections) == (len(gradients) if host_sparse_tables else 0),
        "host sparse clip correction set differs from the dense gradient set",
    )
    _require(
        {name for node in optimizers for name in node.annotations["optimizer_updated_parameter_names"]}
        == set(gradients),
        "optimizer update set differs from gradient set",
    )
    declared = [name for group in annotations["optimizer_parameter_groups"] for name in group["parameter_names"]]
    # Host-offload sparse tables (e.g. DeepSeek-V4.1 Engram) are optimizer-owned
    # but never produce dense parameter grads; the runner records their names.
    exempt = set(annotations.get("dense_gradient_exemptions", ()))
    # Parameters on an inactive loss path remain optimizer-owned, but AdamW
    # does not update them in the captured step.
    inactive = set(annotations.get("inactive_gradient_parameters", ()))
    _require(inactive.isdisjoint(set(gradients) | exempt), "inactive parameters produced gradients")
    _require(
        len(declared) == len(set(declared)) and set(declared) == set(gradients) | exempt | inactive,
        "optimizer ownership differs",
    )
    if exempt:
        # The exemption is only valid with captured sparse work behind it
        # (PR #19 review): every exempted table must show a consumed pending
        # gradient and materialized SparseAdam moments.
        sparse_evidence = annotations.get("sparse_optimizer_validation", {})
        _require(
            set(sparse_evidence) == exempt,
            "sparse optimizer evidence set differs from the dense gradient exemptions",
        )
        for name, record in sparse_evidence.items():
            _require(
                {"exp_avg", "exp_avg_sq"} <= set(record["state_keys"]),
                f"exempted host table {name} reached no SparseAdam moments",
            )
            _require(record["pending_consumed"], f"exempted host table {name} did not consume its pending gradient")
    algorithms = {
        name: group["algorithm"]
        for group in annotations["optimizer_parameter_groups"]
        for name in group["parameter_names"]
    }
    updated = [name for node in optimizers for name in node.annotations["optimizer_updated_parameter_names"]]
    _require(len(updated) == len(set(updated)), "parameter updated more than once")
    _require(
        all(
            node.annotations.get("optimizer_algorithm") == algorithms[name]
            for node in optimizers
            for name in node.annotations["optimizer_updated_parameter_names"]
        ),
        "optimizer update algorithm differs from parameter owner",
    )
    ancestors = set()
    pending = [node.op_id for node in optimizers]
    while pending:
        op_id = pending.pop()
        if op_id not in ancestors:
            ancestors.add(op_id)
            pending.extend(nodes[op_id].predecessors)
    for event in communication:
        if event.get("gradient_reduction"):
            _require(event["op_id"] in ancestors, "gradient reduction disconnected from optimizer")
    _require(all(node.op_id in ancestors for node in clipped), "clip disconnected from optimizer")
    _require(
        all(node.op_id in ancestors for node in corrections),
        "host sparse clip correction disconnected from optimizer",
    )
    memory = annotations["memory_plan"]
    _require(not any("marker imbalance" in note for note in memory.notes), "unbalanced FSDP residency")
    markers = memory.fsdp_residency_events
    _require(
        Counter(event.group_id for event in markers if event.action == "alloc")
        == Counter(event.group_id for event in markers if event.action == "free"),
        "unreleased full parameters",
    )
    device_layout_items = [
        (name, item)
        for name, item in annotations["parameter_layouts"].items()
        if item.get("residency", "device") == "device"
    ]
    host_layouts = [
        item for item in annotations["parameter_layouts"].values() if item.get("residency", "device") == "host"
    ]
    from torchtitan_simulator.memory.layer_scope import parameter_layer_scope

    expected_param_by_layer: Counter[str] = Counter()
    for name, item in device_layout_items:
        size = (
            tensor_volume_bytes(tuple(item["local_shape"]), memory.parameter_storage_dtype)
            if memory.parameter_storage_dtype
            else item["storage_bytes"]
        )
        expected_param_by_layer[parameter_layer_scope(name)] += size
    _require(
        memory.persistent_param_bytes == sum(expected_param_by_layer.values()),
        "local persistent parameter byte mismatch",
    )
    _require(
        isinstance(memory.persistent_param_bytes_by_layer, dict)
        and all(
            isinstance(layer, str) and bool(layer) and type(size) is int and size >= 0
            for layer, size in memory.persistent_param_bytes_by_layer.items()
        ),
        "invalid persistent parameter per-layer map",
    )
    _require(
        "unattributed" not in memory.persistent_param_bytes_by_layer,
        "unattributed persistent parameter layer",
    )
    _require(
        memory.persistent_param_bytes_by_layer == dict(expected_param_by_layer),
        "persistent parameter per-layer breakdown mismatch",
    )
    if host_layouts:
        # Host-resident parameters (Engram CPU tables) carry their own budget;
        # they must stay out of every counted device byte total (PR #19
        # review) and reconcile against the host-side report.
        _require(
            memory.host_param_bytes == sum(item["storage_bytes"] for item in host_layouts),
            "host persistent parameter byte mismatch",
        )
        _require(
            not any(item.kind == "host_parameter" for item in memory.tensor_lifetimes),
            "host-resident parameter leaked into device lifetimes",
        )
    budget_lifetimes = memory.device_budget_lifetimes()
    allocations = {
        f"fsdp_full_param:{event.group_id}:{event.seq_idx}": event.allocation_storage_bytes
        for event in memory.fsdp_residency_events
        if event.action == "alloc"
    }
    inventory = [
        item
        for item in budget_lifetimes
        if item.resident_num_bytes and item.birth_seq <= memory.peak_seq_idx <= item.death_seq
    ]
    deltas = Counter()
    for item in budget_lifetimes:
        _require(item.resident_num_bytes >= 0 and item.birth_seq <= item.death_seq, "invalid lifetime interval")
        deltas[item.birth_seq] += item.resident_num_bytes
        deltas[item.death_seq + 1] -= item.resident_num_bytes
    active = 0
    peak = 0
    for seq in sorted(deltas):
        active += deltas[seq]
        peak = max(peak, active)
    _require(peak == memory.peak_active_bytes, "lifetime sweep peak differs from estimator")
    _require(sum(item.resident_num_bytes for item in inventory) == memory.peak_active_bytes, "peak byte mismatch")
    keys = [
        key.partition(":")[0]
        for item in inventory
        for key in ([item.storage_key] if item.storage_key else [key for key, _ in allocations[item.tensor_id]])
    ]
    _require(len(keys) == len(set(keys)), "duplicate peak storage")
    if memory.optimizer_state_bytes is None:
        _require(
            memory.optimizer_state_bytes_by_layer is None,
            "optimizer state per-layer breakdown must be None when total is unavailable",
        )
    else:
        states = [item for item in memory.tensor_lifetimes if item.kind == "optimizer_state"]
        _require(len({item.storage_key for item in states}) == len(states), "duplicate optimizer state storage")
        _require(memory.optimizer_state_storage_count == len(states), "optimizer state count differs")
        _require(
            memory.optimizer_state_bytes == sum(item.resident_num_bytes for item in states),
            "optimizer state bytes differ",
        )
        _require(
            isinstance(memory.optimizer_state_bytes_by_layer, dict)
            and all(
                isinstance(layer, str) and bool(layer) and type(size) is int and size >= 0
                for layer, size in memory.optimizer_state_bytes_by_layer.items()
            ),
            "invalid optimizer state per-layer map",
        )
        _require(
            memory.optimizer_state_bytes_by_layer is not None
            and sum(memory.optimizer_state_bytes_by_layer.values()) == memory.optimizer_state_bytes,
            "optimizer state per-layer byte sum mismatch",
        )
        steady_deltas = Counter()
        end = max((item.death_seq for item in budget_lifetimes), default=0)
        for item in budget_lifetimes:
            state = item.kind == "optimizer_state"
            steady_deltas[-1 if state else item.birth_seq] += item.resident_num_bytes
            steady_deltas[(end if state else item.death_seq) + 1] -= item.resident_num_bytes
        steady_active = steady_peak = 0
        for seq in sorted(steady_deltas):
            steady_active += steady_deltas[seq]
            steady_peak = max(steady_peak, steady_active)
        _require(steady_peak == memory.steady_state_peak_active_bytes, "steady-state lifetime sweep peak differs")
        steady_phases = [
            value
            for value in (
                memory.steady_state_forward_peak_active_bytes,
                memory.steady_state_backward_peak_active_bytes,
                memory.steady_state_optimizer_peak_active_bytes,
            )
            if value is not None
        ]
        _require(len(steady_phases) == 3, "missing steady-state phase peak")
        _require(memory.steady_state_peak_active_bytes == max(steady_phases), "steady-state phase peaks differ")
    refs = defaultdict(set)
    for ref in memory.initial_tensors:
        refs[ref.tensor_id].add((ref.storage_key, ref.shape, ref.dtype))
    for event in memory.raw_events:
        for ref in (*event.inputs, *event.outputs):
            refs[ref.tensor_id].add((ref.storage_key, ref.shape, ref.dtype))
    slots = memory.autograd_saved_tensors
    _require(bool(slots), "missing actual autograd saves")
    for slot in slots:
        _require(slot.release_seq >= slot.pack_seq, "saved slot not released")
        if slot.unpack_seq >= 0:
            _require(slot.pack_seq <= slot.unpack_seq <= slot.release_seq, "invalid saved slot interval")
            _require(
                (slot.storage_key, slot.shape, slot.dtype) in refs[slot.tensor_id],
                f"saved value lacks captured provenance: {slot}; refs={refs[slot.tensor_id]}",
            )
    return {
        "graph_nodes": len(nodes),
        "native_dispatch_nodes": len(native_ids),
        "templates": len(templates),
        "actions": len(plan.action_map),
        "data_slots": len(plan.data_slots),
        "communication_events": len(communication),
        "gradient_parameters": len(gradients),
        "saved_slots": len(slots),
        "peak_active_bytes": memory.peak_active_bytes,
        "persistent_param_bytes": memory.persistent_param_bytes,
        "peak_storage_unique": True,
        "graph_acyclic": True,
        "scope": "Meta single-microbatch F/B/clip/optimizer; no hardware numeric or timing validation",
    }
