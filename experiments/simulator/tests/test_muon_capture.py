# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections import Counter
from dataclasses import replace

import pytest
from torchtitan.distributed.flex_shard.dist_muon import DistMuon
from torchtitan_simulator.config import SimulationConfig, prepare_config
from torchtitan_simulator.runner import simulate
from torchtitan_simulator.runtime import meta_runtime
from torchtitan_simulator.validation import validate_workload


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"world_size": 2},
        {"world_size": 4},
        {"world_size": 2, "data_parallel_replicate_degree": 2, "data_parallel_shard_degree": 1},
        {"world_size": 4, "data_parallel_replicate_degree": 2},
        {"world_size": 8, "data_parallel_replicate_degree": 2, "expert_parallel_degree": 2, "logical_rank": 5},
        {"world_size": 4, "expert_parallel_degree": 2},
        {"world_size": 8, "expert_parallel_degree": 2, "logical_rank": 7},
        {"world_size": 8, "expert_parallel_degree": 4, "num_mtp_modules": 1},
        {"world_size": 4, "expert_parallel_degree": 2, "activation_checkpoint_mode": "full"},
        {"world_size": 4, "expert_parallel_degree": 2, "memory_offload_ac_saved_tensors": True},
    ],
    ids=[
        "single",
        "fsdp",
        "fsdp4-ep1",
        "ddp",
        "hsdp",
        "hsdp-ep-rank5",
        "ep",
        "expert-shard-rank7",
        "ep4-mtp",
        "ep-full-ac",
        "ep-activation-offload",
    ],
)
def test_dsv4_muon_captures_native_updates_communication_and_state(kwargs):
    options = SimulationConfig(optimizer_name="Muon", muon_ns_steps=2, **kwargs)
    prepare_config(options)  # Load the normal NPU package patches before testing scoped restoration.
    original = (DistMuon._validate_parameter_storage, DistMuon._validate_plan_across_ranks, DistMuon._apply_update)
    workload = simulate(options)
    assert original == (
        DistMuon._validate_parameter_storage,
        DistMuon._validate_plan_across_ranks,
        DistMuon._apply_update,
    )
    assert validate_workload(workload)["graph_acyclic"]
    annotations = workload.iteration.schedule.annotations
    groups = annotations["optimizer_parameter_groups"]
    owners = {name: group["algorithm"] for group in groups for name in group["parameter_names"]}
    experts = [name for name in owners if ".inner_experts." in name]
    assert len(experts) == (15 if kwargs.get("num_mtp_modules") else 12)
    assert all(owners[name] == "DistMuon" for name in experts)
    assert owners["tok_embeddings.weight"] == "AdamW"
    nodes = list(workload.step_templates["s0_OPTIMIZER"].nodes.values())
    counts = Counter(node.annotations["raw_op_type"] for node in nodes)
    assert counts["aten._fused_adamw_.default"] == 1
    assert counts["aten.bmm.default"] > 0 and counts["aten.baddbmm.default"] > 0
    updates = [node for node in nodes if node.annotations.get("optimizer_algorithm") == "DistMuon"]
    assert all(node.annotations["raw_op_type"] == "aten.add_.Tensor" for node in updates)
    assert {name for node in updates for name in node.annotations["optimizer_updated_parameter_names"]} == {
        name for name, owner in owners.items() if owner == "DistMuon"
    }
    # One FP32 momentum for Muon; two FP32 moments and a scalar step for AdamW.
    layouts = annotations["parameter_layouts"]
    expected_state_bytes = sum(
        layouts[name]["storage_bytes"] * (1 if owner == "DistMuon" else 2) + (0 if owner == "DistMuon" else 4)
        for name, owner in owners.items()
    )
    assert annotations["memory_plan"].optimizer_state_bytes == expected_state_bytes
    assert "not_performed_single_logical_rank" in annotations["runtime_capabilities"]["muon_peer_plan_validation"]
    if kwargs.get("world_size", 1) == 1:
        assert counts["c10d.alltoall_base_.default"] == 0
        assert counts["aten.mm.default"] + counts["aten.bmm.default"] == 68 * 2
        assert counts["aten.addmm.default"] + counts["aten.baddbmm.default"] == 68 * 2 * 2
        # Removing a real update must fail even when weight decay still exists.
        missing = updates[0]
        names = missing.annotations.pop("optimizer_updated_parameter_names")
        try:
            with pytest.raises(RuntimeError, match="optimizer update set differs"):
                validate_workload(workload)
        finally:
            missing.annotations["optimizer_updated_parameter_names"] = names
        names.append(names[0])
        try:
            with pytest.raises(RuntimeError, match="parameter updated more than once"):
                validate_workload(workload)
        finally:
            names.pop()
        algorithm = missing.annotations["optimizer_algorithm"]
        missing.annotations["optimizer_algorithm"] = "AdamW"
        try:
            with pytest.raises(RuntimeError, match="optimizer update algorithm differs"):
                validate_workload(workload)
        finally:
            missing.annotations["optimizer_algorithm"] = algorithm
    elif kwargs.get("data_parallel_shard_degree") == 1:
        assert counts["c10d.alltoall_base_.default"] == 0
    else:
        assert counts["c10d.alltoall_base_.default"] > 0
        for node in nodes:
            if node.annotations["raw_op_type"] != "c10d.alltoall_base_.default":
                continue
            facts = node.attrs["collective_facts"]
            assert facts["source"] == "torchtitan_muon_packed_routes_v1"
            # A shared WORLD or an HSDP subgroup still carries sharded optimizer data.
            assert node.annotations["comm_dim"] == node.annotations["group_name"] == "fsdp"
            assert "unresolved_fields" not in facts
            group = facts["ordered_group"]
            index = group.index(kwargs.get("logical_rank", 0))
            sends, receives = facts["send_rows"], facts["recv_rows"]
            assert len(group) == len(sends) == len(receives)
            assert receives == [list(column) for column in zip(*sends, strict=True)]
            assert sends[index] == list(node.attrs["input_split_sizes"])
            assert receives[index] == list(node.attrs["output_split_sizes"])
            assert facts["rank_input_shapes"][index] == list(node.inputs[-1].shape)
            assert facts["rank_output_shapes"][index] == list(node.outputs[0].shape)


def test_muon_world_and_expert_shards_keep_both_directions_separate_from_ep():
    # Rank 0 stores dense parameters across WORLD and expert parameters on even ranks.
    # The two return trips must retain each storage axis without relabelling token routing.
    workload = simulate(
        SimulationConfig(
            optimizer_name="Muon",
            muon_ns_steps=2,
            world_size=8,
            data_parallel_shard_degree=8,
            expert_parallel_degree=2,
            seq_len=128,
            local_batch_size=1,
            global_batch_size=8,
        )
    )
    optimizer = workload.step_templates["s0_OPTIMIZER"].nodes.values()
    packed = [n for n in optimizer if n.annotations["raw_op_type"] == "c10d.alltoall_base_.default"]
    assert Counter(n.annotations["group_key"] for n in packed) == {"dp_shard": 2, "efsdp": 2}
    for node in packed:
        axis = node.annotations["group_key"]
        assert node.attrs["native_spmd_axis"] == axis
        assert node.annotations["comm_dim"] == node.annotations["group_name"] == "fsdp"
        if axis == "dp_shard":
            assert node.annotations["raw_group_name"] == "0"
            assert node.attrs["collective_facts"]["ordered_group"] == list(range(8))
        else:
            assert node.attrs["collective_facts"]["ordered_group"] == [0, 2, 4, 6]
    events = workload.iteration.schedule.annotations["communication_events"]
    routing = [e for e in events if e["comm_primitive"] == "all_to_all" and e["comm_ranks"] == [[0, 1]]]
    assert Counter(e["comm_dim"] for e in routing) == {"ep": 28}


def test_muon_packed_capture_preserves_local_splits_when_rank_order_is_unverified(monkeypatch):
    from torchtitan.distributed.flex_shard import _optimizer_reshard_schedule as schedules

    options = SimulationConfig(optimizer_name="Muon", muon_ns_steps=2, world_size=2)
    prepare_config(options)
    build_schedule = schedules._build_packed_all_to_all_schedule

    def reverse_schedule_order(*args, **kwargs):
        schedule = build_schedule(*args, **kwargs)
        return replace(schedule, participants=schedule.participants[::-1])

    monkeypatch.setattr(schedules, "_build_packed_all_to_all_schedule", reverse_schedule_order)
    workload = simulate(options)
    packed = [
        node
        for node in workload.step_templates["s0_OPTIMIZER"].nodes.values()
        if node.annotations["raw_op_type"] == "c10d.alltoall_base_.default"
    ]
    assert packed
    for node in packed:
        facts = node.attrs["collective_facts"]
        # A schedule inconsistent with its process group cannot certify a storage axis.
        assert "native_spmd_axis" not in node.attrs
        assert node.annotations["comm_dim"] == node.annotations["raw_group_name"] == "0"
        assert facts["ordered_group"] == [0, 1]
        assert facts["unresolved_fields"] == ["a2a_full_group_split_facts"]
        assert "send_rows" not in facts
        assert "recv_rows" not in facts
        assert sum(node.attrs["input_split_sizes"]) == node.inputs[-1].shape[0]
        assert sum(node.attrs["output_split_sizes"]) == node.outputs[0].shape[0]


def test_muon_meta_adaptation_restores_after_exception():
    prepared = prepare_config(SimulationConfig(optimizer_name="Muon"))
    original = (DistMuon._validate_parameter_storage, DistMuon._validate_plan_across_ranks, DistMuon._apply_update)
    with pytest.raises(RuntimeError, match="intentional failure"), meta_runtime() as runtime:
        runtime.configure_model(prepared)
        assert DistMuon._validate_parameter_storage is not original[0]
        raise RuntimeError("intentional failure")
    assert original == (
        DistMuon._validate_parameter_storage,
        DistMuon._validate_plan_across_ranks,
        DistMuon._apply_update,
    )


@pytest.mark.parametrize(
    "replicate_degree, shard_degree, expected_rows",
    [(8, 1, 256), (1, 8, 32), (2, 4, 64), (1, 16, 16)],
    ids=["pure-replication", "fsdp", "hsdp", "fsdp16"],
)
def test_ep1_muon_captures_expert_updates_with_native_storage(replicate_degree, shard_degree, expected_rows):
    workload = simulate(
        SimulationConfig(
            optimizer_name="Muon",
            muon_ns_steps=2,
            world_size=replicate_degree * shard_degree,
            data_parallel_replicate_degree=replicate_degree,
            data_parallel_shard_degree=shard_degree,
        )
    )
    assert validate_workload(workload)["graph_acyclic"]
    expert = "layers.0.moe.routed_experts.inner_experts.w1_EFD"
    layout = workload.iteration.schedule.annotations["parameter_layouts"][expert]
    assert layout["original_shape"] == (4, 256, 256)
    assert layout["local_shape"] == (4, expected_rows, 256)

    nodes = workload.step_templates["s0_OPTIMIZER"].nodes.values()
    assert any(
        node.annotations.get("optimizer_algorithm") == "DistMuon"
        and expert in node.annotations.get("optimizer_updated_parameter_names", ())
        for node in nodes
    )
    counts = Counter(node.annotations["raw_op_type"] for node in nodes)
    assert counts["aten.bmm.default"] > 0
    assert (counts["c10d.alltoall_base_.default"] > 0) == (shard_degree > 1)


def test_ep1_expert_storage_follows_expert_count_and_optimizer():
    from torchtitan_simulator.model_overrides import ModelOverrides, MoEOverrides

    # Eight experts keep whole matrices on eight FSDP shards; world size alone
    # must not decide whether the layout is supported.
    muon = simulate(
        SimulationConfig(
            optimizer_name="Muon",
            muon_ns_steps=2,
            world_size=8,
            model_overrides=ModelOverrides(moe_args=MoEOverrides(num_experts=8)),
        )
    )
    assert validate_workload(muon)["graph_acyclic"]
    muon_layout = muon.iteration.schedule.annotations["parameter_layouts"]
    assert muon_layout["layers.0.moe.routed_experts.inner_experts.w1_EFD"]["local_shape"] == (1, 256, 256)

    adamw = simulate(SimulationConfig(optimizer_name="AdamW", world_size=8))
    assert validate_workload(adamw)["graph_acyclic"]
    adamw_layout = adamw.iteration.schedule.annotations["parameter_layouts"]
    assert adamw_layout["layers.0.moe.routed_experts.inner_experts.w1_EFD"]["local_shape"] == (4, 32, 256)
