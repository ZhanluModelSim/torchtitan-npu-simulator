# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Actual FSDP group roles survive flattened meshes and shared process groups."""

from collections import Counter
from math import prod

import pytest
from torchtitan_simulator.config import SimulationConfig
from torchtitan_simulator.runner import simulate
from torchtitan_simulator.validation import validate_workload


@pytest.mark.parametrize("config", ["deepseek_v4_smoketest", "kimi_k3_smoketest"], ids=["dsv4", "kimi"])
@pytest.mark.parametrize(
    "world,replicate,rank,dense_ranks,expert_ranks,replicate_ranks",
    [
        (8, 1, 0, tuple(range(8)), (0, 2, 4, 6), ()),
        (16, 2, 0, tuple(range(8)), (0, 2, 4, 6), (0, 8)),
        (16, 2, 15, tuple(range(8, 16)), (9, 11, 13, 15), (7, 15)),
    ],
    ids=["shared-world-group", "flattened-hsdp-group", "flattened-hsdp-last-rank"],
)
def test_fsdp_capture_labels_actual_shard_and_replicate_groups(
    tmp_path, config, world, replicate, rank, dense_ranks, expert_ranks, replicate_ranks
):
    workload = simulate(
        SimulationConfig(
            config=config,
            world_size=world,
            data_parallel_replicate_degree=replicate,
            context_parallel_degree=2,
            expert_parallel_degree=2,
            logical_rank=rank,
            seq_len=256,
            num_mtp_modules=0,
            output_dir=str(tmp_path),
        )
    )
    events = workload.iteration.schedule.annotations["communication_events"]
    nodes = {node.op_id: node for template in workload.step_templates.values() for node in template.nodes.values()}
    shard_events = [event for event in events if event["fsdp_group_id"] and event["comm_primitive"] == "allgather"]
    reductions = [event for event in events if event["gradient_reduction"]]

    assert {tuple(event["comm_ranks"][0]) for event in shard_events} == {dense_ranks, expert_ranks}
    assert {tuple(event["comm_ranks"][0]) for event in reductions if event["comm_primitive"] == "reduce_scatter"} == {
        dense_ranks,
        expert_ranks,
    }
    assert {tuple(event["comm_ranks"][0]) for event in reductions if event["comm_primitive"] == "allreduce"} == (
        {replicate_ranks} if replicate_ranks else set()
    )
    for event in [*shard_events, *reductions]:
        expected = "dp_replicate" if event["comm_primitive"] == "allreduce" else "fsdp"
        node = nodes[event["op_id"]]
        assert event["group_name"] == event["comm_dim"] == expected
        assert node.annotations["group_name"] == node.annotations["comm_dim"] == expected
        assert node.annotations["raw_group_name"] == event["raw_group_name"]
        assert event["raw_group_name"] != expected

    # The same WORLD group can serve FSDP AG/RS and the loss all-reduce.
    loss_events = [
        event for event in events if event["comm_primitive"] == "allreduce" and not event["gradient_reduction"]
    ]
    assert loss_events and all(event["group_name"] == "loss_mesh" for event in loss_events)
    if replicate == 1:
        assert {event["raw_group_name"] for event in loss_events} <= {event["raw_group_name"] for event in shard_events}
    assert any(event["comm_dim"] == "ep" for event in events)
    assert any(event["comm_dim"] == "cp" for event in events)

    table = workload.schedule_plan.annotations["rank_table"]
    assert table is workload.iteration.schedule.annotations["rank_table"]
    assert workload.schedule_plan.dp_degree == world // 2
    for event in events:
        node = nodes[event["op_id"]]
        key = event["group_key"]
        assert key == node.annotations["group_key"]
        assert "group_key_issue" not in event and "group_key_issue" not in node.annotations
        matrix = table["groups"][key]
        assert matrix[(matrix == rank).any(axis=1)].tolist() == event["comm_ranks"]

    dense = [event for event in shard_events if tuple(event["comm_ranks"][0]) == dense_ranks]
    members = dense[0]["comm_ranks"][0]
    assert dense[1]["comm_ranks"][0] is members
    members.reverse()
    with pytest.raises(RuntimeError, match="communication member order differs"):
        validate_workload(workload)


def test_fp8_fsdp_collectives_keep_shard_groups_and_native_reduction(tmp_path):
    workload = simulate(
        SimulationConfig(
            config="deepseek_v4_smoketest",
            world_size=8,
            logical_rank=7,
            data_parallel_replicate_degree=2,
            data_parallel_shard_degree=2,
            context_parallel_degree=2,
            expert_parallel_degree=2,
            local_batch_size=1,
            global_batch_size=8,
            seq_len=512,
            activation_checkpoint_mode="selective",
            enable_quantized_training=True,
            enable_fsdp_allgather_fp8=True,
            output_dir=str(tmp_path),
        )
    )
    validate_workload(workload)
    annotations = workload.iteration.schedule.annotations
    groups = annotations["rank_table"]["groups"]
    assert groups["fsdp"].tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert groups["efsdp"].tolist() == [[0, 2], [1, 3], [4, 6], [5, 7]]
    nodes = {node.op_id: node for template in workload.step_templates.values() for node in template.nodes.values()}
    gathers = Counter()
    reductions = set()
    for event in annotations["communication_events"]:
        if not event["fsdp_group_id"] or event["comm_primitive"] not in {"allgather", "reduce_scatter"}:
            continue
        node = nodes[event["op_id"]]
        payload = node.inputs[-1]
        # Already packed uint8 weights follow the native pass-through path.
        if payload.dtype == "uint8" and event["comm_primitive"] == "allgather":
            continue
        key = event["group_key"]
        facts = node.attrs["collective_facts"]
        members = {"fsdp": [4, 5, 6, 7], "efsdp": [5, 7]}[key]
        assert node.annotations["group_key"] == key
        assert facts["capture_rank"] == 7
        assert facts["ordered_group"] == members
        assert event["comm_ranks"] == [members]
        assert node.outputs[0].dtype == payload.dtype
        if event["comm_primitive"] == "allgather":
            assert payload.dtype in {"float8_e4m3fn", "float8_e8m0fnu"}
            assert prod(node.outputs[0].shape) == prod(payload.shape) * len(members)
            gathers[key, payload.dtype] += 1
        else:
            assert payload.dtype == "float8_e4m3fn"
            assert prod(payload.shape) == prod(node.outputs[0].shape) * len(members)
            reduction = facts["reduction"]
            assert reduction["operation"] == "PREMUL_SUM"
            assert reduction["source"] == "native_reduceop_factor_v1"
            assert reduction["pre_scale"] == reduction["post_scale"] == 1.0
            assert reduction["scale_implemented_by_nodes"] is False
            reductions.add(key)
    assert reductions == {"fsdp", "efsdp"}
    for key in reductions:
        assert gathers[key, "float8_e4m3fn"] == gathers[key, "float8_e8m0fnu"] > 0
