# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Nonzero-rank CP interactions with full-world FSDP and DP replication."""

from collections import Counter
from math import prod

import pytest
from torchtitan_simulator.config import SimulationConfig
from torchtitan_simulator.runner import simulate
from torchtitan_simulator.validation import validate_workload


@pytest.mark.parametrize("config", ["qwen3_32b_smoketest", "qwen3_5_debugmodel"])
@pytest.mark.parametrize("replicate", [1, 2], ids=["cp-fsdp", "cp-dp-replicate"])
def test_qwen_cp_preserves_actual_mixed_parallel_process_groups(config, replicate):
    workload = simulate(
        SimulationConfig(
            config=config,
            seq_len=16,
            world_size=4,
            logical_rank=3,
            context_parallel_degree=2,
            data_parallel_replicate_degree=replicate,
            local_batch_size=1,
            global_batch_size=2,
            activation_checkpoint_mode="full",
        )
    )
    assert validate_workload(workload)["graph_acyclic"]
    annotations = workload.iteration.schedule.annotations
    events = annotations["communication_events"]
    nodes = {node.op_id: node for graph in workload.step_templates.values() for node in graph.nodes.values()}

    cp = [event for event in events if event["comm_dim"] == "cp"]
    expected = (
        {"all_to_all": 48, "allgather": 10, "reduce_scatter": 4}
        if config == "qwen3_5_debugmodel"
        else {"all_to_all": 24, "allgather": 16, "reduce_scatter": 8}
    )
    assert Counter(event["comm_primitive"] for event in cp) == expected
    for event in cp:
        assert event["comm_ranks"] == [[2, 3]]
        assert event["world_size"] == 2
        assert event["raw_group_name"] != "cp"

    expected_fsdp = [0, 1, 2, 3] if replicate == 1 else [2, 3]
    fsdp = [
        event
        for event in events
        if event["group_name"] == "fsdp" and event["comm_primitive"] in {"allgather", "reduce_scatter"}
    ]
    assert fsdp
    for event in fsdp:
        assert event["comm_ranks"] == [expected_fsdp]
        assert event["group_key"]
        assert "group_key_issue" not in event
        matrix = annotations["rank_table"]["groups"][event["group_key"]]
        assert matrix.tolist() == ([[0, 1, 2, 3]] if replicate == 1 else [[0, 1], [2, 3]])
        assert event["world_size"] == len(expected_fsdp)
        assert event["raw_group_name"] != "fsdp"
        facts = nodes[event["op_id"]].attrs["collective_facts"]
        assert facts["ordered_group"] == expected_fsdp
        assert "unresolved_fields" not in facts
        input_elements = prod(event["input_shapes"][0])
        output_elements = prod(event["output_shapes"][0])
        assert (
            output_elements == input_elements * len(expected_fsdp)
            if event["comm_primitive"] == "allgather"
            else input_elements == output_elements * len(expected_fsdp)
        )

    if replicate == 2:
        replicate_events = [event for event in events if event["group_name"] == "dp_replicate"]
        assert replicate_events
        for event in replicate_events:
            assert event["comm_primitive"] == "allreduce"
            assert event["comm_ranks"] == [[1, 3]]
            assert event["world_size"] == 2
            assert nodes[event["op_id"]].attrs["collective_facts"]["ordered_group"] == [1, 3]

    if config == "qwen3_5_debugmodel":
        reset_ag = [
            node
            for node in nodes.values()
            if node.annotations["raw_op_type"] == "_c10d_functional.all_gather_into_tensor.default"
            and node.inputs[0].dtype == "bool"
        ]
        assert len(reset_ag) == 2
        assert all(node.annotations["execution_kind"] == "original_forward" for node in reset_ag)
        for node in reset_ag:
            event = next(event for event in events if event["op_id"] == node.op_id)
            assert event["comm_dim"] == "cp"
            assert event["comm_ranks"] == [[2, 3]]
            assert node.attrs["collective_facts"]["ordered_group"] == [2, 3]
