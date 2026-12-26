# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch.distributed as dist
from torchtitan_simulator.capture.comm_events import (
    _group_name,
    _resolve_comm_ranks,
    _resolve_world_size,
)


def test_functional_mesh_axis_resolves_actual_group_instead_of_tuple_length(monkeypatch):
    class Group:
        group_name = "expert-shard"

        def size(self):
            return 4

    group = Group()

    class Mesh:
        def get_group(self, axis):
            assert axis == "efsdp"
            return group

    monkeypatch.setattr(dist, "get_process_group_ranks", lambda pg: [8, 10, 12, 14] if pg is group else [])
    mesh_group = (Mesh(), "efsdp")
    assert _resolve_world_size(mesh_group) == 4
    assert _group_name(mesh_group) == "expert-shard"
    assert _resolve_comm_ranks(mesh_group) == [[8, 10, 12, 14]]
    assert _resolve_comm_ranks([8, 10, 12, 14]) == [[8, 10, 12, 14]]


def test_numeric_name_and_process_group_preserve_the_same_members(monkeypatch):
    class Group:
        group_name = "0"

        def size(self):
            return 2

    group = Group()
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda value: [0, 1] if value is group else [])
    monkeypatch.setattr(
        dist.distributed_c10d,
        "_resolve_process_group",
        lambda value: group if value == "0" else value,
    )
    for native in (group, "0"):
        assert _resolve_world_size(native) == 2
        assert _group_name(native) == "0"
        assert _resolve_comm_ranks(native) == [[0, 1]]


def test_world_ep_preserves_native_exchange_alongside_tp_subgroups(tmp_path):
    from torchtitan_simulator.config import SimulationConfig
    from torchtitan_simulator.runner import simulate

    workload = simulate(
        SimulationConfig(
            config="deepseek_v4_smoketest",
            world_size=4,
            logical_rank=3,
            tensor_parallel_degree=2,
            expert_parallel_degree=4,
            local_batch_size=1,
            global_batch_size=4,
            seq_len=128,
            output_dir=str(tmp_path),
        )
    )
    annotations = workload.iteration.schedule.annotations
    events = annotations["communication_events"]
    groups = annotations["rank_table"]["groups"]
    assert groups["ep"].tolist() == [[0, 1, 2, 3]]
    assert groups["tp"].tolist() == [[0, 1], [2, 3]]
    tp = [event for event in events if event["group_key"] == "tp"]
    assert tp and all(event["comm_ranks"] == [[2, 3]] for event in tp)
    exchanges = [event for event in events if event["comm_primitive"] == "all_to_all"]
    nodes = {node.op_id: node for template in workload.step_templates.values() for node in template.nodes.values()}
    assert exchanges
    matrices = []
    for event in exchanges:
        assert event["group_key"] == event["comm_dim"] == "ep"
        assert event["comm_ranks"] == [[0, 1, 2, 3]]
        node = nodes[event["op_id"]]
        assert node.annotations["group_key"] == "ep"
        facts = node.attrs["collective_facts"]
        assert list(facts["ordered_group"]) == [0, 1, 2, 3]
        if facts.get("send_rows") is not None:
            matrices.extend((facts["send_rows"], facts["recv_rows"]))
    assert matrices
    for rows in matrices:
        assert len(rows) == 4 and all(len(row) == 4 for row in rows)
