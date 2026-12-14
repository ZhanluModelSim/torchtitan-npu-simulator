# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Omni's optional row-sharded Engram execution and host sparse training contract."""

from collections import Counter
from dataclasses import replace

import pytest
import torch
from torchtitan_simulator.config import SimulationConfig, build_meta_model, prepare_config
from torchtitan_simulator.runner import simulate

from torchtitan_npu.models.omni100t.layers import MemoryLayer, Omni100TDsaGeometry


def test_cpu_host_hash_matches_dense_repeated_and_invalid_orders():
    cfg = Omni100TDsaGeometry()
    dense = MemoryLayer(cfg, 3)
    host = MemoryLayer(replace(cfg, host_engram=True), 3)
    table = host.table
    with torch.no_grad():
        table.weight.copy_(dense.table)
    ids = torch.tensor([[-1, -1, 2, 5, 2, 5, 2, 5], [-1, -1, 2, 5, -1, 2, 5, 2]])
    actual = host._lookup(ids, 6)
    expected = dense._lookup(ids, 6)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual[:, 0].count_nonzero() == 0
    gradient = torch.arange(actual.numel(), dtype=torch.float32).reshape_as(actual)
    expected.backward(gradient)
    actual.backward(gradient)
    pending = table.pending_sparse_grad()
    assert pending.is_sparse and table.weight.grad is None
    torch.testing.assert_close(pending.to_dense(), dense.table.grad)
    assert pending.coalesce()._nnz() < 2 * 6 * 4
    optimizer = torch.optim.SparseAdam([table.weight], lr=8e-4)
    before = table.weight.detach().clone()
    table.prepare_sparse_optimizer_step()
    optimizer.step()
    table.mark_sparse_step_complete()
    assert table.pending_sparse_grad() is None
    changed = (before != table.weight).any(dim=-1)
    assert changed.any() and not changed.all()
    assert torch.equal(changed, dense.table.grad.any(dim=-1))
    # A subsequent all-padding batch must not move a previously hit row.
    saved = table.weight.detach().clone()
    host._lookup(torch.full_like(ids, -1), 6).sum().backward()
    assert table.pending_sparse_grad()._nnz() == 0
    table.prepare_sparse_optimizer_step()
    optimizer.step()
    torch.testing.assert_close(table.weight, saved, rtol=0, atol=0)


def test_full_host_engram_keeps_all_parameters_and_table_shapes():
    prepared = prepare_config(SimulationConfig(config="omni100t_dsa_host", seq_len=2048))
    model = build_meta_model(prepared)
    tables = [param for name, param in model.named_parameters() if name.endswith(".mem.table.weight")]
    assert len(tables) == 24
    assert all(param.is_meta and param.shape == (574_400_000, 1024) for param in tables)
    assert sum(param.numel() for param in model.parameters()) == 99_897_605_121_028


@pytest.mark.parametrize(("world", "ep", "rank"), [(1, 1, 0), (8, 2, 0), (12, 4, 11)])
def test_host_rows_and_gradient_reach_owners_and_sparse_optimizer(world, ep, rank):
    workload = simulate(
        SimulationConfig(
            config="omni100t_dsa_tiny_host",
            seq_len=7,
            world_size=world,
            logical_rank=rank,
            expert_parallel_degree=ep,
            memory_offload_ac_saved_tensors=True,
            memory_offload_optimizer_states=True,
        )
    )
    annotations = workload.iteration.schedule.annotations
    assert annotations["capture_validation"]["graph_acyclic"]
    assert annotations["capture_validation"]["peak_storage_unique"]
    layouts = annotations["parameter_layouts"]
    tables = {name: item for name, item in layouts.items() if item["residency"] == "host"}
    assert len(tables) == 4
    count, remainder = divmod(4 * 997, world)
    rows = count + int(rank < remainder)
    assert all(item["original_shape"] == (3988, 16) and item["local_shape"] == (rows, 16) for item in tables.values())
    memory = annotations["memory_plan"]
    assert memory.host_param_bytes == 4 * rows * 16 * 4
    assert memory.host_optimizer_state_bytes == 2 * memory.host_param_bytes
    assert annotations["optimizer_transfer_plan"]["transfer_bytes_per_direction"] == memory.optimizer_state_bytes
    evidence = annotations["sparse_optimizer_validation"]
    assert len(evidence) == 4
    assert all(item["pending_consumed"] for item in evidence.values())
    assert not tables.keys() & annotations["gradient_validation"].keys()

    nodes = [node for step in workload.step_templates.values() for node in step.nodes.values()]
    raw = Counter(n.annotations["raw_op_type"] for n in nodes)
    assert raw["system3_sim.sparse_adam_update.default"] == 4
    assert raw["aten._grouped_mm.default"] == (90 if world > 1 else 0)
    assert not any(
        n.annotations["raw_op_type"] == "aten.embedding_dense_backward.default" and n.outputs[0].shape == (3988, 16)
        for n in nodes
    )
    traffic = [n for n in nodes if "engram_transfer" in n.attrs]
    assert Counter(
        (n.annotations["phase"], n.attrs["engram_transfer"]["direction"], n.attrs["engram_transfer"]["bytes"])
        for n in traffic
    ) == {("forward", "d2h", 28 * 8): 4, ("forward", "h2d", 28 * 16 * 4): 4, ("backward", "d2h", 28 * 16 * 4): 4}
    for copy in traffic:
        assert copy.predecessors and copy.successors
        if copy.attrs["engram_transfer"]["direction"] == "h2d":
            assert any(
                req.op_id in copy.predecessors and req.annotations["module_path"] == copy.annotations["module_path"]
                for req in traffic
            )
    if world > 1:
        routed = [
            node.attrs["collective_facts"]
            for node in nodes
            if node.attrs.get("collective_facts", {}).get("source") == "omni_engram_balanced_lookup_v1"
        ]
        assert len(routed) == 32
        for plan in routed:
            sends = plan["send_rows"]
            assert plan["recv_rows"] == [list(col) for col in zip(*sends, strict=True)]
            assert all(sum(row) in {len(sends), 28} for row in sends)
        exchanges = [event for event in annotations["communication_events"] if event["comm_primitive"] == "all_to_all"]
        # 50 MoE exchanges. Each table adds counts, ids, returned rows and gradient rows per axis.
        assert len(exchanges) == 50 + 4 * 4 * 2
        assert Counter(tuple(event["comm_ranks"][0]) for event in exchanges) == {
            tuple(range(rank // ep * ep, rank // ep * ep + ep)): 50 + 16,
            tuple(range(rank % ep, world, ep)): 16,
        }
