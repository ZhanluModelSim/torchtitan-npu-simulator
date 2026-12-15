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


@pytest.mark.parametrize(("world", "ep", "rank"), [(1, 1, 0), (8, 2, 0), (12, 4, 11), (64, 4, 63)])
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
    assert raw["virt.sparse_adam_update.default"] == 4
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
        # Four host tables plus two token lookups and one PLE lookup.
        # Each adds counts, ids, returned rows and gradient rows per axis.
        vocab = [
            n for n in nodes if n.attrs.get("collective_facts", {}).get("source") == "omni_vocab_balanced_lookup_v1"
        ]
        assert Counter(n.annotations["phase"] for n in vocab) == {"forward": 18, "backward": 6}
        # Counts must reach the ID exchange before the variable-size payload is issued.
        forward = [n for n in vocab if n.annotations["phase"] == "forward"]
        by_id = {n.op_id: n for n in nodes}
        for offset in range(0, len(forward), 6):
            for axis in (0, 2):
                counts, requests = forward[offset + axis : offset + axis + 2]
                assert any(counts.op_id in by_id[op].predecessors for op in requests.predecessors)
        if world == 64:
            # 1000 rows split into shards of 16 leaves the final rank empty.
            # It still requests its own tokens, and services no peer requests.
            assert layouts["model.embed.weight"]["local_shape"] == (0, 64)
            assert layouts["model.ple.weight"]["local_shape"] == (0, 128)
            assert all(node.outputs[0].shape == (0,) for node in forward[3::6])
            assert all(node.outputs[0].shape[0] == 7 for node in forward[5::6])
        assert len(exchanges) == 50 + 7 * 4 * 2
        assert Counter(tuple(event["comm_ranks"][0]) for event in exchanges) == {
            tuple(range(rank // ep * ep, rank // ep * ep + ep)): 50 + 28,
            tuple(range(rank % ep, world, ep)): 28,
        }


@pytest.mark.parametrize(
    ("replicas", "mode", "offload"), [(2, "full", True), (4, "selective", False), (4, "none", True)]
)
def test_hsdp_gradient_groups_and_checkpoint_replay(replicas, mode, offload):
    run = simulate(
        SimulationConfig(
            config="omni100t_dsa_tiny_host",
            seq_len=8,
            world_size=8,
            logical_rank=7,
            expert_parallel_degree=2,
            data_parallel_replicate_degree=replicas,
            enable_omni_fusion=True,
            activation_checkpoint_mode=mode,
            memory_offload_ac_saved_tensors=True,
            memory_offload_optimizer_states=offload,
        )
    )
    ann = run.iteration.schedule.annotations
    assert ann["capture_validation"]["graph_acyclic"]
    assert ann["memory_plan"].offload_optimizer_states is offload
    layouts = ann["parameter_layouts"]
    for name in ("model.ple.weight", "lm_head.weight", "model.embed.weight"):
        assert layouts[name]["mesh_shape"] == (replicas, 8 // replicas)
        assert layouts[name]["local_shape"][0] == 1000 // (8 // replicas)
        assert layouts[name]["local_shape"] == ann["gradient_validation"][name]["local_shape"]
    assert layouts["model.layers.2.ffn.w_gate"]["local_shape"][0] == 8 // 2 * 32 // (4 // replicas)
    assert layouts["model.layers.3.mem.table.weight"]["local_shape"] == (498, 16)
    events = ann["communication_events"]
    sums = [event for event in events if event["comm_primitive"] == "allreduce" and event["gradient_reduction"]]
    # 16 decoder layers, two MTP heads, root, ten expert groups,
    # two token lookups, PLE and the streamed output projection.
    assert len(sums) == 16 + 2 + 1 + 10 + 4
    assert all(event["dtype"] == "bfloat16" for event in sums)
    assert all(
        ann["gradient_validation"][name]["dtype"] == "torch.float32"
        for name in ("model.ple.weight", "lm_head.weight", "model.embed.weight")
    )
    assert all(tuple(event["comm_ranks"][0]) == tuple(range(8 // replicas - 1, 8, 8 // replicas)) for event in sums)
    nodes = [node for template in run.step_templates.values() for node in template.nodes.values()]
    assert sum(node.annotations["raw_op_type"] == "virt.sparse_adam_update.default" for node in nodes) == 4
    lookup = [
        node
        for node in nodes
        if node.annotations["phase"] == "forward"
        and node.attrs.get("collective_facts", {}).get("source") == "omni_engram_balanced_lookup_v1"
    ]
    axes = 3 if replicas == 2 else 2
    assert len(lookup) == 4 * axes * 3
    by_id = {node.op_id: node for node in nodes}
    for offset in range(0, len(lookup), axes * 3):
        for axis in range(axes):
            start = offset + axis * 2
            counts, requests = lookup[start : start + 2]
            assert any(counts.op_id in by_id[op].predecessors for op in requests.predecessors)
    replay = [node for node in nodes if node.annotations.get("is_recompute", False)]
    assert bool(replay) == (mode != "none")
    if replay:
        assert any(node.annotations["raw_op_type"] == "aten.linalg_solve_triangular.default" for node in replay)
        exchanges = [node for node in replay if node.op_type == "all_to_all"]
        assert bool(exchanges) == (mode == "full")


def test_context_sharding_captures_separate_activation_and_replica_reductions():
    workload = simulate(
        SimulationConfig(
            config="omni100t_dsa_tiny_host",
            seq_len=14,
            world_size=8,
            logical_rank=7,
            expert_parallel_degree=2,
            data_parallel_replicate_degree=2,
            context_parallel_degree=2,
            activation_checkpoint_mode="selective",
            enable_omni_fusion=True,
            memory_offload_ac_saved_tensors=True,
        )
    )
    ann = workload.iteration.schedule.annotations
    assert ann["parameter_layouts"]["model.ple.weight"]["local_shape"] == (250, 128)
    events = ann["communication_events"]
    activation_rs = [r for r in events if r["comm_primitive"] == "reduce_scatter" and not r["gradient_reduction"]]
    # Ten KV writer pairs, four fast-weight inputs, two MTP KV pairs.
    assert len(activation_rs) == 2 * 10 + 4 + 2 * 2
    assert all(tuple(r["comm_ranks"][0]) == (6, 7) for r in activation_rs)
    replay = [
        n
        for step in workload.step_templates.values()
        for n in step.nodes.values()
        if n.annotations.get("is_recompute", False) and "engram_transfer" in n.attrs
    ]
    assert Counter((n.attrs["engram_transfer"]["direction"], n.attrs["engram_transfer"]["bytes"]) for n in replay) == {
        ("d2h", 7 * 4 * 8): 4,
        ("h2d", 7 * 4 * 16 * 4): 4,
    }


@pytest.mark.parametrize(("cp", "seq"), [(2, 7), (4, 16)])
def test_context_sharding_rejects_unsupported_partitions(cp, seq):
    with pytest.raises(ValueError, match="Omni CP"):
        prepare_config(
            SimulationConfig(
                config="omni100t_dsa_tiny_host",
                seq_len=seq,
                world_size=8,
                expert_parallel_degree=2,
                context_parallel_degree=cp,
            )
        )
