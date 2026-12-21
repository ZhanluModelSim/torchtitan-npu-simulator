# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Context-parallel TND shapes, document-local prefixes, and collective dependencies."""

import pytest
import torch
from torchtitan_simulator.config import SimulationConfig, prepare_capture_config
from torchtitan_simulator.runner import simulate

_INDEXER = "npu.npu_lightning_indexer.default"
_SFA = "npu.npu_sparse_flash_attention.default"
_SFA_GRAD = "npu.npu_sparse_flash_attention_grad.default"
_KL = "npu.npu_sparse_lightning_indexer_grad_kl_loss.default"
_TND_OPS = {_INDEXER, _SFA, _SFA_GRAD, _KL}


def _check_documents(workload, documents, *, heads=4):
    queries, keys = zip(*documents, strict=True)
    prefixes = tuple(key - query for query, key in documents)
    selected = tuple(
        sum(min(16, prefix + i) for i in range(1, size + 1)) for size, prefix in zip(queries, prefixes, strict=True)
    )
    nodes = [node for template in workload.step_templates.values() for node in template.nodes.values()]
    tnd = [node for node in nodes if node.annotations["raw_op_type"] in _TND_OPS]
    assert {node.annotations["raw_op_type"] for node in tnd} == _TND_OPS
    for node in tnd:
        facts = dict(node.attrs["attention_geometry"])
        assert facts["query_lens"] == queries
        assert facts["kv_lens"] == keys
        assert facts["causal_prefix_lens"] == prefixes
        assert facts["dense_qk_pairs"] == sum(query * key for query, key in documents)
        assert facts["effective_qk_pairs"] == sum(selected)
        assert facts["selected_pairs_by_request"] == selected
        assert node.inputs[0].shape[0] == sum(queries)
        assert node.inputs[1].shape == (sum(keys), 1, 16)
        if node.annotations["raw_op_type"] != _INDEXER:
            assert node.inputs[0].shape == (sum(queries), heads, 16)


def _ancestors(nodes, op_id):
    seen = set()
    pending = list(nodes[op_id].predecessors)
    while pending:
        predecessor = pending.pop()
        if predecessor not in seen and predecessor in nodes:
            seen.add(predecessor)
            pending.extend(nodes[predecessor].predecessors)
    return seen


def _check_collectives(workload, group):
    annotations = workload.iteration.schedule.annotations
    nodes = {node.op_id: node for template in workload.step_templates.values() for node in template.nodes.values()}
    layer = [node for node in nodes.values() if node.annotations.get("module_path", "").startswith("layers.0.")]
    communication = [event for event in annotations["communication_events"] if event["comm_dim"] == "cp"]
    assert communication
    for event in communication:
        node = nodes[event["op_id"]]
        assert event["comm_ranks"] == [group]
        assert event["world_size"] == len(group)
        assert event["raw_group_name"]
        assert node.attrs["native_spmd_axis"] == "cp"
        assert node.attrs["collective_facts"]["ordered_group"] == group
        assert node.attrs["collective_facts"]["tensor_contract"]["uniform_across_ranks"]
        (input_shape,) = event["input_shapes"]
        (output_shape,) = event["output_shapes"]
        shard, full = (
            (input_shape, output_shape) if event["comm_primitive"] == "allgather" else (output_shape, input_shape)
        )
        assert full == (shard[0] * len(group), *shard[1:])
    gathered = {event["op_id"] for event in communication if event["comm_primitive"] == "allgather"}
    reduced = {event["op_id"] for event in communication if event["comm_primitive"] == "reduce_scatter"}
    sfa = next(node for node in layer if node.annotations["raw_op_type"] == _SFA)
    grad = {node.op_id for node in layer if node.annotations["raw_op_type"] in {_SFA_GRAD, _KL}}
    assert len(gathered & _ancestors(nodes, sfa.op_id)) == 3
    layer_reductions = [node for node in layer if node.op_id in reduced]
    assert len(layer_reductions) == 3
    for node in layer_reductions:
        assert grad & _ancestors(nodes, node.op_id)
        assert node.attrs["collective_facts"]["reduction"]["operation"] == "SUM"


@pytest.mark.parametrize(
    ("config", "cp", "rank"),
    [
        ("deepseek_v3_2_smoke", 2, 0),
        ("deepseek_v3_2_smoke", 2, 1),
        ("glm5_2_smoke", 2, 0),
        ("glm5_2_smoke", 2, 1),
        ("deepseek_v3_2_smoke", 4, 2),
        ("glm5_2_smoke", 8, 7),
    ],
)
def test_contiguous_cp_keeps_rank_local_query_and_end_aligned_ancestor_keys(config, cp, rank):
    workload = simulate(
        SimulationConfig(config=config, seq_len=64, world_size=cp, context_parallel_degree=cp, logical_rank=rank)
    )

    query = 64 // cp
    _check_documents(workload, [(query, query * (rank + 1))])
    _check_collectives(workload, list(range(cp)))
    annotations = workload.iteration.schedule.annotations
    assert annotations["capture_validation"]["graph_acyclic"]
    assert annotations["capture_validation"]["peak_storage_unique"]


def test_packed_cp_keeps_only_the_prefix_of_each_overlapping_document(monkeypatch):
    from torchtitan_npu.models.deepseek_v3_2.model import DeepSeekV32Model

    preprocess = DeepSeekV32Model.preprocess_inputs

    def packed_preprocess(model, input_dict, labels, **kwargs):
        # Rank 1 starts in the middle of row 0's second document, then reaches
        # a new document. The first document ends before rank 1's first query.
        positions = torch.tensor([list(range(5)) + list(range(22)) + list(range(5)), list(range(16)) * 2])
        return preprocess(model, {**input_dict, "positions": positions}, labels, **kwargs)

    monkeypatch.setattr(DeepSeekV32Model, "preprocess_inputs", packed_preprocess)
    workload = simulate(
        SimulationConfig(
            config="deepseek_v3_2_smoke",
            seq_len=32,
            local_batch_size=2,
            world_size=2,
            context_parallel_degree=2,
            logical_rank=1,
        )
    )

    _check_documents(workload, [(11, 22), (5, 5), (16, 16)])


@pytest.mark.parametrize("config", ["deepseek_v3_2_smoke", "glm5_2_smoke"])
def test_cp_tp_ep_with_full_ac_tracks_forward_recompute_and_backward(config):
    workload = simulate(
        SimulationConfig(
            config=config,
            seq_len=24,
            local_batch_size=2,
            world_size=8,
            logical_rank=7,
            context_parallel_degree=2,
            tensor_parallel_degree=2,
            expert_parallel_degree=2,
            activation_checkpoint_mode="full",
        )
    )

    _check_documents(workload, [(12, 24), (12, 24)], heads=2)
    _check_collectives(workload, [5, 7])
    annotations = workload.iteration.schedule.annotations
    assert any(
        "chunked loss uses 4 chunks instead of the preset default 8" in note
        for note in annotations["simulation_assumptions"]
    )
    communication = annotations["communication_events"]
    assert any(event["comm_primitive"] == "all_to_all" and event["comm_ranks"] == [[6, 7]] for event in communication)
    assert any(
        event["comm_dim"] == "cp" and event["comm_primitive"] == "allgather" and event["comp_type"] == "B"
        for event in communication
    )
    if config == "glm5_2_smoke":
        events = annotations["memory_plan"].raw_events
        producer = next(
            event
            for event in events
            if event.raw_op_type == _INDEXER
            and event.execution_kind == "original_forward"
            and event.module_path.startswith("layers.2.")
        )
        storage = producer.outputs[0].storage_key
        for layer in (3, 4, 5):
            consumers = [
                event
                for event in events
                if event.module_path.startswith(f"layers.{layer}.") and event.raw_op_type in {_SFA, _SFA_GRAD}
            ]
            assert {event.execution_kind for event in consumers} == {"original_forward", "recompute", "backward"}
            assert all(event.inputs[3].storage_key == storage for event in consumers)


@pytest.mark.parametrize("config", ["deepseek_v3_2_smoke", "glm5_2_smoke"])
def test_cp_rejects_uneven_sequence_before_capture(config):
    simulation = SimulationConfig(config=config, seq_len=15, world_size=2, context_parallel_degree=2)

    with pytest.raises(ValueError, match="divisible by the context parallel degree"):
        prepare_capture_config(simulation)


@pytest.mark.parametrize("family", ["deepseek_v3_2", "glm5_2"])
def test_cp_preserves_dotted_factory_loss_chunk_count(family):
    simulation = SimulationConfig(
        config=f"torchtitan_npu.models.{family}.config_registry.{family}_smoke",
        seq_len=24,
        world_size=2,
        context_parallel_degree=2,
    )

    with pytest.raises(ValueError, match="native loss chunk count"):
        prepare_capture_config(simulation)


@pytest.mark.parametrize("config", ["deepseek_v3_2_smoke", "glm5_2_smoke"])
@pytest.mark.parametrize("rank", [0, 1])
def test_cp_mtp_shifts_once_before_the_sequence_split(monkeypatch, config, rank):
    from torchtitan_npu.models.deepseek_v3_2 import model as owner

    prepare = owner.prepare_mtp_batch
    host_batches = []

    def observe_batch(tokens, labels, positions):
        batch = prepare(tokens, labels, positions)
        host_batches.append((batch.tokens.tolist(), batch.labels.tolist(), batch.valid.tolist()))
        return batch

    monkeypatch.setattr(owner, "prepare_mtp_batch", observe_batch)
    workload = simulate(
        SimulationConfig(
            config=config, seq_len=16, world_size=2, context_parallel_degree=2, logical_rank=rank, num_mtp_modules=1
        )
    )

    expected = ([[*range(1, 16), 0]], [[*range(2, 17), -100]], [[True] * 15 + [False]])
    assert host_batches == [expected]
    _check_documents(workload, [(8, 8 * (rank + 1))])
    annotations = workload.iteration.schedule.annotations
    events = annotations["memory_plan"].raw_events
    mtp = {
        event.raw_op_type: event
        for event in events
        if event.module_path.startswith("mtp_layers.0.") and event.raw_op_type in _TND_OPS
    }
    assert set(mtp) == _TND_OPS
    indices = mtp[_INDEXER].outputs[0].storage_key
    assert mtp[_SFA].inputs[3].storage_key == mtp[_SFA_GRAD].inputs[3].storage_key == indices
    assert mtp[_KL].inputs[5].storage_key == indices
    assert all(
        event.outputs[0].storage_key != indices
        for event in events
        if event.module_path.startswith("layers.") and event.raw_op_type == _INDEXER
    )
    targets = [event.inputs[1] for event in events if event.raw_op_type == "aten.nll_loss_forward.default"]
    assert len(targets) == 2 and all(target.shape == (8,) for target in targets)
