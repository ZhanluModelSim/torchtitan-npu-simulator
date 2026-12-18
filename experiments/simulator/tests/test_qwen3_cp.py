# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dense Qwen3 CP capture: global causal context and native head exchanges."""

from collections import Counter

import pytest
from torchtitan_simulator.config import SimulationConfig
from torchtitan_simulator.runner import simulate
from torchtitan_simulator.validation import validate_workload


def _ancestors(nodes_by_id, node):
    seen = set()
    pending = list(node.predecessors)
    while pending:
        op_id = pending.pop()
        if op_id not in seen:
            seen.add(op_id)
            pending.extend(nodes_by_id[op_id].predecessors)
    return seen


def _model_path(node):
    return node.annotations.get("module_path", "").replace("._checkpoint_wrapped_module", "")


def _assert_layer_contract(nodes, events_by_op):
    nodes_by_id = {node.op_id: node for node in nodes}
    for layer in range(4):
        path = f"layers.{layer}.attention.inner_attention"
        exchanges = [
            node
            for node in nodes
            if _model_path(node) == path
            and node.annotations["raw_op_type"]
            in {
                "_dtensor.shard_dim_alltoall.default",
                "c10d._allgather_base_.default",
                "c10d._reduce_scatter_base_.default",
            }
        ]
        assert Counter(
            (node.annotations["raw_op_type"], node.annotations["execution_kind"]) for node in exchanges
        ) == {
            ("_dtensor.shard_dim_alltoall.default", "original_forward"): 2,
            ("_dtensor.shard_dim_alltoall.default", "recompute"): 2,
            ("_dtensor.shard_dim_alltoall.default", "backward"): 2,
            ("c10d._allgather_base_.default", "original_forward"): 2,
            ("c10d._allgather_base_.default", "recompute"): 2,
            ("c10d._reduce_scatter_base_.default", "backward"): 2,
        }
        assert all(events_by_op[node.op_id]["comm_ranks"] == [[0, 1]] for node in exchanges)
        assert all(events_by_op[node.op_id]["world_size"] == 2 for node in exchanges)
        for execution in ("original_forward", "recompute"):
            kernel = next(
                node
                for node in nodes
                if _model_path(node) == path
                and node.annotations["raw_op_type"] == "npu.npu_fusion_attention_v3.default"
                and node.annotations["execution_kind"] == execution
            )
            before = [
                node
                for node in exchanges
                if node.annotations["execution_kind"] == execution and node.seq_idx < kernel.seq_idx
            ]
            after = [
                node
                for node in exchanges
                if node.annotations["execution_kind"] == execution and node.seq_idx > kernel.seq_idx
            ]
            assert len(before) == 3  # two K/V gathers and the Q head exchange
            assert len(after) == 1  # restore the output sequence shard
            assert all(node.op_id in _ancestors(nodes_by_id, kernel) for node in before)
            assert kernel.op_id in _ancestors(nodes_by_id, after[0])
        backward = next(
            node
            for node in nodes
            if _model_path(node) == path
            and node.annotations["raw_op_type"] == "npu.npu_fusion_attention_grad_v3.default"
        )
        backward_exchanges = sorted(
            (node for node in exchanges if node.annotations["execution_kind"] == "backward"),
            key=lambda node: node.seq_idx,
        )
        assert backward_exchanges[0].op_id in _ancestors(nodes_by_id, backward)
        assert all(
            backward.op_id in _ancestors(nodes_by_id, node) for node in backward_exchanges[1:]
        )


@pytest.mark.parametrize("rank", [0, 1], ids=["cp-first", "cp-last"])
def test_qwen3_cp_capture_preserves_global_causality_and_native_exchange_dependencies(rank):
    workload = simulate(
        SimulationConfig(
            config="qwen3_32b_smoketest",
            seq_len=16,
            world_size=2,
            logical_rank=rank,
            context_parallel_degree=2,
            local_batch_size=1,
            global_batch_size=1,
            activation_checkpoint_mode="full",
        )
    )
    validation = validate_workload(workload)
    assert validation["graph_acyclic"] and validation["peak_storage_unique"]
    annotations = workload.iteration.schedule.annotations
    assert len(annotations["gradient_validation"]) == 39
    assert all(entry["dtype"] == "torch.float32" for entry in annotations["gradient_validation"].values())
    nodes = [node for template in workload.step_templates.values() for node in template.nodes.values()]
    counts = Counter(node.annotations["raw_op_type"] for node in nodes)
    assert counts["npu.npu_fusion_attention_v3.default"] == 8  # four original + four recompute
    assert counts["npu.npu_fusion_attention_grad_v3.default"] == 4
    assert not any("flash_attention_forward" in name for name in counts)
    events_by_op = {event["op_id"]: event for event in annotations["communication_events"]}
    _assert_layer_contract(nodes, events_by_op)

    attention = [node for node in nodes if node.annotations["raw_op_type"] == "npu.npu_fusion_attention_v3.default"]
    gradients = [
        node for node in nodes if node.annotations["raw_op_type"] == "npu.npu_fusion_attention_grad_v3.default"
    ]
    for node in attention:
        assert [tuple(value.shape) for value in node.inputs] == [
            (16, 32, 128),
            (16, 4, 128),
            (16, 4, 128),
            (2048, 2048),
            (1,),
            (1,),
        ]
        assert [tuple(value.shape) for value in node.outputs[:4]] == [
            (16, 32, 128),
            (16, 32, 8),
            (16, 32, 8),
            (0,),
        ]
        assert node.attrs["input_layout"] == "TND"
        assert node.attrs["sparse_mode"] == 7
        assert node.attrs["pre_tockens"] == 16
        assert node.attrs["next_tockens"] == 0
        assert dict(node.attrs["attention_geometry"]) == {
            "query_lens": (16,),
            "kv_lens": (16,),
        }
    raw_events = {event.op_id: event for event in annotations["memory_plan"].raw_events}
    for grad in gradients:
        candidates = [node for node in attention if node.annotations["module_path"] == grad.annotations["module_path"]]
        bindings = dict(grad.attrs["input_tensor_bindings"])
        grad_event = raw_events[grad.op_id]
        for name, output_index in (("attention_in", 0), ("softmax_max", 1), ("softmax_sum", 2)):
            expected = {raw_events[node.op_id].outputs[output_index].storage_key for node in candidates}
            assert grad_event.inputs[bindings[name]].storage_key in expected
        assert [tuple(value.shape) for value in grad.outputs[:3]] == [
            (16, 32, 128),
            (16, 4, 128),
            (16, 4, 128),
        ]
