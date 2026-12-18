# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.5 text-capture contracts: virtual GDN/flex fusions and memory plans."""

from collections import Counter

import pytest
import torch
from torchtitan_simulator.capture.dispatch_capture import OpDispatchCapture
from torchtitan_simulator.capture.saved_tensors import AutogradSavedTensorCapture
from torchtitan_simulator.compat.qwen3_5 import flex_attention, gated_delta_rule
from torchtitan_simulator.config import SimulationConfig
from torchtitan_simulator.runner import simulate
from torchtitan_simulator.validation import validate_workload

# Native qwen35_debugmodel geometry, text-only (vision encoder detached):
# dim=256, vocab=248320, 8 layers (6 GDN + 2 full attention at ids 3/7),
# n_heads=4, n_kv_heads=2, head_dim=64, hidden=512 (gated w1/w2/w3),
# GDN key_dim=128, value_dim=256, conv kernel=4, FP32 parameters.
_D, _V, _HID = 256, 248320, 512
_KD, _VD, _KVH = 128, 256, 4
_GDN_LAYER = (
    2 * (_KD * _D)  # in_proj_q/k
    + 3 * (_VD * _D)  # in_proj_v/z + out_proj
    + 2 * (_KVH * _D)  # in_proj_a/b
    + 2 * _KD * 4  # conv_q/k depthwise
    + _VD * 4  # conv_v
    + 2 * _KVH  # A_log + dt_bias
    + 64  # RMSNormGated
    + 2 * _D  # attention_norm + ffn_norm
    + 3 * _HID * _D  # w1/w2/w3
)
_FULL_LAYER = (
    _HID * _D  # wq: out = 2 * n_heads * head_dim = 512
    + 2 * (2 * 64 * _D)  # wk + wv: n_kv_heads * head_dim = 128
    + _D * _D  # wo
    + 2 * 64  # q_norm + k_norm
    + 2 * _D  # attention_norm + ffn_norm
    + 3 * _HID * _D  # w1/w2/w3
)
_TOTAL_PARAMS = 2 * _V * _D + _D + 6 * _GDN_LAYER + 2 * _FULL_LAYER
# GDN layer: q/k/v/z/a/b proj + out_proj + 3 convs + A_log + dt_bias + gated
# norm + 2 block norms + w1/w2/w3 = 18; full layer: qkv/wo + 2 head norms +
# 2 block norms + w1/w2/w3 = 11; plus embeddings, head and final norm.
_TOTAL_PARAM_TENSORS = 6 * 18 + 2 * 11 + 3


def test_qwen3_5_param_formula_matches_native_geometry():
    assert _TOTAL_PARAMS == 132_412_336
    assert _TOTAL_PARAM_TENSORS == 133


@pytest.mark.parametrize("rank", [0, 1], ids=["host-first", "host-last"])
def test_qwen3_5_cp_host_input_preserves_packed_document_offsets(rank, tmp_path):
    from types import MethodType, SimpleNamespace

    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from torchtitan.models.common.attention import VarlenMetadata
    from torchtitan.models.common.decoder import Decoder
    from torchtitan_npu.patches.torchtitan.distributed.varlen_cp import CPVarlenMetadata

    from torchtitan_npu.override.qwen3_5.parallelize import (
        _install_qwen_cp_shard,
        build_sequence_metadata,
    )
    from torchtitan_simulator.compat.qwen3_5 import (
        _build_attention_masks,
        _build_sequence_metadata_meta,
    )
    from torchtitan_simulator.metadata import to_meta_metadata

    class HostModel:
        config = SimpleNamespace(first_attention=None)

        def get_attention_masks(self, positions):
            assert positions.tolist() == [[0, 1, 2, 0, 1, 2, 3, 4]]
            offsets = torch.tensor([0, 3, 8], dtype=torch.int32)
            masks = VarlenMetadata(offsets, offsets, 3, 5, (0, 3, 8))
            return {"quadratic_attention": masks, "deltanet": masks}

    dist.init_process_group(
        "fake", init_method=f"file://{tmp_path / 'group'}", rank=rank, world_size=2
    )
    try:
        mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu")
        model = HostModel()
        model._cp_shard = MethodType(Decoder._cp_shard, model)
        _install_qwen_cp_shard(model)
        tokens = torch.arange(8).unsqueeze(0)
        labels = tokens + 20
        positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4]])
        original = (tokens.clone(), labels.clone(), positions.clone())

        local_tokens, local_labels, extra = _build_attention_masks(
            model,
            tokens,
            labels,
            {"positions": positions},
            cp_mesh=mesh,
            load_balancer_type=None,
        )

        shard = slice(rank * 4, (rank + 1) * 4)
        torch.testing.assert_close(local_tokens, original[0][:, shard])
        torch.testing.assert_close(local_labels, original[1][:, shard])
        torch.testing.assert_close(extra["positions"], original[2][:, shard])
        assert tokens.equal(original[0]) and labels.equal(original[1]) and positions.equal(original[2])
        assert set(extra["attention_masks"]) == {"quadratic_attention", "deltanet"}
        for metadata in extra["attention_masks"].values():
            assert isinstance(metadata, CPVarlenMetadata)
            assert metadata._sim_qwen_cp_offsets == (0, 3, 8)
            assert metadata.cu_seq_q.tolist() == ([0, 3, 4] if rank == 0 else [0, 4])
            assert metadata.cu_seq_k.tolist() == ([0, 3, 4] if rank == 0 else [0, 5])
            lifted = to_meta_metadata(metadata)
            assert lifted._sim_qwen_cp_offsets == (0, 3, 8)
            assert lifted.cu_seq_q.device.type == "meta"
            assert lifted.cu_seq_q._sim_host_attention_values == tuple(metadata.cu_seq_q.tolist())
            assert lifted.cu_seq_k._sim_host_attention_values == tuple(metadata.cu_seq_k.tolist())

            meta_mesh = DeviceMesh.from_group(dist.group.WORLD, "meta")
            capture = OpDispatchCapture(record_memory=False)
            with capture:
                result = _build_sequence_metadata_meta(
                    lifted, meta_mesh, 1, 4, original=build_sequence_metadata
                )
            assert result.cu_seqlens.device.type == "meta"
            assert result.cu_seqlens.shape == (3,)
            assert result.cu_seqlens_cpu.tolist() == [0, 3, 8]
            assert result.actual_seq_qlen.tolist() == [3, 8]
            assert result.actual_seq_qlen_host == [3, 8]
            nodes = capture.build_nodes().values()
            # Host offsets are returned to consumers without adding CPU work to the device graph.
            assert all(output.device != "cpu" for node in nodes for output in node.outputs)
            ag = next(
                node
                for node in nodes
                if node.annotations["raw_op_type"]
                == "_c10d_functional.all_gather_into_tensor.default"
            )
            assert [tuple(value.shape) for value in ag.inputs] == [(1, 4)]
            assert [tuple(value.shape) for value in ag.outputs] == [(2, 4)]
            assert ag.attrs["collective_facts"]["ordered_group"] == [0, 1]
    finally:
        dist.destroy_process_group()


def test_qwen3_5_meta_builder_delegates_non_meta_to_explicit_original():
    from types import SimpleNamespace

    from torchtitan_simulator.compat.qwen3_5 import _build_sequence_metadata_meta

    expected = object()

    def original(*args):
        return expected

    varlen = SimpleNamespace(cu_seq_q=torch.tensor([0, 1]))
    assert _build_sequence_metadata_meta(varlen, None, 1, 1, original=original) is expected


@pytest.mark.parametrize(
    "world,replicate,rank,ac",
    [
        (1, 1, 0, "none"),
        (2, 1, 0, "none"),
        (2, 1, 1, "none"),
        (4, 2, 0, "none"),
        (1, 1, 0, "full"),
        (1, 1, 0, "selective"),
    ],
    ids=["single", "fsdp-first", "fsdp-last", "hsdp", "full-ac", "selective-ac"],
)
def test_qwen3_5_capture_reaches_iteration_with_gdn_and_native_causal_attention(world, replicate, rank, ac):
    workload = simulate(
        SimulationConfig(
            config="qwen3_5_debugmodel",
            seq_len=16,
            world_size=world,
            logical_rank=rank,
            data_parallel_replicate_degree=replicate,
            activation_checkpoint_mode=ac,
        )
    )
    result = validate_workload(workload)
    assert result["graph_acyclic"] and result["peak_storage_unique"]
    nodes = [n for template in workload.step_templates.values() for n in template.nodes.values()]
    counts = Counter(n.annotations["raw_op_type"] for n in nodes)
    for op in (
        "virt.gated_delta_rule.default",
        "virt.gated_delta_rule_grad.default",
        "npu.npu_fusion_attention_v3.default",
        "npu.npu_fusion_attention_grad_v3.default",
    ):
        assert counts[op] > 0, op
    gradients = workload.iteration.schedule.annotations["gradient_validation"]
    assert len(gradients) == _TOTAL_PARAM_TENSORS
    degree = world // replicate
    memory = workload.iteration.schedule.annotations["memory_plan"]
    local_params = _TOTAL_PARAMS if degree == 1 else _TOTAL_PARAMS // degree
    assert memory.persistent_param_bytes == local_params * 4
    # Native fused AdamW keeps two FP32 moments and one device FP32 step
    # scalar per participating parameter.
    assert memory.optimizer_state_bytes == local_params * 8 + _TOTAL_PARAM_TENSORS * 4
    custom = [n for n in nodes if "tensor_semantics" in n.attrs]
    assert {n.annotations["raw_op_type"] for n in custom} == {
        "virt.gated_delta_rule.default",
        "virt.gated_delta_rule_grad.default",
    }
    assert all(
        "tensor_semantics" not in n.attrs
        for n in nodes
        if n.annotations["raw_op_type"].startswith(("aten.", "npu.", "cann_ops_transformer."))
    )
    source_nodes = {
        node.op_id: node
        for graph in workload.captured_workload.step_templates.values()
        for node in graph.nodes.values()
    }
    for node in custom:
        assert node.attrs["tensor_semantics"] == source_nodes[node.op_id].attrs["tensor_semantics"]
        for key, tensors in (("inputs", node.inputs), ("outputs", node.outputs)):
            assert [item["index"] for item in node.attrs["tensor_semantics"][key]] == list(range(len(tensors)))
            for item in node.attrs["tensor_semantics"][key]:
                assert len(item["axes"]) == len(tensors[item["index"]].shape)
    gdn_forward = next(n for n in custom if n.annotations["raw_op_type"] == "virt.gated_delta_rule.default")
    roles = [item["role"] for item in gdn_forward.attrs["tensor_semantics"]["inputs"]]
    # The fixed-length path still materializes a per-document reset mask from
    # cu_seqlens; the direct-dispatch test covers the absent-reset branch.
    assert roles == ["query", "key", "value", "decay_gate", "update_gate", "state_reset_mask"]
    assert tuple(gdn_forward.inputs[5].shape) == (1, 16)
    native = [n for n in nodes if n.annotations["raw_op_type"] == "npu.npu_fusion_attention_v3.default"]
    assert native
    for node in native:
        bindings = dict(node.attrs["input_tensor_bindings"])
        assert bindings["atten_mask"] is not None
        assert node.attrs["sparse_mode"] == 3
        assert node.inputs[bindings["atten_mask"]].dtype == "bool"
        assert dict(node.attrs["attention_geometry"])["query_lens"] == (16,)


def _ancestors(nodes_by_id, node):
    seen = set()
    pending = list(node.predecessors)
    while pending:
        op_id = pending.pop()
        if op_id not in seen:
            seen.add(op_id)
            pending.extend(nodes_by_id[op_id].predecessors)
    return seen


def _assert_qwen35_cp_layer_dependencies(nodes, events_by_op):
    nodes_by_id = {node.op_id: node for node in nodes}

    def model_path(node):
        return node.annotations.get("module_path", "").replace("._checkpoint_wrapped_module", "")

    for layer in range(8):
        full = layer in (3, 7)
        kernel_path = f"layers.{layer}.attn.inner_attention" if full else f"layers.{layer}.attn.kernel"
        kernel_name = (
            "npu.npu_fusion_attention.default" if full else "virt.gated_delta_rule.default"
        )
        grad_name = (
            "npu.npu_fusion_attention_grad.default" if full else "virt.gated_delta_rule_grad.default"
        )
        kernels = [
            node
            for node in nodes
            if model_path(node) == kernel_path
            and node.annotations["raw_op_type"] in {kernel_name, grad_name}
        ]
        exchanges = [
            node
            for node in nodes
            if node.annotations["raw_op_type"] == "_dtensor.shard_dim_alltoall.default"
            and model_path(node).startswith(f"layers.{layer}.attn")
        ]
        assert Counter(node.annotations["execution_kind"] for node in exchanges) == {
            "original_forward": 2,
            "recompute": 2,
            "backward": 2,
        }
        for exchange in exchanges:
            event = events_by_op[exchange.op_id]
            assert event["comm_ranks"] == [[0, 1]]
            assert event["world_size"] == 2
            assert event["raw_group_name"]
        for execution in ("original_forward", "recompute"):
            kernel = next(
                node
                for node in kernels
                if node.annotations["raw_op_type"] == kernel_name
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
            assert len(before) == len(after) == 1
            assert before[0].op_id in _ancestors(nodes_by_id, kernel)
            assert kernel.op_id in _ancestors(nodes_by_id, after[0])
        backward = next(
            node
            for node in kernels
            if node.annotations["raw_op_type"] == grad_name
            and node.annotations["execution_kind"] == "backward"
        )
        backward_exchanges = sorted(
            (node for node in exchanges if node.annotations["execution_kind"] == "backward"),
            key=lambda node: node.seq_idx,
        )
        assert backward_exchanges[0].op_id in _ancestors(nodes_by_id, backward)
        assert backward.op_id in _ancestors(nodes_by_id, backward_exchanges[1])


@pytest.mark.parametrize("rank", [0, 1], ids=["cp-first", "cp-last"])
def test_qwen3_5_cp_capture_preserves_full_sequence_heads_and_backward_dependencies(rank):
    workload = simulate(
        SimulationConfig(
            config="qwen3_5_debugmodel",
            seq_len=16,
            world_size=2,
            logical_rank=rank,
            context_parallel_degree=2,
            activation_checkpoint_mode="full",
        )
    )
    validation = validate_workload(workload)
    assert validation["graph_acyclic"] and validation["peak_storage_unique"]
    annotations = workload.iteration.schedule.annotations
    assert len(annotations["gradient_validation"]) == _TOTAL_PARAM_TENSORS
    memory = annotations["memory_plan"]
    assert memory.persistent_param_bytes == (_TOTAL_PARAMS // 2) * 4
    assert memory.optimizer_state_bytes == (_TOTAL_PARAMS // 2) * 8 + _TOTAL_PARAM_TENSORS * 4
    nodes = [node for template in workload.step_templates.values() for node in template.nodes.values()]
    counts = Counter(node.annotations["raw_op_type"] for node in nodes)
    assert counts["npu.npu_fusion_attention.default"] == 4  # two original + two recompute
    assert counts["npu.npu_fusion_attention_grad.default"] == 2
    assert counts["virt.gated_delta_rule.default"] == 12  # six original + six recompute
    assert counts["virt.gated_delta_rule_grad.default"] == 6
    assert counts["virt.flex_attention.default"] == 0
    events_by_op = {
        event["op_id"]: event for event in annotations["communication_events"]
    }
    _assert_qwen35_cp_layer_dependencies(nodes, events_by_op)
    nodes_by_id = {node.op_id: node for node in nodes}
    reset_ag = [
        node
        for node in nodes
        if node.annotations["raw_op_type"] == "_c10d_functional.all_gather_into_tensor.default"
        and node.inputs[0].dtype == "bool"
    ]
    assert Counter(node.annotations["execution_kind"] for node in reset_ag) == {
        "original_forward": 2
    }
    for node in reset_ag:
        assert [tuple(value.shape) for value in node.inputs] == [(1, 8)]
        assert [tuple(value.shape) for value in node.outputs] == [(2, 8)]
        event = events_by_op[node.op_id]
        assert event["comm_ranks"] == [[0, 1]]
        assert event["world_size"] == 2
        assert event["raw_group_name"]
        facts = node.attrs["collective_facts"]
        assert facts["ordered_group"] == [0, 1]
        assert facts["tensor_contract"] == {
            "dense": True,
            "uniform_across_ranks": True,
            "source": "native_collective_contract_v1",
        }
        assert facts["buffer_relation"] == "distinct"
        assert "unresolved_fields" not in facts
        # Native DTensor completion is the wrap/consumer chain, not a synthetic
        # stream_wait or an orphan host-only metadata value.
        wraps = [
            candidate
            for candidate in nodes
            if candidate.annotations["raw_op_type"]
            == "_c10d_functional._wrap_tensor_autograd.default"
            and node.op_id in candidate.predecessors
        ]
        assert len(wraps) == 1
        assert any(
            candidate.annotations["raw_op_type"] == "aten.cat.default"
            and tuple(candidate.outputs[0].shape) == (2,)
            and wraps[0].op_id in _ancestors(nodes_by_id, candidate)
            for candidate in nodes
        )

    attention = [
        node
        for node in nodes
        if node.annotations["raw_op_type"] == "npu.npu_fusion_attention.default"
    ]
    attention_grad = [
        node
        for node in nodes
        if node.annotations["raw_op_type"] == "npu.npu_fusion_attention_grad.default"
    ]
    for node in attention:
        assert [tuple(value.shape) for value in node.inputs] == [
            (16, 2, 64),
            (16, 1, 64),
            (16, 1, 64),
            (2048, 2048),
        ]
        assert [tuple(value.shape) for value in node.outputs] == [
            (16, 2, 64),
            (16, 2, 8),
            (16, 2, 8),
            (0,),
        ]
        assert node.attrs["input_layout"] == "TND"
        assert node.attrs["actual_seq_qlen"] == [16]
        assert node.attrs["actual_seq_kvlen"] == [16]
        assert node.attrs["sparse_mode"] == 7
        assert node.attrs["pre_tockens"] == 16
        assert node.attrs["next_tockens"] == 0
    raw_events = {event.op_id: event for event in memory.raw_events}
    for grad in attention_grad:
        bindings = dict(grad.attrs["input_tensor_bindings"])
        path = grad.annotations["module_path"]
        candidates = [node for node in attention if node.annotations["module_path"] == path]
        grad_event = raw_events[grad.op_id]
        candidate_storage = [
            {raw_events[node.op_id].outputs[index].storage_key for node in candidates}
            for index in range(3)
        ]
        assert grad_event.inputs[bindings["attention_in"]].storage_key in candidate_storage[0]
        assert grad_event.inputs[bindings["softmax_max"]].storage_key in candidate_storage[1]
        assert grad_event.inputs[bindings["softmax_sum"]].storage_key in candidate_storage[2]
        assert [tuple(value.shape) for value in grad.outputs[:3]] == [
            (16, 2, 64),
            (16, 1, 64),
            (16, 1, 64),
        ]

    gdn = [
        node
        for node in nodes
        if node.annotations["raw_op_type"] == "virt.gated_delta_rule.default"
    ]
    for node in gdn:
        assert [tuple(value.shape) for value in node.inputs] == [
            (1, 16, 1, 64),
            (1, 16, 1, 64),
            (1, 16, 2, 64),
            (1, 16, 2),
            (1, 16, 2),
            (1, 16),
        ]
        assert tuple(node.outputs[0].shape) == (1, 16, 2, 64)


@pytest.mark.parametrize(
    "op,backward_name,shapes,attrs",
    [
        (
            gated_delta_rule,
            "gated_delta_rule_grad",
            [(1, 8, 2, 64), (1, 8, 2, 64), (1, 8, 2, 64), (1, 8, 2), (1, 8, 2)],
            (None,),
        ),
        (
            flex_attention,
            "flex_attention_grad",
            [(1, 4, 8, 64), (1, 2, 8, 64), (1, 2, 8, 64)],
            (0.125, True, None, None, None, None, None, None, None, None),
        ),
    ],
    ids=["gdn", "flex"],
)
def test_qwen3_5_virtual_fusion_saves_actual_inputs_and_preserves_backward_identity(op, backward_name, shapes, attrs):
    leaves = [torch.empty(shape, device="meta", requires_grad=True) for shape in shapes]
    capture = OpDispatchCapture()
    with capture, AutogradSavedTensorCapture():
        inputs = [leaf.sin() for leaf in leaves]
        output = op(*inputs, *attrs)
        dy = torch.empty_like(output).sin()
        output.backward(dy)
    saved = [value for value in inputs if isinstance(value, torch.Tensor)]
    for leaf, value in zip(leaves, inputs, strict=True):
        assert leaf.grad is not None and leaf.grad.shape == value.shape
        assert leaf.grad.dtype == value.dtype
    forward_name = str(op._opoverload)
    backward_raw = f"virt.{backward_name}.default"
    memory = capture.memory_events()
    forward = next(event for event in memory if event.raw_op_type == forward_name)
    backward = next(event for event in memory if event.raw_op_type == backward_raw)
    expected_ids = [capture.tensor_id(value) for value in saved]
    assert [t.tensor_id for t in forward.inputs if t.tensor_id in expected_ids] == expected_ids
    backward_inputs = [t.alias_of if t.alias_of is not None else t.tensor_id for t in backward.inputs]
    for value_id in expected_ids:
        assert value_id in backward_inputs
    assert backward.inputs[-1].tensor_id == capture.tensor_id(dy)
    assert [tuple(t.shape) for t in backward.outputs[: len(saved)]] == [tuple(t.shape) for t in saved]
    assert [t.dtype for t in backward.outputs[: len(saved)]] == [str(t.dtype).removeprefix("torch.") for t in saved]


def test_qwen3_5_fusion_semantics_declare_roles_and_skip_absent_reset():
    import json

    query = torch.empty(1, 8, 2, 64, device="meta", requires_grad=True)
    key = torch.empty(1, 8, 2, 64, device="meta", requires_grad=True)
    value = torch.empty(1, 8, 2, 64, device="meta", requires_grad=True)
    gate = torch.empty(1, 8, 2, device="meta", requires_grad=True)
    beta = torch.empty(1, 8, 2, device="meta", requires_grad=True)
    capture = OpDispatchCapture()
    with capture:
        output = gated_delta_rule(query.sin(), key.sin(), value.sin(), gate.sin(), beta.sin(), None)
        output.backward(torch.empty_like(output))
        q = torch.empty(1, 4, 8, 64, device="meta", requires_grad=True)
        k = torch.empty(1, 2, 8, 64, device="meta", requires_grad=True)
        v = torch.empty(1, 2, 8, 64, device="meta", requires_grad=True)
        flex_out = flex_attention(
            q.sin(), k.sin(), v.sin(), 0.125, True, None, None, None, None, None, None, None, None
        )
        flex_out.backward(torch.empty_like(flex_out))

    nodes = {node.annotations["raw_op_type"]: node for node in capture.build_nodes().values()}
    gdn = nodes["virt.gated_delta_rule.default"]
    gdn_backward = nodes["virt.gated_delta_rule_grad.default"]
    expected_gdn_inputs = (
        {"index": 0, "role": "query", "axes": ("batch", "sequence", "head", "key_head_dim")},
        {"index": 1, "role": "key", "axes": ("batch", "sequence", "head", "key_head_dim")},
        {"index": 2, "role": "value", "axes": ("batch", "sequence", "head", "value_head_dim")},
        {"index": 3, "role": "decay_gate", "axes": ("batch", "sequence", "head")},
        {"index": 4, "role": "update_gate", "axes": ("batch", "sequence", "head")},
    )
    assert gdn.attrs["tensor_semantics"] == {
        "version": 1,
        "inputs": expected_gdn_inputs,
        "outputs": ({"index": 0, "role": "attention_output", "axes": ("batch", "sequence", "head", "value_head_dim")},),
    }
    assert gdn_backward.attrs["tensor_semantics"]["inputs"] == (
        *expected_gdn_inputs,
        {"index": 5, "role": "output_gradient", "axes": ("batch", "sequence", "head", "value_head_dim")},
    )
    assert [item["role"] for item in gdn_backward.attrs["tensor_semantics"]["outputs"]] == [
        "query_gradient",
        "key_gradient",
        "value_gradient",
        "decay_gate_gradient",
        "update_gate_gradient",
    ]
    flex = nodes["virt.flex_attention.default"]
    flex_backward = nodes["virt.flex_attention_grad.default"]
    expected_flex_inputs = (
        {"index": 0, "role": "query", "axes": ("batch", "head", "q_len", "head_dim")},
        {"index": 1, "role": "key", "axes": ("batch", "head", "kv_len", "head_dim")},
        {"index": 2, "role": "value", "axes": ("batch", "head", "kv_len", "head_dim")},
    )
    assert flex.attrs["tensor_semantics"]["inputs"] == expected_flex_inputs
    assert flex.attrs["tensor_semantics"]["outputs"] == (
        {"index": 0, "role": "attention_output", "axes": ("batch", "head", "q_len", "head_dim")},
    )
    assert [item["role"] for item in flex_backward.attrs["tensor_semantics"]["outputs"]] == [
        "query_gradient",
        "key_gradient",
        "value_gradient",
    ]
    assert all("tensor_semantics" not in node.attrs for raw, node in nodes.items() if raw.startswith("aten."))
    json.dumps(gdn.attrs["tensor_semantics"], allow_nan=False)
    json.dumps(flex.attrs["tensor_semantics"], allow_nan=False)


def test_qwen3_5_flex_fusion_keeps_blockmask_payload_connected():
    q = torch.empty(1, 4, 8, 64, device="meta", requires_grad=True)
    k = torch.empty(1, 2, 8, 64, device="meta", requires_grad=True)
    v = torch.empty(1, 2, 8, 64, device="meta", requires_grad=True)
    kv_num_blocks = torch.empty(1, 1, 1, device="meta", dtype=torch.int32)
    kv_indices = torch.empty(1, 1, 1, 4, device="meta", dtype=torch.int32)
    q_num_blocks = torch.empty(1, 1, 1, device="meta", dtype=torch.int32)
    q_indices = torch.empty(1, 1, 1, 4, device="meta", dtype=torch.int32)
    full_kv_num_blocks = torch.empty(1, 1, 1, device="meta", dtype=torch.int32)
    full_kv_indices = torch.empty(1, 1, 1, 4, device="meta", dtype=torch.int32)
    capture = OpDispatchCapture()
    with capture:
        out = flex_attention(
            q.sin(),
            k.sin(),
            v.sin(),
            0.125,
            True,
            kv_num_blocks,
            kv_indices,
            q_num_blocks,
            q_indices,
            full_kv_num_blocks,
            full_kv_indices,
            None,
            None,
        )
        out.backward(torch.empty_like(out))
    nodes = {node.annotations["raw_op_type"]: node for node in capture.build_nodes().values()}
    forward = nodes["virt.flex_attention.default"]
    roles = {item["role"]: item["index"] for item in forward.attrs["tensor_semantics"]["inputs"]}
    # The block-structure tensors are real dependency inputs of the captured
    # forward and backward nodes, with declared mask semantics (PR #19
    # review); the absent full_q_* slots are skipped from the declared roles.
    expected_roles = {
        "key_block_count_mask",
        "key_block_index_mask",
        "query_block_count_mask",
        "query_block_index_mask",
        "full_key_block_count_mask",
        "full_key_block_index_mask",
    }
    assert expected_roles <= set(roles)
    assert not {"full_query_block_count_mask", "full_query_block_index_mask"} & set(roles)
    assert tuple(forward.inputs[roles["key_block_count_mask"]].shape) == (1, 1, 1)
    assert tuple(forward.inputs[roles["key_block_index_mask"]].shape) == (1, 1, 1, 4)
    memory = capture.memory_events()
    forward_event = next(e for e in memory if e.raw_op_type == "virt.flex_attention.default")
    backward_event = next(e for e in memory if e.raw_op_type == "virt.flex_attention_grad.default")
    mask_ids = {
        capture.tensor_id(tensor)
        for tensor in (kv_num_blocks, kv_indices, q_num_blocks, q_indices, full_kv_num_blocks, full_kv_indices)
    }
    assert mask_ids <= {t.tensor_id for t in forward_event.inputs}
    assert mask_ids <= {t.alias_of or t.tensor_id for t in backward_event.inputs}


def test_qwen3_5_flex_bridge_rejects_unsupported_requests_and_mask_fields():
    from types import SimpleNamespace

    from torchtitan_simulator.compat.qwen3_5 import _flex_bridge

    q = torch.empty(1, 4, 8, 64, device="meta")
    k = torch.empty(1, 2, 8, 64, device="meta")
    v = torch.empty(1, 2, 8, 64, device="meta")
    kv_num_blocks = torch.empty(1, 1, 1, device="meta", dtype=torch.int32)
    kv_indices = torch.empty(1, 1, 1, 4, device="meta", dtype=torch.int32)
    causal_mask = SimpleNamespace(
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        q_num_blocks=None,
        q_indices=None,
        full_kv_num_blocks=None,
        full_kv_indices=None,
        full_q_num_blocks=None,
        full_q_indices=None,
    )
    # score_mod programs and auxiliary-output requests are rejected explicitly
    # instead of being silently ignored (PR #19 review).
    with pytest.raises(NotImplementedError, match="score_mod"):
        _flex_bridge(
            q,
            k,
            v,
            score_mod=object(),
            block_mask=None,
            scale=0.125,
            enable_gqa=True,
            return_aux=None,
            kernel_options={},
        )
    with pytest.raises(NotImplementedError, match="auxiliary outputs"):
        _flex_bridge(
            q, k, v, score_mod=None, block_mask=None, scale=0.125, enable_gqa=True, return_aux=True, kernel_options={}
        )
    # BlockMask tensor fields outside the declared boundary are rejected.
    from torchtitan_simulator.compat.qwen3_5 import _blockmask_payload

    varlen_mask = SimpleNamespace(seq_lengths=torch.empty(1, device="meta"))
    with pytest.raises(NotImplementedError, match="seq_lengths"):
        _blockmask_payload(varlen_mask)
    # The supported causal payload passes through and reaches the fusion op.
    out, aux = _flex_bridge(
        q,
        k,
        v,
        score_mod=None,
        block_mask=causal_mask,
        scale=0.125,
        enable_gqa=True,
        return_aux=None,
        kernel_options={},
    )
    assert out.shape == q.shape
    assert not aux.lse


def test_qwen3_5_default_overrides_reach_gdn_kernel_and_moe_dispatcher():
    from torchtitan.models.common.linear import Linear
    from torchtitan_simulator.config import build_meta_model, prepare_config
    from torchtitan_simulator.runtime import meta_runtime

    from torchtitan_npu.models.qwen3_5._fla_compat import ensure_qwen3_5_importable

    ensure_qwen3_5_importable()
    from torchtitan.models.qwen3_5.model import GatedDeltaKernel

    from torchtitan_npu.override.common.token_dispatcher import AscAllToAllTokenDispatcher
    from torchtitan_npu.override.qwen3_5.gated_delta import TritonGatedDeltaKernel

    prepared = prepare_config(
        SimulationConfig(
            config="qwen3_5_debugmodel_moe",
            world_size=2,
            data_parallel_shard_degree=2,
            expert_parallel_degree=2,
        )
    )
    with meta_runtime() as runtime:
        runtime.configure_model(prepared)
        model = build_meta_model(prepared)
    configured = {fqn for fqn, _, _, _ in prepared.trainer.model_spec.model.traverse(Linear.Config)}
    # Structural config→module renames in Qwen35TransformerBlock/VisionEncoder
    # (config fields `attention`/`delta_net` both build as module `attn`), and
    # the vision tower is detached by the text-capture parallelizer.
    configured = {
        fqn.replace(".delta_net.", ".attn.").replace(".attention.", ".attn.")
        for fqn in configured
        if not fqn.startswith("vision_encoder")
    }
    actual = {
        fqn
        for fqn, module in model.named_modules()
        if isinstance(module, Linear) and not fqn.startswith("vision_encoder")
    }
    assert configured == actual
    kernels = [m for m in model.modules() if isinstance(m, GatedDeltaKernel)]
    assert kernels and all(isinstance(m, TritonGatedDeltaKernel) for m in kernels)
    # The qwen3.5 MoE block constructs its dispatcher inside the routed
    # experts module, so the override contract is asserted on the derived
    # config tree rather than on built submodule types.
    model_config = prepared.trainer.model_spec.model
    dispatcher_cfgs = [layer.moe.routed_experts.token_dispatcher for layer in model_config.layers]
    assert dispatcher_cfgs and all(isinstance(cfg, AscAllToAllTokenDispatcher.Config) for cfg in dispatcher_cfgs)


def test_qwen3_5_rejects_mtp_modules():
    with pytest.raises(ValueError, match="no MTP"):
        simulate(SimulationConfig(config="qwen3_5_debugmodel", num_mtp_modules=1))


def test_qwen3_5_capture_rejects_bfloat16_original_parameters():
    # The capability matrix promises full Qwen3.5 capture only with FP32
    # original parameters; the runner fail-fasts before any capture work
    # (PR #19 review). mixed_precision_param=bfloat16 stays the BF16
    # compute path and is exercised by the capture tests above.
    with pytest.raises(ValueError, match=r"training\.dtype=float32"):
        simulate(
            SimulationConfig(
                config="qwen3_5_debugmodel",
                seq_len=16,
                world_size=1,
                training_dtype="bfloat16",
            )
        )
