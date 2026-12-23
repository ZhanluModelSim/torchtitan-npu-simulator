# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native TorchAO-NPU MXFP8 coverage for the two TND DSA model families."""

from collections import Counter

import pytest
from torchtitan_simulator.config import SimulationConfig, prepare_config
from torchtitan_simulator.runner import simulate

_MX_DUAL = "npu.npu_dynamic_mx_quant_with_dual_axis.default"
_MX_MM = "npu.npu_quant_matmul.default"
_GMM = "npu.npu_grouped_matmul.default"
_SFA = "npu.npu_sparse_flash_attention.default"
_MLA_WEIGHTS = ("wq_a", "wq_b", "wkv_a", "wo")
_FEED_FORWARD = ("w1", "w2", "w3")
_ROUTED_WEIGHTS = ("w1_EFD", "w2_EDF", "w3_EFD")
_FAMILIES = ("deepseek_v3_2", "glm5_2")


def _selected_weights(family, *, mtp):
    """Select weights according to the documented recipe and fixed smoke structure."""
    layer_count, dense_count = (2, 1) if family == "deepseek_v3_2" else (7, 3)
    blocks = [(f"layers.{index}", index < dense_count) for index in range(layer_count)]
    selected = set()
    if mtp:
        blocks.append(("mtp_layers.0", False))
        selected.add("mtp_layers.0.eh_proj.weight")
    for block, dense in blocks:
        selected.update(f"{block}.attention.{name}.weight" for name in _MLA_WEIGHTS)
        if dense:
            selected.update(f"{block}.feed_forward.{name}.weight" for name in _FEED_FORWARD)
        else:
            selected.update(f"{block}.moe.shared_experts.{name}.weight" for name in _FEED_FORWARD)
            selected.update(f"{block}.moe.routed_experts.inner_experts.{name}" for name in _ROUTED_WEIGHTS)
    return selected


def _assert_native_mx_capture(workload, expected, *, activation_checkpoint_mode):
    annotations = workload.iteration.schedule.annotations
    quantization = annotations["quantization_configuration"]
    assert quantization["enabled"] and quantization["recipe"] == "all_mxfp8"
    assert Counter(quantization["quantized_parameters"]) == Counter(expected)
    layouts = annotations["parameter_layouts"]
    gradients = annotations["gradient_validation"]
    assert set(layouts) == set(gradients)
    for name in expected:
        assert gradients[name]["shape"] == layouts[name]["original_shape"]
        assert gradients[name]["local_shape"] == layouts[name]["local_shape"]
        assert gradients[name]["dtype"] == layouts[name]["dtype"] == "torch.float32"

    memory = annotations["memory_plan"]
    quantized = {
        tensor.storage_key: tensor
        for event in memory.raw_events
        if "mx_quant" in event.raw_op_type
        for tensor in event.outputs
    }
    assert {tensor.dtype for tensor in quantized.values()} >= {"float8_e4m3fn", "uint8"}
    resident = [
        record for record in memory.tensor_lifetimes if record.storage_key in quantized and record.resident_num_bytes
    ]
    lifetime_by_storage = {record.storage_key: record for record in resident}
    assert len(lifetime_by_storage) == len(resident)
    slots = [slot for slot in memory.autograd_saved_tensors if slot.storage_key in quantized]
    assert {slot.dtype for slot in slots} >= {"float8_e4m3fn", "uint8"}
    for slot in slots:
        actual = quantized[slot.storage_key]
        lifetime = lifetime_by_storage[slot.storage_key]
        assert lifetime.resident_num_bytes == slot.storage_bytes == actual.storage_bytes
        assert lifetime.birth_seq <= slot.pack_seq <= slot.unpack_seq <= lifetime.death_seq
    kernels = [event for event in memory.raw_events if event.raw_op_type in {_MX_MM, _GMM}]
    for name in (_MX_MM, _GMM):
        relevant = [event for event in kernels if event.raw_op_type == name]
        assert {event.execution_kind for event in relevant} >= {"original_forward", "backward"}
        recompute = activation_checkpoint_mode != "none"
        assert any(event.execution_kind == "recompute" for event in relevant) is recompute
        assert any({tensor.dtype for tensor in event.inputs} >= {"float8_e4m3fn", "uint8"} for event in relevant)
    assert annotations["capture_validation"]["graph_acyclic"]
    assert annotations["capture_validation"]["peak_storage_unique"]


@pytest.mark.parametrize("family", _FAMILIES)
def test_mxfp8_preserves_smoke_geometry_and_counts_actual_codes_and_scales(family):
    workload = simulate(SimulationConfig(config=f"{family}_smoke", seq_len=64, enable_quantized_training=True))

    _assert_native_mx_capture(workload, _selected_weights(family, mtp=False), activation_checkpoint_mode="none")
    memory = workload.iteration.schedule.annotations["memory_plan"]
    params, tensors = (375264, 43) if family == "deepseek_v3_2" else (663440, 130)
    assert memory.persistent_param_bytes == params * 4
    assert memory.optimizer_state_bytes == params * 8 + tensors * 4
    assert memory.optimizer_state_storage_count == 3 * tensors
    quantized_weight = next(
        event
        for event in memory.raw_events
        if event.module_path == "layers.0.attention.wkv_a"
        and event.raw_op_type == _MX_DUAL
        and event.execution_kind == "original_forward"
        and sorted(event.inputs[0].shape) == [24, 64]
    )
    rows, columns = quantized_weight.inputs[0].shape
    assert [(tensor.shape, tensor.dtype) for tensor in quantized_weight.outputs] == [
        ((rows, columns), "float8_e4m3fn"),
        ((rows, 1, 2), "uint8"),
        ((rows, columns), "float8_e4m3fn"),
        ((1, columns, 2), "uint8"),
    ]


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("mode", ["full", "selective"])
def test_mxfp8_with_cp_tp_ep_fsdp_checkpoint_and_mtp(family, mode):
    workload = simulate(
        SimulationConfig(
            config=f"{family}_smoke",
            seq_len=64,
            local_batch_size=2,
            world_size=8,
            logical_rank=7,
            context_parallel_degree=2,
            tensor_parallel_degree=2,
            expert_parallel_degree=2,
            num_mtp_modules=1,
            activation_checkpoint_mode=mode,
            selective_ac_save_ops=["attention"] if mode == "selective" else None,
            enable_quantized_training=True,
        )
    )

    _assert_native_mx_capture(workload, _selected_weights(family, mtp=True), activation_checkpoint_mode=mode)
    annotations = workload.iteration.schedule.annotations
    events = annotations["communication_events"]
    assert any(event["comm_dim"] == "cp" and event["comm_primitive"] == "reduce_scatter" for event in events)
    assert any(event["comm_dim"] == "tp" for event in events)
    assert any(event["world_size"] == 2 and event["comm_primitive"] == "all_to_all" for event in events)
    assert {event["dtype"] for event in events}.isdisjoint({"float8_e4m3fn", "float8_e5m2", "uint8"})
    reductions = {event["op_id"] for event in events if event["gradient_reduction"] and event["comm_dim"] == "fsdp"}
    nodes = {node.op_id: node for template in workload.step_templates.values() for node in template.nodes.values()}
    pending = [node.op_id for node in nodes.values() if node.annotations["raw_op_type"] == "aten._fused_adamw_.default"]
    ancestors = set()
    while pending:
        op_id = pending.pop()
        if op_id not in ancestors:
            ancestors.add(op_id)
            pending.extend(nodes[op_id].predecessors)
    assert reductions and reductions <= ancestors
    memory = annotations["memory_plan"]
    assert memory.optimizer_state_bytes == 2 * memory.persistent_param_bytes + 4 * len(annotations["parameter_layouts"])
    sfa = [event for event in memory.raw_events if event.raw_op_type == _SFA]
    assert sfa and {event.inputs[0].dtype for event in sfa} == {"bfloat16"}
    assert any(event.module_path.startswith("mtp_layers.0.") for event in sfa)
    assert any(event.execution_kind == "recompute" for event in sfa) is (mode == "full")


@pytest.mark.parametrize("family", _FAMILIES)
def test_mxfp8_rejects_swapped_routed_experts_before_capture(family):
    config = SimulationConfig(
        config=f"{family}_smoke",
        enable_quantized_training=True,
        override_imports=[
            f"torchtitan_npu.override.{family}.sparse_attn.asc",
            "torchtitan_npu.override.common.swiglu_group.asc",
        ],
    )

    with pytest.raises(ValueError, match=r"requires the native routed experts without swiglu_group\.asc"):
        prepare_config(config)


def test_dsa_capture_rejects_block_fp8_recipe():
    config = SimulationConfig(
        config="deepseek_v3_2_smoke", enable_quantized_training=True, quantization_recipe="all_block_fp8"
    )

    with pytest.raises(ValueError, match="supports only the native all_mxfp8"):
        config.validate()
