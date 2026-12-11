# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
from torchtitan_simulator.config import SimulationConfig, prepare_config
from torchtitan_simulator.runner import simulate


def test_omni100t_long_context_capture_preserves_attention_memory_and_mtp():
    workload = simulate(SimulationConfig(config="omni100t_v3_tiny", seq_len=33))
    annotations = workload.iteration.schedule.annotations
    assert annotations["capture_validation"]["graph_acyclic"]
    assert annotations["model_configuration"]["num_layers"] == 16
    assert annotations["model_configuration"]["num_mtp_layers"] == 2

    raw = workload.captured_workload or workload
    nodes = [node for template in raw.step_templates.values() for node in template.nodes.values()]
    fwd = [node for node in nodes if node.annotations["phase"] == "forward"]
    assert any(node.annotations["raw_op_type"] == "aten.linalg_solve_triangular.default" for node in fwd)
    assert any(node.annotations["raw_op_type"] == "aten.topk.default" for node in fwd)
    assert any(node.annotations["raw_op_type"] == "aten.index_add_.default" for node in fwd)
    assert sum(node.annotations["raw_op_type"] == "aten.nll_loss_forward.default" for node in fwd) == 3

    gradients = annotations["gradient_validation"]
    for name in (
        "model.layers.3.mem.table",
        "model.layers.3.attn.pool_w",
        "model.layers.4.ffn.w_gate",
        "model.layers.7.attn.w_uk",
        "model.loop_inject.weight",
        "mtp_layers.1.proj.weight",
        "lm_head.weight",
    ):
        assert gradients[name]["dtype"] == "torch.float32"
    assert "model.halt.weight" not in gradients


def test_omni100t_rejects_multiple_microbatches():
    with pytest.raises(ValueError, match="one microbatch per step"):
        prepare_config(SimulationConfig(config="omni100t_v3_tiny", seq_len=8, global_batch_size=2))


@pytest.mark.parametrize(("seq_len", "active_mtp_heads"), [(2, 0), (3, 1), (8, 2), (24, 2)])
def test_omni100t_capture_keeps_gradients_for_active_short_sequence_paths(seq_len, active_mtp_heads):
    workload = simulate(SimulationConfig(config="omni100t_v3_tiny", seq_len=seq_len))
    annotations = workload.iteration.schedule.annotations
    assert annotations["capture_validation"]["graph_acyclic"]

    gradients = annotations["gradient_validation"]
    assert gradients["model.layers.3.attn.w_uk"]["dtype"] == "torch.float32"
    assert gradients["lm_head.weight"]["dtype"] == "torch.float32"
    assert not any(name.endswith(".pool_w") for name in gradients)
    assert {
        "model.layers.3.attn.pool_w",
        "model.layers.7.attn.pool_w",
        "model.layers.15.attn.pool_w",
    } <= set(annotations["inactive_gradient_parameters"])
    assert {name for name in gradients if name.startswith("mtp_layers.") and name.endswith(".proj.weight")} == {
        f"mtp_layers.{index}.proj.weight" for index in range(active_mtp_heads)
    }


def test_omni20t_capture_preserves_channel_group_gemms_and_core_layer_schedule():
    workload = simulate(SimulationConfig(config="omni20t_tiny", seq_len=33))
    annotations = workload.iteration.schedule.annotations
    assert annotations["capture_validation"]["graph_acyclic"]
    assert annotations["model_configuration"]["num_mtp_layers"] == 2
    assert "model.layers.7.ffn.w_gate" in annotations["gradient_validation"]
    assert "model.layers.7.ffn.channel_router.weight" not in annotations["gradient_validation"]
    assert "model.layers.7.ffn.route_bias" not in annotations["gradient_validation"]

    raw = workload.captured_workload or workload
    forward = [
        node
        for template in raw.step_templates.values()
        for node in template.nodes.values()
        if node.annotations["phase"] == "forward"
    ]
    assert sum(node.annotations["raw_op_type"] == "aten.nll_loss_forward.default" for node in forward) == 3
    for layer, expected_calls in ((4, 1), (7, 2), (11, 2)):
        path = f"model.layers.{layer}.ffn"
        layer_ops = [node for node in forward if node.annotations.get("module_path") == path]
        assert sum(node.annotations["raw_op_type"] == "aten.topk.default" for node in layer_ops) == 2 * expected_calls
        matmuls = [node for node in layer_ops if node.annotations["raw_op_type"] == "aten.mm.default"]
        assert matmuls
        assert {tuple(node.inputs[1].shape) for node in matmuls} == {(64, 8), (8, 64)}
