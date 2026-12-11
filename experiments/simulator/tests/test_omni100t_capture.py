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
