# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import replace

import pytest
from torchtitan_simulator.config import SimulationConfig, build_meta_model, prepare_config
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
        matmuls = [node for node in layer_ops if node.annotations["raw_op_type"] == "aten.bmm.default"]
        assert matmuls
        assert {tuple(node.inputs[1].shape[-2:]) for node in matmuls} == {(64, 8), (8, 64)}


def test_omni20t_fsdp_shards_experts_and_captures_optimizer_offload():
    config = SimulationConfig(config="omni20t_tiny", world_size=2, data_parallel_shard_degree=2, seq_len=8)
    resident = simulate(config)
    offloaded = simulate(replace(config, memory_offload_optimizer_states=True))
    base = resident.iteration.schedule.annotations
    annotations = offloaded.iteration.schedule.annotations
    assert annotations["capture_validation"]["graph_acyclic"]

    layout = annotations["parameter_layouts"]["model.layers.4.ffn.w_gate"]
    assert layout["original_shape"] == (8, 32, 64)
    assert layout["local_shape"] == (4, 32, 64)
    assert annotations["parameter_layouts"] == base["parameter_layouts"]
    assert "mtp_layers.1.proj.weight" in annotations["gradient_validation"]
    fsdp = [event for event in annotations["communication_events"] if event["comm_dim"] == "fsdp"]
    assert {"allgather", "reduce_scatter"} <= {event["comm_primitive"] for event in fsdp}
    assert all(tuple(event["comm_ranks"][0]) == (0, 1) for event in fsdp)

    optimizer = offloaded.step_templates["s0_OPTIMIZER"]
    transfer_ops = [node.annotations["raw_op_type"] for node in optimizer.nodes.values()]
    assert transfer_ops.count("simulator.optimizer_h2d") == 1
    assert transfer_ops.count("simulator.optimizer_d2h") == 1
    assert annotations["memory_plan"].optimizer_state_bytes == base["memory_plan"].optimizer_state_bytes
    assert (
        annotations["memory_plan"].steady_state_optimizer_peak_active_bytes
        < base["memory_plan"].steady_state_optimizer_peak_active_bytes
    )


@pytest.mark.parametrize("seq_len", [4, 8], ids=["short-prefix", "selected-kv"])
def test_omni100t_dsa_uses_one_indexer_per_writer_and_no_ffn_on_retrieval_layers(seq_len):
    workload = simulate(SimulationConfig(config="omni100t_dsa_tiny", seq_len=seq_len))
    annotations = workload.iteration.schedule.annotations
    assert annotations["capture_validation"]["graph_acyclic"]
    assert "model.layers.3.attn.wk.weight" in annotations["gradient_validation"]
    assert "model.layers.11.attn.wq.weight" in annotations["gradient_validation"]
    assert "model.layers.11.attn.wk.weight" not in annotations["parameter_layouts"]
    assert "model.layers.11.attn.wq_idx.weight" not in annotations["parameter_layouts"]
    assert "model.layers.7.attn.wq_idx.weight" in annotations["parameter_layouts"]
    assert "model.layers.7.attn.wq_idx.weight" not in annotations["gradient_validation"]
    assert "model.layers.3.mem.table" in annotations["gradient_validation"]
    assert not any(name.startswith("model.layers.3.ffn.") for name in annotations["parameter_layouts"])

    raw = workload.captured_workload or workload
    forward = [
        node
        for template in raw.step_templates.values()
        for node in template.nodes.values()
        if node.annotations["phase"] == "forward"
    ]
    assert {
        node.annotations.get("module_path")
        for node in forward
        if node.annotations["raw_op_type"] == "aten.topk.default"
        and node.annotations.get("module_path", "").endswith(".attn")
    } == {"model.layers.3.attn", "model.layers.7.attn", "model.layers.15.attn"}
    gathers_selected_kv = any(
        node.annotations["raw_op_type"] == "aten.index.Tensor"
        and node.annotations.get("module_path") == "model.layers.3.attn"
        for node in forward
    )
    assert gathers_selected_kv == (seq_len == 8)
    assert sum(node.annotations["raw_op_type"] == "aten.nll_loss_forward.default" for node in forward) == 3


def test_omni100t_dsa_reference_builds_on_meta():
    prepared = prepare_config(SimulationConfig(config="omni100t_dsa", seq_len=8))
    model = build_meta_model(prepared)
    assert len(model.layers) == 192
    assert all(parameter.is_meta for parameter in model.parameters())
    assert sum(parameter.numel() for parameter in model.parameters()) == 99_897_605_121_028


def test_dsa_ep_uses_owner_weights_and_both_fsdp_meshes():
    workload = simulate(
        SimulationConfig(
            config="omni100t_dsa_tiny", seq_len=8, world_size=12, logical_rank=11, expert_parallel_degree=4
        )
    )
    annotations = workload.iteration.schedule.annotations
    assert annotations["capture_validation"]["graph_acyclic"]
    assert annotations["capture_validation"]["peak_storage_unique"]
    name = "model.layers.2.ffn.w_gate"
    layout = annotations["parameter_layouts"][name]
    assert layout["mesh_dim_names"] == ("efsdp", "ep")
    assert layout["original_shape"] == (8, 32, 64)
    # Rank 11 holds the final 20 of 64 rows (22 + 22 + 20) across two experts.
    assert layout["local_shape"] == (20, 64)
    assert annotations["gradient_validation"][name]["local_shape"] == layout["local_shape"]
    events = annotations["communication_events"]
    for ranks in ([3, 7, 11], list(range(12))):
        primitives = {event["comm_primitive"] for event in events if event["comm_ranks"] == [ranks]}
        assert {"allgather", "reduce_scatter"} <= primitives
    exchanges = [event for event in events if event["comm_dim"] == "ep"]
    # Ten routed layers, each with count, dispatch, combine and two reverse exchanges.
    assert len(exchanges) == 50
    assert all(event["comm_ranks"] == [[8, 9, 10, 11]] for event in exchanges)
    nodes = [node for template in workload.step_templates.values() for node in template.nodes.values()]
    gmms = [node for node in nodes if node.op_type == "grouped_mm"]
    forward = [node for node in gmms if node.annotations["phase"] == "forward"]
    assert len(forward) == 30
    assert len(gmms) == 90
    assert forward[0].inputs[1].shape == (2, 64, 32)
    assert forward[0].inputs[2].shape == (2,)
    assert not any(
        node.annotations["raw_op_type"] == "aten.select_backward.default"
        and node.outputs
        and node.outputs[0].shape == (8, 32, 64)
        for node in nodes
    )


@pytest.mark.parametrize("ep", [1, 16])
def test_dsa_rejects_missing_or_oversized_ep(ep):
    with pytest.raises(ValueError, match="dividing the expert count"):
        prepare_config(
            SimulationConfig(config="omni100t_dsa_tiny", seq_len=8, world_size=16, expert_parallel_degree=ep)
        )
