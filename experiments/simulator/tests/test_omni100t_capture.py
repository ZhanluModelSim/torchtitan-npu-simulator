# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import replace

import pytest
from torchtitan_simulator.config import SimulationConfig, build_meta_model, prepare_config
from torchtitan_simulator.memory.layer_scope import activation_layer_scope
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
    assert not gathers_selected_kv
    selections = [
        node
        for node in forward
        if node.annotations["raw_op_type"] == "aten.scatter_.value"
        and node.annotations.get("module_path", "").endswith(".attn")
    ]
    assert len(selections) == (3 if seq_len == 8 else 0)
    assert all(node.outputs[0].shape == (1, seq_len, seq_len) for node in selections)
    assert annotations["batch_configuration"]["global_valid_tokens"] == seq_len - 1
    assert [
        node.inputs[0].shape[0]
        for node in forward
        if node.annotations["raw_op_type"] == "aten.nll_loss_forward.default"
    ] == [seq_len - 1, seq_len - 2, seq_len - 3]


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
    assert len(exchanges) == 50 + 3 * 4
    assert all(event["comm_ranks"] == [[8, 9, 10, 11]] for event in exchanges)
    nodes = [node for template in workload.step_templates.values() for node in template.nodes.values()]
    gmms = [node for node in nodes if node.op_type == "grouped_mm"]
    forward = [node for node in gmms if node.annotations["phase"] == "forward"]
    assert len(forward) == 30
    assert len(gmms) == 90
    assert forward[0].inputs[1].shape == (2, 64, 24)
    assert forward[2].inputs[1].shape == (2, 24, 64)
    assert annotations["batch_configuration"]["global_valid_tokens"] == 7 * 12
    router_gathers = [
        node
        for node in nodes
        if node.annotations["phase"] == "forward"
        and node.annotations.get("module_path") == "model.layers.2.ffn"
        and node.annotations["raw_op_type"] == "aten.gather.default"
    ]
    assert [node.outputs[0].shape for node in router_gathers] == [(8, 3)]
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


@pytest.mark.parametrize("world,ep", [(1, 1), (8, 2)])
def test_dsa_bf16_mm_preserves_fp32_master_weights_and_gradients(world, ep):
    run = simulate(
        SimulationConfig(
            config="omni100t_dsa_tiny_host",
            seq_len=8,
            world_size=world,
            expert_parallel_degree=ep,
            mixed_precision_param="bfloat16",
            enable_omni_fusion=True,
            activation_checkpoint_mode="full",
        )
    )
    matrices = [
        n
        for step in run.step_templates.values()
        for n in step.nodes.values()
        if n.annotations["raw_op_type"] in {"aten.mm.default", "aten._grouped_mm.default"}
    ]
    assert {n.annotations["execution_kind"] for n in matrices} == {"original_forward", "backward", "recompute"}
    assert all([x.dtype for x in n.inputs[:2]] == ["bfloat16", "bfloat16"] for n in matrices)
    # Explicit dX and dW products in the streamed loss do not use Linear.
    if world > 1:
        assert any(n.annotations["raw_op_type"] == "aten._grouped_mm.default" for n in matrices)
        assert any(n.inputs[0].shape == (18, 128) and n.inputs[1].shape == (128, 64) for n in matrices)
    ann = run.iteration.schedule.annotations
    for name in ("model.embed.weight", "model.layers.0.attn.wq.weight", "lm_head.weight"):
        assert ann["parameter_layouts"][name]["dtype"] == "torch.float32"
        assert ann["gradient_validation"][name]["dtype"] == "torch.float32"


@pytest.mark.parametrize("mode", ["selective", "full"])
def test_dsa_checkpoint_input_copy_does_not_consume_decoder_offload_window(mode):
    run = simulate(
        SimulationConfig(
            config="omni100t_dsa_tiny_host",
            seq_len=8,
            activation_checkpoint_mode=mode,
            memory_offload_ac_saved_tensors=True,
        )
    )
    # Layer 3 has Engram without an FFN. The PLE input clone must not
    # consume either of the two available decoder blocks (3 and 4).
    assert "layers.2" in run.iteration.schedule.annotations["activation_transfer_plan"]["extended_d2h_layers"]
    nodes = run.step_templates["s0_F"].nodes
    copy = next(
        n for n in nodes.values() if n.op_type == "activation_d2h" and n.annotations["module_path"] == "layers.2"
    )
    (wait,) = [nodes[key] for key in copy.successors if nodes[key].op_type == "stream_wait"]
    assert {activation_layer_scope(nodes[key].annotations["module_path"]) for key in wait.successors} == {"layers.5"}
    plan = run.iteration.schedule.annotations["memory_plan"]
    lifetimes = {item.tensor_id: item for item in plan.tensor_lifetimes}
    ple = next(
        lifetimes[item.tensor_id]
        for item in plan.checkpoint_tensors
        if item.role == "input" and item.shape == (1, 8, 8) and activation_layer_scope(item.checkpoint_id) == "layers.2"
    )
    assert nodes[ple.producer_op].annotations["raw_op_type"] == "aten.clone.default"
    (buffer,) = [
        item
        for item in plan.activation_buffer_lifetimes
        if item.storage_key == ple.storage_key and item.birth_seq == ple.birth_seq
    ]
    layer_end = max(
        n.seq_idx
        for n in nodes.values()
        if activation_layer_scope(n.annotations.get("module_path", "")) == "layers.4"
        and n.annotations.get("raw_op_type") == "aten.mm.default"
    )
    assert layer_end <= buffer.death_seq < wait.seq_idx


def test_dsa_full_checkpoint_offloads_one_ple_slice_per_layer():
    run = simulate(
        SimulationConfig(
            config="omni100t_dsa_tiny_host",
            seq_len=8,
            activation_checkpoint_mode="full",
            memory_offload_ac_saved_tensors=True,
        )
    )
    plan = run.iteration.schedule.annotations["memory_plan"]
    inputs = [r for r in plan.checkpoint_tensors if r.role == "input" and r.dtype == "float32"]
    assert not any(r.shape == (1, 8, 16, 8) for r in inputs)
    slices = [r for r in inputs if r.shape == (1, 8, 8) and r.residency_policy == "offloaded"]
    assert len(slices) == 16
    assert {activation_layer_scope(r.checkpoint_id) for r in slices} == {f"layers.{i}" for i in range(16)}
    lifetimes = {t.tensor_id: t for t in plan.tensor_lifetimes}
    assert len({lifetimes[r.tensor_id].storage_key for r in slices}) == 16

    # Layer 0 has four FP32 residual streams, one PLE slice, positions and two history IDs.
    transfers = {r["layer"]: r["transfer_bytes"] for r in plan.to_summary_dict()["activation_offload_by_layer"]}
    assert transfers["layers.0"] == 8 * (4 * 64 + 8) * 4 + (8 + 8 + 2) * 8


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("absorb", [False, True])
def test_dsa_empty_expert_owner_keeps_backward_and_collectives(fused, absorb):
    run = simulate(
        SimulationConfig(
            config="omni100t_dsa_tiny_host",
            seq_len=2,
            world_size=8,
            expert_parallel_degree=8,
            logical_rank=7,
            enable_omni_fusion=fused,
            omni_absorb_router_scores=absorb,
        )
    )
    annotations = run.iteration.schedule.annotations
    assert annotations["capture_validation"]["graph_acyclic"]
    assert annotations["batch_configuration"]["global_valid_tokens"] == 8
    assert "model.layers.2.ffn.w_gate" in annotations["gradient_validation"]
    assert any(
        node.op_type == "grouped_mm" and node.inputs[0].shape == (0, 64)
        for node in run.step_templates["s0_F"].nodes.values()
    )
    # EP and WORLD have the same membership here. The canonical domain
    # label can resolve to WORLD. Check the actual collective and its ranks.
    exchanges = [event for event in annotations["communication_events"] if event["comm_primitive"] == "all_to_all"]
    assert len(exchanges) >= 50
    assert all(event["comm_ranks"] == [list(range(8))] for event in exchanges)


@pytest.mark.parametrize(("seq_len", "full_causal_layers", "masked_layers"), [(4, 18, 0), (8, 14, 4), (9, 2, 4)])
def test_omni_fusion_respects_dsa_and_swa_limits(seq_len, full_causal_layers, masked_layers):
    run = simulate(SimulationConfig(config="omni100t_dsa_tiny", seq_len=seq_len, enable_omni_fusion=True))
    raw = run.captured_workload or run
    ops = [
        node.annotations["raw_op_type"] for template in raw.step_templates.values() for node in template.nodes.values()
    ]
    assert ops.count("npu.npu_fusion_attention_v3.default") == full_causal_layers + masked_layers
    assert ops.count("npu.npu_fusion_attention_grad_v3.default") == full_causal_layers + masked_layers
    masked = [
        node
        for node in raw.step_templates["s0_F"].nodes.values()
        if node.annotations["raw_op_type"] == "npu.npu_fusion_attention_v3.default"
        and node.inputs[3].shape == (1, 1, seq_len, seq_len)
    ]
    assert len(masked) == masked_layers
    for node in masked:
        q, k, v, mask = node.inputs[:4]
        assert q.shape[1] > k.shape[1] and k.shape == v.shape
        assert mask.dtype == "bool"
    assert ops.count("aten.cos.default") == ops.count("aten.sin.default") == 1
    assert "npu.npu_rms_norm.default" in ops
    rotary = [
        node
        for node in raw.step_templates["s0_F"].nodes.values()
        if node.annotations["raw_op_type"] == "npu.npu_rotary_mul.default"
    ]
    assert len(rotary) == 26
    for node in rotary:
        x, cos, sin = node.inputs[:3]
        assert cos.shape == sin.shape == (1, 1, seq_len, x.shape[-1])


def test_omni_fusion_is_specific_to_dsa():
    with pytest.raises(ValueError, match="requires Omni100T DSA"):
        prepare_config(SimulationConfig(config="omni100t_v3_tiny", enable_omni_fusion=True))


def test_dsa_fused_ep_preserves_route_widths_and_prefetch_order():
    from collections import Counter

    run = simulate(
        SimulationConfig(
            config="omni100t_dsa_tiny_host",
            world_size=8,
            expert_parallel_degree=2,
            seq_len=8,
            enable_omni_fusion=True,
            memory_offload_ac_saved_tensors=True,
            memory_offload_optimizer_states=True,
        )
    )
    annotations = run.iteration.schedule.annotations
    assert annotations["capture_validation"]["graph_acyclic"]
    assert len(annotations["gradient_validation"]) == 395
    assert "model.layers.2.ffn.router.weight" in annotations["gradient_validation"]
    fwd = list(run.step_templates["s0_F"].nodes.values())
    bwd = list(run.step_templates["s0_B"].nodes.values())
    prefetched = [
        node.annotations["fsdp_module_fqn"]
        for node in fwd
        if node.op_type == "allgather" and node.annotations.get("fsdp_prefetch_type") == "forward"
    ]
    assert prefetched[0] == "model.layers.0"
    assert not {"model.embed", "model.ple", "lm_head"}.intersection(prefetched)
    sources = [
        node.annotations["fsdp_prefetch_source_fqn"]
        for node in fwd
        if node.op_type == "allgather" and node.annotations.get("fsdp_module_fqn") == "model.layers.2"
    ]
    assert sources == ["model.layers.1", "model.layers.1"]
    assert {f"model.layers.{i}" for i in range(16)} <= set(prefetched)
    # 29 ordinary FSDP groups and one streamed projection shared by all three heads.
    for nodes in (fwd, bwd):
        gathers = [node for node in nodes if node.op_type == "allgather"]
        assert len(gathers) == 29 + 8
        blocks = [node.outputs[0].shape for node in gathers if len(node.outputs[0].shape) == 2]
        assert blocks == [(128, 64)] * 7 + [(104, 64)]
    reductions = [node for node in bwd if node.op_type == "reduce_scatter"]
    assert len(reductions) == 29 + 8
    head_grads = [node for node in reductions if len(node.outputs[0].shape) == 2]
    assert len(head_grads) == 8
    assert all(node.annotations["gradient_reduction"] for node in head_grads)
    assert all(node.annotations["communication_owner"] == "L1_STAGE" for node in head_grads)
    assert all(node.inputs[0].dtype == "bfloat16" for node in head_grads)
    assert all(node.attrs["collective_facts"]["reduction"]["operation"] == "SUM" for node in head_grads)
    assert sum(node.op_type == "all_to_all" for node in fwd + bwd) == 82 + 24
    for name, width in (("model.embed", 64), ("model.ple", 128), ("lm_head", 64)):
        layout = annotations["parameter_layouts"][f"{name}.weight"]
        assert layout["mesh_dim_names"] == ("fsdp",)
        assert layout["local_shape"] == (125, width)
        assert annotations["gradient_validation"][f"{name}.weight"]["local_shape"] == (125, width)
    memory = annotations["memory_plan"]
    assert not any(m.module_fqn in {"model.embed", "model.ple", "lm_head"} for m in memory.fsdp_residency_events)
    embedding_grads = [
        r.outputs[0].shape for r in memory.raw_events if r.raw_op_type == "aten.embedding_dense_backward.default"
    ]
    assert sorted(embedding_grads) == [(125, 64), (125, 64), (125, 128)]
    short = "model.layers.3.mem.fw_b.weight"
    assert annotations["parameter_layouts"][short]["original_shape"] == (1, 64)
    assert annotations["parameter_layouts"][short]["local_shape"] == (8,)
    assert annotations["gradient_validation"][short]["local_shape"] == (8,)
    assert "model.layers.3.attn.wq_idx.weight" not in annotations["gradient_validation"]
    assert annotations["gradient_validation"]["lm_head.weight"]["dtype"] == "torch.float32"
    updates = {
        name
        for node in run.step_templates["s0_OPTIMIZER"].nodes.values()
        for name in node.annotations.get("optimizer_updated_parameter_names", ())
    }
    assert {short, "model.embed.weight", "model.ple.weight", "lm_head.weight"} <= updates

    # A delayed EP payload must hold back its consumer without blocking
    # the independent shared projections. Count exchange is separate.
    path = "model.layers.2.ffn"
    layer = [node for node in fwd if node.annotations.get("module_path") == path]
    _, dispatch, combine = [node for node in layer if node.op_type == "all_to_all"]
    gate, up, down = [
        node
        for node in fwd
        if node.annotations.get("module_path", "").startswith(f"{path}.shared.")
        and node.annotations["raw_op_type"] == "aten.mm.default"
    ]
    grouped = next(node for node in layer if node.annotations["raw_op_type"] == "aten._grouped_mm.default")
    assert dispatch.annotations["stream_id"] == combine.annotations["stream_id"]
    assert gate.annotations["stream_id"] == up.annotations["stream_id"] == down.annotations["stream_id"]
    assert dispatch.annotations["stream_id"] != gate.annotations["stream_id"]

    def downstream(node, events):
        # Modeled waits can share their consumer's sequence index.
        successors = {event.op_id: event.successors for event in events}
        reachable = set()
        pending = [node.op_id]
        while pending:
            key = pending.pop()
            if key not in reachable:
                reachable.add(key)
                pending.extend(successors.get(key, ()))
        return reachable

    # Layer 2 offload may overlap layer 3 compute and layer 4 prefetch,
    # but layer 4 must wait for the activation buffer before computing.
    copy = next(
        node for node in fwd if node.op_type == "activation_d2h" and node.annotations["module_path"] == "layers.2"
    )
    blocked = downstream(copy, fwd)
    gathers = [
        node
        for node in fwd
        if node.op_type == "allgather" and node.annotations.get("fsdp_module_fqn") == "model.layers.4"
    ]
    assert len(gathers) == 2 and all(node.op_id not in blocked for node in gathers)
    for index in (3, 4):
        projections = [
            node
            for node in fwd
            if node.annotations.get("module_path", "").startswith(f"model.layers.{index}.")
            and node.annotations["raw_op_type"] == "aten.mm.default"
        ]
        assert projections and all((node.op_id in blocked) == (index == 4) for node in projections)

    first = downstream(dispatch, fwd)
    second = downstream(combine, fwd)
    assert gate.op_id not in first and grouped.op_id in first
    assert not second.intersection({up.op_id, down.op_id})
    joined = second & downstream(down, fwd)
    assert any(node.op_type == "stream_wait" and node.op_id in joined for node in fwd)

    # The inverse of combine carries D, the inverse of dispatch carries
    # D+1 (the extra channel slot). Delay each independently. Its wait
    # must guard routed consumers but never the local shared projections.
    reverse = sorted(
        (node for node in bwd if node.annotations.get("module_path", "").split(".shared.")[0] == path),
        key=lambda node: node.seq_idx,
    )
    send, receive = [node for node in reverse if node.op_type == "all_to_all"]
    assert [node.inputs[0].shape[-1] for node in (send, receive)] == [64, 65]
    shared_grads = [node for node in reverse if node.annotations["raw_op_type"] == "aten.mm.default"]
    assert len(shared_grads) == 6
    for exchange, independent, consumer_op in (
        (send, shared_grads[:4], "torchtitan_npu.npu_moe_token_unpermute_grad_unweighted.default"),
        (receive, shared_grads[4:], "npu.npu_moe_token_permute_grad.default"),
    ):
        (producer,) = [node for node in reverse if node.op_id in exchange.predecessors]
        (wait,) = [
            node
            for node in reverse
            if node.annotations["raw_op_type"] == "_c10d_functional.wait_tensor.default"
            and exchange.op_id in node.predecessors
        ]
        assert all(
            node.annotations["stream_id"] == dispatch.annotations["stream_id"] for node in (producer, exchange, wait)
        )
        (consumer,) = [node for node in reverse if node.annotations["raw_op_type"] == consumer_op]
        assert consumer.op_id in downstream(wait, bwd)
        assert producer.seq_idx < independent[0].seq_idx
        blocked = downstream(exchange, bwd)
        for mm in independent:
            assert mm.annotations["stream_id"] == gate.annotations["stream_id"]
            assert mm.op_id not in blocked
            assert exchange.op_id not in downstream(mm, bwd)
    assert receive.op_id in downstream(send, bwd)

    ops = Counter(node.annotations["raw_op_type"] for node in fwd + bwd)
    for op, count in (("omni_mhc_pre", 32), ("mhc_expand", 32), ("swiglu_clamp", 22)):
        assert ops[f"virt.{op}.default"] == ops[f"virt.{op}_backward.default"] == count
    assert ops["virt.mhc_sinkhorn_unclamped.default"] == ops["virt.mhc_collapse.default"] == 0
    assert ops["aten._safe_softmax.default"] == 0
    assert ops["aten.silu.default"] == 0
    assert ops["npu.npu_moe_token_permute.default"] == 20
    # Only the token permutation participates in backward. The other
    # permutation carries a discrete, non-differentiable channel count.
    assert ops["npu.npu_moe_token_permute_grad.default"] == 10
    assert ops["torchtitan_npu.npu_moe_re_routing.default"] == 10
    assert ops["npu.npu_moe_token_unpermute_grad.default"] == 10
    assert ops["torchtitan_npu.npu_moe_token_unpermute_grad_unweighted.default"] == 10
    for node in fwd + bwd:
        if node.annotations["raw_op_type"].startswith(("virt.mhc_", "virt.omni_mhc_")):
            assert node.attrs["tensor_semantics"]["version"] == 1
    assert all(
        node.inputs[0].shape[-1] == 65
        for node in fwd
        if node.annotations["raw_op_type"] == "torchtitan_npu.npu_moe_re_routing.default"
    )


@pytest.mark.parametrize("fused, prefetch", [(False, False), (True, False), (True, True)])
def test_dsa_ep_absorbs_scores_before_down_projection(fused, prefetch):
    run = simulate(
        SimulationConfig(
            config="omni100t_dsa_tiny_host",
            world_size=8,
            expert_parallel_degree=2,
            seq_len=8,
            enable_omni_fusion=fused,
            omni_absorb_router_scores=True,
            omni_engram_residency="npu" if prefetch else None,
            enable_omni_engram_prefetch=prefetch,
            memory_offload_ac_saved_tensors=True,
        )
    )
    annotations = run.iteration.schedule.annotations
    assert "model.layers.2.ffn.router.weight" in annotations["gradient_validation"]
    assert annotations["capture_validation"]["graph_acyclic"]
    for phase in ("s0_F", "s0_B"):
        exchanges = [
            node
            for node in run.step_templates[phase].nodes.values()
            if node.op_type == "all_to_all" and node.inputs[0].shape == (16, 1) and node.inputs[0].dtype == "float32"
        ]
        assert len(exchanges) == 10
        if fused:
            payload_streams = {
                node.annotations["stream_id"]
                for node in run.step_templates[phase].nodes.values()
                if node.op_type == "all_to_all" and node.inputs[0].shape == (16, 65)
            }
            assert len(payload_streams) == 1
            assert {node.annotations["stream_id"] for node in exchanges} == payload_streams

    if prefetch:
        nodes = [node for step in run.step_templates.values() for node in step.nodes.values()]
        assert not any(node.attrs.get("engram_transfer") for node in nodes)
        for op in ("virt.omni_fast_weights.default", "virt.omni_fast_weights_backward.default"):
            assert sum(node.annotations["raw_op_type"] == op for node in nodes) == 4

    plan = annotations["memory_plan"]
    lifetimes = {tensor.tensor_id: tensor for tensor in plan.tensor_lifetimes}
    saved = [
        lifetimes[record.tensor_id]
        for record in plan._activation_prefetch_records()
        if record.checkpoint_id == "part0:layers.2"
    ]
    assert any(t.shape == (16, 24) and t.dtype == "bfloat16" for t in saved)
    assert not any(t.shape == (16, 24) and t.dtype == "float32" for t in saved)
    assert not any(t.shape == (16, 64) and "_wrap_tensor_autograd" in t.producer_raw_op for t in saved)


def test_omni_absorb_router_scores_requires_dsa_ep():
    with pytest.raises(ValueError, match="omni_absorb_router_scores"):
        prepare_config(SimulationConfig(config="omni100t_dsa_tiny", omni_absorb_router_scores=True))
    with pytest.raises(ValueError, match="must be boolean"):
        SimulationConfig(config="omni100t_dsa_tiny", omni_absorb_router_scores="false").validate()


def test_dsa_fused_ep_rejects_excessive_permute_indices():
    with pytest.raises(ValueError, match="local route indices"):
        prepare_config(
            SimulationConfig(
                config="omni100t_dsa",
                enable_omni_fusion=True,
                seq_len=1 << 20,
                world_size=16384,
                expert_parallel_degree=128,
                local_batch_size=1,
            )
        )


def test_masked_dsa_preserves_nontriangular_selection_and_grouped_gradients(monkeypatch):
    import torch
    import torch_npu
    from torch.nn import functional as F
    from torchtitan_simulator.compat.attention import masked_fusion_attention_v3

    from torchtitan_npu.models.omni100t.layers import masked_gqa

    # Two different selections, with rectangular CP-local query / global KV lengths.
    visible = torch.tensor(
        [[[[1, 0, 1, 0, 0], [0, 1, 0, 1, 0], [1, 0, 0, 0, 1]]], [[[0, 1, 1, 0, 0], [1, 0, 0, 1, 0], [0, 0, 1, 0, 1]]]],
        dtype=torch.bool,
    )
    rng = torch.Generator().manual_seed(24)
    q, k, v = (
        torch.randn(2, h, t, 8, dtype=torch.float64, generator=rng, requires_grad=True)
        for h, t in ((4, 3), (2, 5), (2, 5))
    )
    upstream = torch.randn(q.shape, dtype=q.dtype, generator=rng)

    def grouped(query, key, value, atten_mask, head_num, input_layout, sparse_mode, scale):
        assert head_num == 4 and input_layout == "BNSD" and sparse_mode == 0
        assert key.shape == value.shape == (2, 2, 5, 8)
        assert torch.equal(atten_mask, ~visible)
        return F.scaled_dot_product_attention(query, key, value, attn_mask=~atten_mask, enable_gqa=True, scale=scale)

    def forward(query, key, value, atten_mask, head_num, input_layout, sparse_mode, scale, **kwargs):
        out = grouped(query, key, value, atten_mask, head_num, input_layout, sparse_mode, scale)
        return out, torch.empty(0), torch.empty(0)

    def backward(query, key, value, atten_mask, head_num, input_layout, sparse_mode, scale_value, dy, **kwargs):
        with torch.enable_grad():
            output = grouped(query, key, value, atten_mask, head_num, input_layout, sparse_mode, scale_value)
            return torch.autograd.grad(output, (query, key, value), dy)

    monkeypatch.setattr(torch_npu, "npu_fusion_attention_v3", forward)
    monkeypatch.setattr(torch.ops.npu, "npu_fusion_attention_grad_v3", backward)
    reference = masked_gqa(q, k, v, visible)
    actual = masked_fusion_attention_v3(q, k, v, visible)
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (q, k, v), upstream), torch.autograd.grad(reference, (q, k, v), upstream)
    )
