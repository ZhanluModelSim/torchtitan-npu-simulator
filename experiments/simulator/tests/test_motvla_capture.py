# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Capture MotVLA's full-patch prefix, paired action stream, and AdamW step."""

from collections import Counter
from copy import deepcopy
from typing import Any

import pytest
import torch
from torch.utils.checkpoint import DefaultDeviceType
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan_simulator.config import SimulationConfig, prepare_config
from torchtitan_simulator.runner import simulate
from torchtitan_simulator.validation import validate_workload

from torchtitan_npu.models.motvla.model import VLA, get_config
from torchtitan_npu.models.motvla.training import apply_motvla_full_activation_checkpoint


@pytest.mark.parametrize(("world", "rank"), [(1, 0), (2, 0), (2, 1)])
def test_motvla_captures_reference_objective_and_gradients(world, rank):
    workload = simulate(
        SimulationConfig(
            config="motvla_tiny",
            seq_len=100,
            local_batch_size=1,
            world_size=world,
            data_parallel_shard_degree=world,
            logical_rank=rank,
        )
    )
    validation = validate_workload(workload)
    assert validation["graph_acyclic"] and validation["peak_storage_unique"]
    annotations = workload.iteration.schedule.annotations
    manifest = annotations["gradient_validation"]
    assert len(manifest) == 404
    assert not any(name.startswith("teacher.") for name in manifest)
    assert {
        "student.backbone.vision.patch.weight",
        "student.backbone.layers.0.attention.k.weight",
        "student.backbone.layers.7.attention.v.weight",
        "student.backbone.lm_head.weight",
        "student.action.out.weight",
        "distiller.project.weight",
    } <= manifest.keys()
    layouts = annotations["parameter_layouts"]
    assert layouts["student.backbone.vision.patch.weight"]["original_shape"] == (32, 3, 14, 14)
    assert layouts["student.backbone.vision.patch.weight"]["local_shape"] == (32 // world, 3, 14, 14)
    memory = annotations["memory_plan"]
    param_bytes = sum(layout["storage_bytes"] for layout in layouts.values())
    trainable_bytes = sum(layouts[name]["storage_bytes"] for name in manifest)
    assert memory.persistent_param_bytes == param_bytes
    assert memory.optimizer_state_bytes == 2 * trainable_bytes + 4 * len(manifest)

    nodes = [node for template in workload.step_templates.values() for node in template.nodes.values()]
    counts = Counter(node.annotations["raw_op_type"] for node in nodes)
    # Native nonzero operators elsewhere in the graph share this established
    # raw name after static routing is normalized to aten.nonzero.default.
    assert counts["aten.nonzero.default"] >= 8 * (4 + 2)
    assert counts["npu.npu_rms_norm.default"]
    assert counts["npu.npu_rms_norm_backward.default"]
    assert not counts["fused.rms_norm.default"]
    assert not counts["fused.rms_norm_grad.default"]
    assert not counts["aten.nonzero_static.default"]
    assert counts["routing.bincount_with_size.default"] == 8 * 2
    assert counts["aten.mse_loss.default"] == counts["aten.mse_loss_backward.default"] == 1
    assert counts["aten.convolution.default"] == 1
    assert bool(counts["c10d._reduce_scatter_base_.default"]) == (world > 1)


def test_full_checkpoint_replay_preserves_router_state_and_gradients(monkeypatch):
    monkeypatch.setattr(DefaultDeviceType, "_default_device_type", "cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        student = VLA(get_config("tiny"))
        eager = student.backbone.layers[0]
        with torch.no_grad():
            eager.ffn.router.weight.zero_()
        eager = deepcopy(eager)
        apply_motvla_full_activation_checkpoint(student, FullAC.Config())
        checkpointed = student.backbone.layers[0]
        features = torch.randn(1, 8, 64)
        valid = torch.tensor([[True, True, True, False, True, True, True, True]])
        image = torch.tensor([[True, True, True, True, False, False, False, False]])
        for step in range(2):
            eager.zero_grad(set_to_none=True)
            checkpointed.zero_grad(set_to_none=True)
            eager_x = features.clone().requires_grad_()
            replay_x = features.clone().requires_grad_()
            expected = eager(eager_x, valid, image, capture_kv=True)
            actual = checkpointed(replay_x, valid, image, capture_kv=True)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for output, kv in (expected, actual):
                (output.square().mean() + kv[0].mean() + kv[1].mean()).backward()
            torch.testing.assert_close(replay_x.grad, eager_x.grad, rtol=0, atol=0)
            for reference, observed in zip(eager.parameters(), checkpointed.parameters(), strict=True):
                torch.testing.assert_close(observed.grad, reference.grad, rtol=0, atol=0)
            for reference, observed in zip(eager.buffers(), checkpointed.buffers(), strict=True):
                torch.testing.assert_close(observed, reference, rtol=0, atol=0)
            if step == 0:
                assert checkpointed.ffn.bias_image.count_nonzero() > 0
                assert checkpointed.ffn.bias_text.count_nonzero() > 0


def test_full_checkpoint_captures_student_recompute_and_activation_transfers():
    workload = simulate(
        SimulationConfig(
            config="motvla_tiny",
            seq_len=100,
            world_size=2,
            data_parallel_shard_degree=2,
            activation_checkpoint_mode="full",
            memory_offload_ac_saved_tensors=True,
        )
    )
    annotations = workload.iteration.schedule.annotations
    assert len(annotations["gradient_validation"]) == 404
    assert annotations["activation_transfer_plan"]
    events = annotations["memory_plan"].raw_events
    recomputed = [event for event in events if event.execution_kind == "recompute"]
    assert sum(event.raw_op_type == "aten.nonzero.default" for event in recomputed) >= 8 * (4 + 2)
    assert sum(event.raw_op_type == "routing.bincount_with_size.default" for event in recomputed) == 8 * 2
    assert validate_workload(workload)["graph_acyclic"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"seq_len": 99}, "text length"),
        ({"activation_checkpoint_mode": "selective"}, "full activation checkpointing only"),
        ({"world_size": 2, "expert_parallel_degree": 2}, "requires a grouped-experts preset"),
        ({"enable_quantized_training": True}, "quantization"),
        ({"num_mtp_modules": 1}, "no MTP"),
    ],
)
def test_unsupported_motvla_config_is_rejected(kwargs: dict[str, Any], message: str):
    options: dict[str, Any] = {"config": "motvla_tiny", "seq_len": 100, **kwargs}
    with pytest.raises(ValueError, match=message):
        prepare_config(SimulationConfig(**options))


def test_grouped_motvla_experts_match_native_routing_gradients_and_biases():
    from copy import deepcopy

    import torch

    from torchtitan_npu.models.motvla.model import MoE, get_config

    torch.manual_seed(2026)
    reference = MoE(get_config("tiny"))
    grouped = deepcopy(reference)
    grouped.enable_grouped()
    x = torch.randn(2, 17, reference.c.width, requires_grad=True)
    grouped_x = x.detach().clone().requires_grad_()
    image = torch.arange(17).expand(2, -1) < 9
    valid = torch.arange(17).expand(2, -1) < 14
    expected = reference(x, image, valid)
    actual = grouped(grouped_x, image, valid)
    torch.testing.assert_close(actual, expected)
    expected.square().sum().backward()
    actual.square().sum().backward()
    torch.testing.assert_close(grouped_x.grad, x.grad)
    for name in ("bias_image", "bias_text"):
        torch.testing.assert_close(getattr(grouped, name), getattr(reference, name), rtol=0, atol=0)
    for name in ("gate", "up", "down"):
        stacked_grad = getattr(grouped.grouped.experts, name).grad
        for expert_idx, expert in enumerate(reference.experts):
            param = getattr(expert, name).weight
            expected_grad = param.grad if param.grad is not None else torch.zeros_like(param)
            torch.testing.assert_close(stacked_grad[expert_idx], expected_grad)
    for name, param in reference.named_parameters():
        if not name.startswith("experts."):
            torch.testing.assert_close(grouped.get_parameter(name).grad, param.grad)


def test_motvla_ep_captures_grouped_gemms_and_excludes_padding_from_expert_exchange():
    workload = simulate(
        SimulationConfig(
            config="motvla_tiny_grouped",
            seq_len=100,
            local_batch_size=1,
            world_size=4,
            data_parallel_shard_degree=4,
            expert_parallel_degree=2,
        )
    )
    nodes = [node for template in workload.step_templates.values() for node in template.nodes.values()]
    counts = Counter(node.annotations["raw_op_type"] for node in nodes)
    assert counts["aten._grouped_mm.default"] == 8 * (3 + 6)
    assert counts["_c10d_functional.all_to_all_single.default"] == 8 * (3 + 2)
    proofs = [facts["a2a_proof"] for node in nodes if "a2a_proof" in (facts := node.attrs.get("collective_facts", {}))]
    assert len(proofs) == 8 * (2 + 2)
    assert all(proof["ordered_group"] == [0, 1] for proof in proofs)
    assert all(proof["num_tokens_per_rank"] == [225, 225] for proof in proofs)
    annotations = workload.iteration.schedule.annotations
    assert "student.backbone.layers.0.ffn.grouped.experts.gate" in annotations["gradient_validation"]


def test_motvla_grouped_backward_offsets_retain_balanced_sizes():
    """Backward grouped GEMMs keep the retained group sizes through saved-tensor packing.

    The tiny EP1 geometry splits 450 selections over 4 experts into an uneven
    (113, 113, 112, 112) split, so prediction cannot assume a balanced split
    and must observe the retained sizes on every forward and backward node.
    """
    workload = simulate(
        SimulationConfig(
            config="motvla_tiny_grouped",
            seq_len=100,
            local_batch_size=1,
            world_size=4,
            data_parallel_shard_degree=4,
        )
    )
    nodes = [node for template in workload.step_templates.values() for node in template.nodes.values()]
    grouped = [node for node in nodes if node.annotations["raw_op_type"] == "aten._grouped_mm.default"]
    assert len(grouped) == 8 * (3 + 6)
    sizes_seen = []
    for node in grouped:
        sizes = node.attrs.get("group_sizes")
        assert sizes is not None, f"grouped GEMM {node.op_id} lost the retained group sizes"
        sizes_seen.append(tuple(sizes))
    selections = 2 * (3 * 44 + (100 - 7))
    experts = 4
    assert set(sizes_seen) == {tuple(selections // experts + int(idx < selections % experts) for idx in range(experts))}


def test_motvla_grouped_meta_casts_fp32_master_weights_for_native_gemm():
    import torch

    from torchtitan_npu.models.motvla.model import MoE, get_config

    config = get_config("tiny")
    with torch.device("meta"):
        module = MoE(config)
        module.enable_grouped()
        experts = module.grouped.experts
        tokens = torch.empty(8, config.width, requires_grad=True)
        counts = torch.empty(config.experts, dtype=torch.int64)
        output = experts(tokens, counts)
        output.sum().backward()
    assert output.shape == tokens.shape and output.dtype == torch.float32
    assert experts.gate.grad.shape == experts.gate.shape


def test_motvla_student30b_config_and_optimizer_build_validate():
    """The student30b preset builds its config and grouped AdamW and captures cleanly."""
    workload = simulate(
        SimulationConfig(
            config="motvla_student30b",
            seq_len=100,
            local_batch_size=1,
            world_size=1,
            data_parallel_shard_degree=1,
        )
    )
    validation = validate_workload(workload)
    assert validation["graph_acyclic"] and validation["peak_storage_unique"]
    annotations = workload.iteration.schedule.annotations
    manifest = annotations["gradient_validation"]
    assert "student.backbone.lm_head.weight" in manifest
    # No distillation preset: neither the frozen teacher nor the distiller
    # projection participates in the captured step.
    assert not any(name.startswith("teacher.") or name.startswith("distiller.") for name in manifest)
    layouts = annotations["parameter_layouts"]
    trainable_bytes = sum(layouts[name]["storage_bytes"] for name in manifest)
    memory = annotations["memory_plan"]
    assert memory.optimizer_state_bytes == 2 * trainable_bytes + 4 * len(manifest)


def test_motvla_student300b_grouped_ep2_captures_grouped_exchange_geometry():
    """The student300b grouped preset builds with EP2 and keeps balanced exchanges."""
    from torchtitan_npu.models.motvla.model import get_config

    cfg = get_config("student300b")
    workload = simulate(
        SimulationConfig(
            config="motvla_student300b_grouped",
            seq_len=100,
            local_batch_size=1,
            world_size=4,
            data_parallel_shard_degree=4,
            expert_parallel_degree=2,
        )
    )
    validation = validate_workload(workload)
    assert validation["graph_acyclic"] and validation["peak_storage_unique"]
    nodes = [node for template in workload.step_templates.values() for node in template.nodes.values()]
    counts = Counter(node.annotations["raw_op_type"] for node in nodes)
    assert counts["aten._grouped_mm.default"] == cfg.layers * (3 + 6)
    proofs = [facts["a2a_proof"] for node in nodes if "a2a_proof" in (facts := node.attrs.get("collective_facts", {}))]
    assert proofs and all(proof["ordered_group"] == [0, 1] for proof in proofs)
    annotations = workload.iteration.schedule.annotations
    assert "student.backbone.layers.0.ffn.grouped.experts.gate" in annotations["gradient_validation"]
