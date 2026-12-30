# ruff: noqa: I001
"""ETD100T A8 reference structural and capture checks."""

import pytest
try:
    import torch_npu  # noqa: F401
except ImportError:
    pytest.skip("torch_npu is unavailable", allow_module_level=True)
from torchtitan_simulator.config import SimulationConfig, build_meta_model, prepare_config
from torchtitan_simulator.runner import simulate

from torchtitan_npu.models.etd100t.config_registry import DEBUG_GEOMETRY, Geometry, estimate_parameters


def test_debug_geometry_has_etd_layout_and_shared_engram():
    model = build_meta_model(prepare_config(SimulationConfig(config="etd100t_debugmodel", seq_len=8)))
    assert len(model.layers) == 8
    assert model.config.think_start == 2
    assert model.config.think_end == 6
    attention_kinds = [getattr(layer, "block", layer).attention_kind for layer in model.layers]
    assert attention_kinds == ["kda", "kda", "kda", "dsa", "kda", "kda", "kda", "dsa"]
    assert getattr(model.layers[2], "block", model.layers[2]).engram is not None
    assert getattr(model.layers[3], "block", model.layers[3]).engram is None
    tables = {
        id(getattr(layer, "block", layer).engram.table)
        for layer in model.layers
        if getattr(layer, "block", layer).engram is not None
    }
    assert len(tables) == 1


def test_etd100t_full_geometry_parameters_match_a8_scale():
    report = estimate_parameters(Geometry())
    assert report["static_parameters"] > 55_000_000_000_000
    assert report["loop_2_equivalent"] > 100_000_000_000_000
    assert report["loop_3_equivalent"] > report["loop_2_equivalent"]


def test_etd100t_debugmodel_capture_preserves_think_loop_and_mod():
    workload = simulate(SimulationConfig(config="etd100t_debugmodel", seq_len=8))
    annotations = workload.iteration.schedule.annotations
    assert annotations["capture_validation"]["graph_acyclic"]
    assert annotations["model_configuration"]["num_layers"] == 8
    forward = [
        node
        for template in workload.step_templates.values()
        for node in template.nodes.values()
        if node.annotations["phase"] == "forward"
    ]
    # The shared table trains through the sparse-gradient protocol: its
    # dense gradient is exempted and the layer projections stay in the
    # dense manifest.
    assert any(".block.engram.table.weight" in name for name in annotations["dense_gradient_exemptions"])
    assert any(".block.engram.gate" in name for name in annotations["gradient_validation"])
    assert any(node.annotations.get("module_path", "").startswith("layers.") for node in forward)


def test_etd100t_rejects_mtp_and_multi_rank():
    with pytest.raises(ValueError, match="no separate MTP"):
        prepare_config(SimulationConfig(config="etd100t_debugmodel", num_mtp_modules=1))
    with pytest.raises(ValueError, match="requires EP"):
        simulate(SimulationConfig(config="etd100t_debugmodel", world_size=2))
    with pytest.raises(ValueError, match="requires TP=PP=CP=1"):
        simulate(
            SimulationConfig(
                config="etd100t_debugmodel",
                world_size=2,
                data_parallel_shard_degree=1,
                tensor_parallel_degree=2,
                expert_parallel_degree=2,
            )
        )


def test_debug_geometry_is_not_a_ordinary_dense_transformer():
    assert DEBUG_GEOMETRY.dsa_heads != DEBUG_GEOMETRY.heads
    assert DEBUG_GEOMETRY.top_k < DEBUG_GEOMETRY.num_experts
    assert DEBUG_GEOMETRY.engram_layers[0] < DEBUG_GEOMETRY.think_layers


def test_chunk_rule_differentiates_only_the_six_continuous_inputs():
    import torch
    from torchtitan_simulator.compat.etd import gdr_chunk_delta

    with torch.device("meta"):
        vectors = [torch.empty(1, 8, 2, 4, requires_grad=True) for _ in range(4)]
        gates = [torch.empty(1, 8, 2, requires_grad=True) for _ in range(2)]
        mask = torch.ones(1, 8, requires_grad=True)
        output = gdr_chunk_delta(*vectors, *gates, mask, -5.0)
        output.sum().backward()
    assert mask.grad is None
    assert all(t.grad is not None for t in vectors + gates)
