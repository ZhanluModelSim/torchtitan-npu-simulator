"""Opt-in production-geometry end-to-end tests for A8 ModelB and ModelC.

These cases deliberately run the real 100T layer geometries through the
simulator's native forward, loss, backward and workload-validation pipeline.
They are opt-in because a single case can take several minutes on a CPU-only
Docker environment and can consume several GiB of host memory.
"""

from __future__ import annotations

import os

import pytest
from torchtitan_simulator.config import SimulationConfig, prepare_config
from torchtitan_simulator.runner import simulate

pytestmark = pytest.mark.production


def _nodes(workload):
    raw = workload.captured_workload or workload
    return [node for template in raw.step_templates.values() for node in template.nodes.values()]


@pytest.mark.parametrize(
    ("model_name", "preset", "expected_layers", "family"),
    [
        ("ModelC", "etd100t_full", 96, "modelc_etd100t"),
        ("ModelB", "modelb_omni100t_dsa", 192, "modelb_omni_reuse"),
    ],
)
@pytest.mark.skipif(
    os.environ.get("A8_PRODUCTION_E2E") != "1",
    reason="set A8_PRODUCTION_E2E=1 to run production-geometry captures",
)
def test_a8_production_forward_backward_capture(model_name, preset, expected_layers, family):
    """Capture a full production geometry and validate both execution phases."""
    workload = simulate(SimulationConfig(config=preset, seq_len=8))
    annotations = workload.iteration.schedule.annotations
    validation = annotations["capture_validation"]
    nodes = _nodes(workload)
    phases = {node.annotations.get("phase") for node in nodes}

    assert validation["graph_acyclic"], f"{model_name} capture graph is cyclic"
    assert validation.get("peak_storage_unique", True)
    assert annotations["capture"]["mode"] == "post_warmup"
    assert annotations["model_configuration"]["num_layers"] == expected_layers
    assert annotations["static_features_check"]["status"] == "pass"
    assert annotations["static_features_check"]["family"] == family
    assert {"forward", "backward"} <= phases
    assert any(node.annotations.get("raw_op_type") == "aten.nll_loss_forward.default" for node in nodes)
    assert annotations["gradient_validation"]

    if preset == "etd100t_full":
        static = annotations["static_features_check"]
        checks = static["checks"]
        assert all(checks.values())
        assert static["engram_table_instances"] == 1
        assert all(static["engram_host_markers"])
        assert static["max_loops"] >= 1
        assert static["dsa_topks"]
        assert static["mod_capacities"]
    else:
        static = annotations["static_features_check"]
        assert static["source_recipe"] == "omni100t_dsa_host"
        assert static["host_engram"] is True
        assert annotations["quantization_configuration"]["enabled"] is False


def test_a8_modelb_production_mxfp8_configuration_is_selectable():
    """Keep the production ModelB FP8 path covered without duplicating capture cost."""
    prepared = prepare_config(
        SimulationConfig(
            config="modelb_omni100t_dsa",
            seq_len=8,
            enable_quantized_training=True,
            quantization_recipe="all_mxfp8",
        )
    )
    assert prepared.simulation.enable_quantized_training is True
    assert prepared.simulation.quantization_recipe == "all_mxfp8"
    assert prepared.trainer.model_spec.name == "omni100t"
    assert "simulator-native A8 MXFP8 parameter selection" in prepared.adaptations


def test_a8_rejects_unsupported_quantization_recipe():
    with pytest.raises(ValueError, match="only the all_mxfp8 recipe"):
        prepare_config(
            SimulationConfig(
                config="modelb_omni100t_dsa",
                seq_len=8,
                enable_quantized_training=True,
                quantization_recipe="W8A8_MXFP8",
            )
        )
