"""Qwen3.5 activation and optimizer offload regression on its capture path."""

from collections import Counter

from torchtitan_simulator.config import SimulationConfig
from torchtitan_simulator.runner import simulate
from torchtitan_simulator.validation import validate_workload


def _capture(**kwargs):
    workload = simulate(SimulationConfig(config="qwen3_5_debugmodel", seq_len=16, **kwargs))
    validation = validate_workload(workload)
    assert validation["graph_acyclic"] and validation["peak_storage_unique"]
    annotations = workload.iteration.schedule.annotations
    op_types = Counter(
        node.annotations["raw_op_type"]
        for template in workload.step_templates.values()
        for node in template.nodes.values()
    )
    return workload, annotations, op_types


def test_qwen3_5_offload_disabled_leaves_no_transfer_nodes():
    _, _, op_types = _capture(activation_checkpoint_mode="full")
    assert not [op_type for op_type in op_types if op_type.startswith("simulator.activation")]
    assert not [op_type for op_type in op_types if op_type.startswith("simulator.optimizer")]


def test_qwen3_5_activation_offload_inserts_transfers_and_reduces_peak():
    _base_workload, base_annotations, _base_op_types = _capture(activation_checkpoint_mode="full")
    _offload_workload, offload_annotations, offload_op_types = _capture(
        activation_checkpoint_mode="full",
        memory_offload_ac_saved_tensors=True,
    )
    assert offload_op_types["simulator.activation_d2h"] > 0
    assert offload_op_types["simulator.activation_h2d"] > 0
    base_memory = base_annotations["memory_plan"]
    offload_memory = offload_annotations["memory_plan"]
    assert len(offload_memory.activation_buffer_lifetimes) > 0
    assert offload_memory.steady_state_forward_peak_active_bytes < base_memory.steady_state_forward_peak_active_bytes
    assert offload_memory.steady_state_backward_peak_active_bytes < base_memory.steady_state_backward_peak_active_bytes


def test_qwen3_5_optimizer_offload_alone_reduces_only_optimizer_peak():
    _base_workload, base_annotations, _base_op_types = _capture()
    _offload_workload, offload_annotations, offload_op_types = _capture(
        memory_offload_optimizer_states=True,
    )
    assert offload_op_types["simulator.optimizer_h2d"] == 1
    assert offload_op_types["simulator.optimizer_d2h"] == 1
    assert not [op_type for op_type in offload_op_types if op_type.startswith("simulator.activation")]
    base_memory = base_annotations["memory_plan"]
    offload_memory = offload_annotations["memory_plan"]
    assert offload_memory.steady_state_optimizer_peak_active_bytes < base_memory.steady_state_optimizer_peak_active_bytes
