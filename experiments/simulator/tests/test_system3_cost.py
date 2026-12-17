"""Cost annotation of the system3 workload: library routing plus fallback gaps.

This workspace's simulator carried no cost layer before system3; the module
mirrors the qwen3.5 workspace's ``torchtitan_simulator.cost``.  These tests
pin the system3 multimodal workload's coverage: routed families (matmul/bmm,
grouped GEMM, convolution through operator-performance-models), the declared
equivalent-op fallbacks, and the residual ``cost_unknown`` population (view/
stream/profiler control nodes carry no arithmetic and stay unknown, matching
the established workspace convention).

Coverage boundary (PR #24 review): the encoder FA backward nodes stay
``cost_unknown`` until the operator-performance-models family contract
accepts the native BSND softmax stats layout, so the workload's cost report
does NOT claim full attention-backward cost coverage.
"""

from collections import Counter
from math import prod

import pytest

from torchtitan_simulator.config import SimulationConfig
from torchtitan_simulator.cost.hardware import npu_910b3
from torchtitan_simulator.cost.op_cost_model import annotate_workload_costs
from torchtitan_simulator.runner import simulate

_VIEW_CANONICAL = {"view", "transpose", "metadata_view", "stream_wait"}


@pytest.fixture(scope="module")
def _annotated_nodes() -> list:
    workload = simulate(SimulationConfig(config="system3_debugmodel_multimodal", seq_len=32))
    annotate_workload_costs(workload, npu_910b3())
    return [n for template in workload.step_templates.values() for n in template.nodes.values()]


def test_system3_convolution_routes_through_the_library(_annotated_nodes) -> None:
    conv_nodes = [n for n in _annotated_nodes if n.annotations.get("raw_op_type", "").startswith("aten.convolution")]
    assert len(conv_nodes) == 8  # 4 forward stems + 4 backward
    for node in conv_nodes:
        assert "cost_unknown" not in node.annotations
        assert node.annotations.get("flops", 0) > 0
        assert node.annotations.get("memory_traffic_bytes", 0) > 0
        assert node.annotations.get("duration_us", 0) > 0
    forward = [n for n in conv_nodes if n.annotations["raw_op_type"] == "aten.convolution.default"]
    # image stem conv2d: 2 * 1*64*8*8 * (3*8*8) MACs -> 1,572,864 forward FLOPs
    image = next(n for n in forward if tuple(n.inputs[0].shape) == (1, 3, 64, 64))
    assert image.annotations["flops"] == 2 * 64 * 64 * 192


def test_system3_routed_families_are_annotated(_annotated_nodes) -> None:
    nodes = _annotated_nodes
    annotated_by_canonical = Counter(n.op_type for n in nodes if "cost_unknown" not in n.annotations)
    total_by_canonical = Counter(n.op_type for n in nodes)
    # Library-routed cube families
    assert annotated_by_canonical["matmul"] > 0
    assert annotated_by_canonical["bmm"] > 0
    assert annotated_by_canonical["grouped_mm"] == total_by_canonical["grouped_mm"] > 0
    # Every gelu canonical node got a handler (system3 encoders use gelu)
    assert annotated_by_canonical["gelu"] == total_by_canonical["gelu"] > 0


def test_system3_residual_unknowns_are_control_or_view_nodes(_annotated_nodes) -> None:
    nodes = _annotated_nodes
    transfers = [n for n in nodes if n.annotations.get("raw_op_type") == "simulator.engram_h2d.default"]
    assert len(transfers) == 6
    for node in transfers:
        assert node.attrs["target_device"] == "meta" and node.predecessors
        (source,) = node.inputs
        (output,) = node.outputs
        assert source.device == "cpu" and output.device == "meta"
        assert source.dtype == output.dtype == "float32"
        assert source.shape == output.shape == (302, 16)
        assert prod(source.shape) * 4 == 19328
    views = [n for n in nodes if n.annotations.get("raw_op_type") == "aten.as_strided.default"]
    assert all(n.inputs and n.outputs and n.inputs[0].device == n.outputs[0].device for n in views)
    verified_ops = {"simulator.engram_h2d.default", "aten.as_strided.default"}
    unknown_raw = Counter(
        n.annotations.get("raw_op_type", "?")
        for n in nodes
        if "cost_unknown" in n.annotations and n.annotations.get("raw_op_type") not in verified_ops
    )
    # Profiler markers and stream waits are capture/control noise; the rest
    # are view/metadata rewrites with no arithmetic. The Engram host-table
    # scratch (``aten.empty.memory_format``) is an allocation with no
    # arithmetic and joins the same convention. All of them stay unknown on
    # the same convention as the qwen3.5 workspace; everything else (the
    # eager system3 math) is annotated.
    assert set(unknown_raw) == {
        # view / metadata rewrites (no arithmetic)
        "aten._unsafe_view.default",
        "aten.alias.default",
        "aten.detach.default",
        "aten.empty.memory_format",
        "aten.expand.default",
        "aten.new_empty_strided.default",
        "aten.permute.default",
        "aten.select.int",
        "aten.slice.Tensor",
        "aten.squeeze.dim",
        "aten.t.default",
        "aten.transpose.int",
        "aten.unsqueeze.default",
        "aten.view.default",
        # capture / control noise
        "profiler._record_function_enter_new.default",
        "profiler._record_function_exit._RecordFunction",
        "simulator.stream_wait",
        # Host sparse clip coefficient bookkeeping (PR #24 review): the
        # production wrapper reduces the per-table row squares into 4-byte
        # scalars before combining them with the dense norm; the precise
        # elementwise family rejects scalar adds without captured values and
        # no declared fallback claims ``aten.add``.
        # Declared host-side SparseAdam boundary (PR #24 review): the update
        # math is host work behind the dense gradient exemption; its cost
        # modeling belongs to the operator-performance-models package.
        "virt.sparse_adam_update.default",
    }


def test_system3_fallback_families_cover_the_eager_math(_annotated_nodes) -> None:
    nodes = _annotated_nodes
    fallback_families = (
        "aten.mul.Tensor",
        "aten.add.Tensor",
        "aten.select_backward.default",
        "aten.sum.dim_IntList",
        "aten.embedding.default",
        "aten.topk.default",
        "aten.sigmoid.default",
    )
    for raw in fallback_families:
        members = [n for n in nodes if n.annotations.get("raw_op_type") == raw]
        assert members, f"{raw} absent from capture"
        if raw == "aten.add.Tensor":
            # The host sparse clip coefficient bookkeeping joins the
            # residual-unknown convention (scalar 0-dim adds the precise
            # elementwise family rejects); every other add stays routed.
            members = [
                n
                for n in members
                if not (n.annotations.get("phase") == "optimizer" and n.outputs and tuple(n.outputs[0].shape) == ())
            ]
        assert all("cost_unknown" not in n.annotations for n in members), f"{raw} not annotated"
    # The declared multi-output generalization (values + index streams, split
    # chunks) routes the sort/split spellings the single-output contract used
    # to reject; the GDN2 chunked fusion absorbed the eager constant_pad_nd /
    # masked_fill_ branches, so they no longer appear in the capture.
    for raw in ("aten.sort.stable", "aten.split.Tensor"):
        members = [n for n in nodes if n.annotations.get("raw_op_type") == raw]
        assert members, f"{raw} absent from capture"
        assert all("cost_unknown" not in n.annotations for n in members), f"{raw} not annotated"
    fused = ("aten.constant_pad_nd.default", "aten.masked_fill_.Scalar")
    assert not [n for n in nodes if n.annotations.get("raw_op_type") in fused]
    # The Engram rows H2D transfers are visible device traffic and carry a
    # byte-based cost through the explicit EngramH2d family (not an unknown).
    table_transfers = [
        n
        for n in nodes
        if n.annotations.get("raw_op_type") == "simulator.engram_h2d.default"
        and n.annotations.get("module_path", "").endswith("engram.hash_tables.0")
    ]
    assert len(table_transfers) == 6
    for node in table_transfers:
        assert "cost_unknown" not in node.annotations
        assert node.annotations.get("memory_traffic_bytes", 0) > 0
            # The roofline profile records visible traffic only; platform host
            # transfer adds the link duration after selecting its topology.
