# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import pytest
import torch
from torchtitan_simulator.capture.dispatch_capture import OpDispatchCapture
from torchtitan_simulator.compat.cann_metadata import METADATA_OPERATORS, install_metadata_dispatch
from torchtitan_simulator.compat.patches import PatchScope
from torchtitan_simulator.compat.target import install_target_selection
from torchtitan_simulator.metadata import to_meta_metadata


def test_metadata_lift_preserves_views_and_repeated_identity_but_keeps_host_splits():
    @dataclass
    class Plan:
        indices: torch.Tensor
        alias: torch.Tensor
        repeated: torch.Tensor
        send_splits_tensor: torch.Tensor

    base = torch.arange(8)[1:].detach()
    view = base[1:4]
    splits = torch.tensor([2, 1])

    lifted = to_meta_metadata(Plan(base, view, view, splits))

    assert lifted.indices.device.type == lifted.alias.device.type == "meta"
    assert lifted.repeated is lifted.alias
    assert lifted.alias.untyped_storage()._cdata == lifted.indices.untyped_storage()._cdata
    assert lifted.alias.storage_offset() == 1
    assert lifted.send_splits_tensor is splits


# Vendor Meta exposes one of two opaque int32 buffer lengths across CANN builds.
_FORWARD_METADATA_SHAPES = ((1024,), (2048,))


@pytest.mark.parametrize("model,ratio", [("v4", 4), ("v4.1", 1), ("v4.1", 2)])
def test_native_builder_reads_cpu_document_frames_and_emits_meta_buffers(model, ratio):
    from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata
    from torchtitan_npu.models.deepseek_v4_1.model import DeepSeekV41Metadata
    from torchtitan_npu.override.deepseek_v4.asc_metadata import AicpuGeometry, AscV4Metadata
    from torchtitan_npu.override.deepseek_v4_1.sparse_attn.ascendc import AscV41Metadata

    # A packed row with document lengths 64 and 128, both divisible by every tested ratio.
    positions = torch.cat((torch.arange(64), torch.arange(128))).unsqueeze(0)
    geometry = AicpuGeometry(
        num_heads=8,
        head_dim=128,
        window_size=64,
        index_topk=512,
        index_num_heads=16,
        index_head_dim=64,
    )
    frame_type, backend = (
        (DeepSeekV4Metadata, AscV4Metadata) if model == "v4" else (DeepSeekV41Metadata, AscV41Metadata)
    )
    with PatchScope() as scope:
        install_target_selection(scope, "a5")
        install_metadata_dispatch(scope)
        source = frame_type.from_positions(positions, ratio)
        metadata = backend.build_aicpu_metadata(source, geometry=geometry)

    assert metadata.q is source.q
    assert metadata.q.cu_seqlens.device.type == "cpu"
    assert metadata.q.cu_seqlens.tolist() == [0, 64, 192]
    assert metadata.cmp_k is source.cmp_k
    assert metadata.cmp_k.cu_seqlens.tolist() == [0, 64 // ratio, 192 // ratio]
    aicpu = metadata.aicpu_metadata
    outputs = (
        (aicpu.sparse_attn.fwd, _FORWARD_METADATA_SHAPES),
        (aicpu.sparse_attn.bwd, ((1024,),)),
        (aicpu.lightning_indexer.fwd, _FORWARD_METADATA_SHAPES),
        (aicpu.lightning_indexer.bwd, ((64,),)),
    )
    for output, shapes in outputs:
        assert output.device.type == "meta"
        assert output.dtype == torch.int32
        assert output.shape in shapes


@pytest.mark.parametrize(
    "name,arguments,shapes",
    [
        ("lightning_indexer_metadata", (8, 1, 128, 512), _FORWARD_METADATA_SHAPES),
        ("sparse_flash_mla_metadata", (8, 1, 128), _FORWARD_METADATA_SHAPES),
        ("sparse_flash_mla_grad_metadata", (8, 1, 128), ((1024,),)),
        ("sparse_lightning_indexer_kl_loss_grad_metadata", (8, 1, 128), ((64,),)),
    ],
)
def test_cpu_metadata_dispatch_captures_native_dependency_and_restores_scope(name, arguments, shapes):
    import cann_ops_transformer  # noqa: F401  (register vendor operators and Meta kernels)

    operator = getattr(torch.ops.cann_ops_transformer, name).default
    original_kernel = torch._C._dispatch_dump(operator._schema.name)
    offsets = torch.tensor([0, 128], dtype=torch.int32)
    capture = OpDispatchCapture()
    with PatchScope() as scope:
        install_metadata_dispatch(scope)
        with capture:
            result = operator(*arguments, cu_seqlens_q=offsets)
            result.clone()

    nodes = capture.build_nodes()
    (producer,) = [node for node in nodes.values() if node.annotations["raw_op_type"] == str(operator)]
    (consumer,) = [node for node in nodes.values() if node.annotations["raw_op_type"] == "aten.clone.default"]
    assert producer.attrs["num_heads_q"] == 8
    assert producer.attrs["head_dim"] == 128
    assert producer.op_id in consumer.predecessors
    assert consumer.op_id in producer.successors
    assert result.shape in shapes and result.dtype == torch.int32 and result.device.type == "meta"
    assert offsets.tolist() == [0, 128]
    assert torch._C._dispatch_dump(operator._schema.name) == original_kernel


def test_vendor_metadata_dispatch_restores_registrations_after_exception():
    import cann_ops_transformer  # noqa: F401  (register vendor operators and Meta kernels)

    qualified_names = [f"cann_ops_transformer::{name}" for name in METADATA_OPERATORS]
    kernels = [torch._C._dispatch_dump(name) for name in qualified_names]
    with pytest.raises(RuntimeError, match="abort capture"), PatchScope() as scope:
        install_metadata_dispatch(scope)
        raise RuntimeError("abort capture")
    assert [torch._C._dispatch_dump(name) for name in qualified_names] == kernels


def test_healthy_vendor_metadata_meta_kernel_is_reused_without_override():
    import cann_ops_transformer  # noqa: F401  (register vendor operators and Meta kernels)

    name = "lightning_indexer_metadata"
    qualified_name = f"cann_ops_transformer::{name}"
    library = torch.library.Library("cann_ops_transformer", "IMPL", "Meta")
    used_heads = []

    def healthy_meta(num_heads_q, *args, **kwargs):
        used_heads.append(num_heads_q)
        return torch.empty(1024, dtype=torch.int32, device="meta")

    library.impl(name, healthy_meta)
    try:
        before = torch._C._dispatch_dump(qualified_name)
        with PatchScope() as scope:
            install_metadata_dispatch(scope)
            # The CPU entry changes the dispatch table, but the Meta entry is the vendor registration.
            current = torch._C._dispatch_dump(qualified_name)
            assert [line for line in current.splitlines() if line.startswith("Meta")] == [
                line for line in before.splitlines() if line.startswith("Meta")
            ]
            used_heads.clear()
            result = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
                8, 1, 128, 512, cu_seqlens_q=torch.tensor([0, 128], dtype=torch.int32)
            )
            assert result.device.type == "meta"
            assert used_heads == [8]
        assert torch._C._dispatch_dump(qualified_name) == before
    finally:
        library._destroy()


@pytest.mark.parametrize("config", ["deepseek_v4_smoketest", "deepseek_v4_1_debugmodel_text"])
def test_model_capture_binds_eager_metadata_to_forward_recompute_and_backward(config):
    from torchtitan_simulator.config import SimulationConfig
    from torchtitan_simulator.runner import simulate

    workload = simulate(
        SimulationConfig(
            config=config,
            seq_len=128,
            mixed_precision_param="bfloat16",
            target_npu_device_type="a5",
            activation_checkpoint_mode="full",
        )
    )
    consumers = {
        "lightning_indexer": (_FORWARD_METADATA_SHAPES, {False, True}),
        "sparse_flash_mla": (_FORWARD_METADATA_SHAPES, {False, True}),
        "sparse_flash_mla_grad": (((1024,),), {False}),
        "sparse_lightning_indexer_kl_loss_grad": (((64,),), {False}),
    }
    nodes = [node for template in workload.step_templates.values() for node in template.nodes.values()]
    raw_ops = {node.annotations["raw_op_type"] for node in nodes}
    assert raw_ops.isdisjoint(f"cann_ops_transformer.{name}.default" for name in METADATA_OPERATORS)
    for name, (shapes, recompute) in consumers.items():
        reads = [node for node in nodes if node.annotations["raw_op_type"] == f"cann_ops_transformer.{name}.default"]
        assert {node.annotations["is_recompute"] for node in reads} == recompute
        for node in reads:
            index = dict(node.attrs["input_tensor_bindings"])["metadata"]
            assert isinstance(index, int)
            buffer = node.inputs[index]
            assert buffer.device == "meta" and buffer.dtype == "int32"
            assert buffer.shape in shapes
