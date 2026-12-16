# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import pytest
import torch
from torchtitan_simulator.capture.dispatch_capture import OpDispatchCapture
from torchtitan_simulator.config import SimulationConfig, prepare_config
from torchtitan_simulator.metadata import to_meta_metadata
from torchtitan_simulator.runtime import meta_runtime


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


def test_selected_li_metadata_uses_vendor_shape_without_device_initialization():
    prepared = prepare_config(SimulationConfig())
    from torchtitan_npu.override.deepseek_v4.sparse_attn import ascendc

    original = ascendc.lightning_indexer_metadata
    cu_q = torch.tensor([0, 128], dtype=torch.int32)
    cu_k = torch.tensor([0, 32], dtype=torch.int32)

    with meta_runtime() as runtime:
        runtime.configure_model(prepared)
        metadata = ascendc.lightning_indexer_metadata(
            8,
            1,
            128,
            512,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            cmp_residual_k=torch.tensor([0], dtype=torch.int32),
            layout_q="TND",
            layout_k="TND",
            mask_mode=3,
            cmp_ratio=4,
        )

    assert metadata.device.type == "meta"
    assert metadata.shape in _FORWARD_METADATA_SHAPES and metadata.dtype == torch.int32
    assert torch.equal(cu_q, torch.tensor([0, 128], dtype=torch.int32))
    assert ascendc.lightning_indexer_metadata is original


@pytest.mark.parametrize(
    "name,shapes",
    [
        ("lightning_indexer_metadata", _FORWARD_METADATA_SHAPES),
        ("sparse_flash_mla_metadata", _FORWARD_METADATA_SHAPES),
        ("sparse_flash_mla_grad_metadata", ((1024,),)),
        ("sparse_lightning_indexer_kl_loss_grad_metadata", ((64,),)),
    ],
)
def test_vendor_metadata_dispatch_preserves_consumer_dependency_and_restores_scope(name, shapes):
    prepared = prepare_config(SimulationConfig())
    from torchtitan_npu.override.deepseek_v4.sparse_attn import ascendc

    original = getattr(ascendc, name)
    original_empty = torch.empty
    original_kernel = torch._C._dispatch_dump(f"cann_ops_transformer::{name}")
    for _ in range(2):
        capture = OpDispatchCapture()
        with meta_runtime() as runtime:
            runtime.configure_model(prepared)
            with capture:
                arguments = [8, 1, 128, 512] if name == "lightning_indexer_metadata" else [8, 1, 128]
                result = getattr(ascendc, name)(
                    *arguments, cu_seqlens_q=torch.empty(2, device="meta", dtype=torch.int32)
                )
                result.view(-1).clone()
        nodes = capture.build_nodes()
        native = next(
            node for node in nodes.values() if node.annotations["raw_op_type"] == f"cann_ops_transformer.{name}.default"
        )
        assert result.shape in shapes and result.dtype == torch.int32 and result.device.type == "meta"
        assert native.successors
        assert all(native.op_id in nodes[key].predecessors for key in native.successors)
        assert getattr(ascendc, name) is original
        assert torch.empty is original_empty
        assert torch._C._dispatch_dump(f"cann_ops_transformer::{name}") == original_kernel


def test_vendor_metadata_meta_registration_is_restored_after_exception():
    prepared = prepare_config(SimulationConfig())
    from torchtitan_npu.override.deepseek_v4.sparse_attn import ascendc

    original = ascendc.lightning_indexer_metadata
    kernel = torch._C._dispatch_dump("cann_ops_transformer::lightning_indexer_metadata")
    with pytest.raises(RuntimeError, match="abort capture"), meta_runtime() as runtime:
        runtime.configure_model(prepared)
        raise RuntimeError("abort capture")
    assert ascendc.lightning_indexer_metadata is original
    assert torch._C._dispatch_dump("cann_ops_transformer::lightning_indexer_metadata") == kernel


def test_healthy_vendor_metadata_meta_kernel_is_not_overridden():
    prepared = prepare_config(SimulationConfig())
    from torchtitan_npu.override.deepseek_v4.sparse_attn import ascendc

    library = torch.library.Library("cann_ops_transformer", "IMPL", "Meta")
    library.impl(
        "lightning_indexer_metadata", lambda *args, **kwargs: torch.empty(1024, device="meta", dtype=torch.int32)
    )
    try:
        kernel = torch._C._dispatch_dump("cann_ops_transformer::lightning_indexer_metadata")
        with meta_runtime() as runtime:
            runtime.configure_model(prepared)
            assert torch._C._dispatch_dump("cann_ops_transformer::lightning_indexer_metadata") == kernel
            result = ascendc.lightning_indexer_metadata(
                8, 1, 128, 512, cu_seqlens_q=torch.empty(2, device="meta", dtype=torch.int32)
            )
            assert result.shape == (1024,)
        assert torch._C._dispatch_dump("cann_ops_transformer::lightning_indexer_metadata") == kernel
    finally:
        library._destroy()


@pytest.mark.parametrize("call_style", ["positional", "keyword"])
@pytest.mark.parametrize(
    "name,key_heads,shapes",
    [
        ("lightning_indexer_metadata", "num_heads_k", _FORWARD_METADATA_SHAPES),
        ("sparse_flash_mla_metadata", "num_heads_kv", _FORWARD_METADATA_SHAPES),
        ("sparse_flash_mla_grad_metadata", "num_heads_kv", ((1024,),)),
        ("sparse_lightning_indexer_kl_loss_grad_metadata", "num_heads_k", ((64,),)),
    ],
)
def test_opaque_vendor_metadata_wrapper_uses_schema_and_keeps_native_dependencies(
    monkeypatch, name, key_heads, shapes, call_style
):
    prepared = prepare_config(SimulationConfig())
    from torchtitan_npu.override.deepseek_v4.sparse_attn import ascendc

    def opaque(*args, **kwargs):
        raise AssertionError("Metadata adaptation must dispatch the native operator")

    monkeypatch.setattr(ascendc, name, opaque)
    cpu_offsets = torch.tensor([0, 128], dtype=torch.int32)
    arguments = {"num_heads_q": 8, key_heads: 1, "head_dim": 128}
    if name == "lightning_indexer_metadata":
        arguments["topk"] = 512
    positional = list(arguments.values()) if call_style == "positional" else []
    keywords = {} if call_style == "positional" else arguments
    capture = OpDispatchCapture()
    with meta_runtime() as runtime:
        runtime.configure_model(prepared)
        with capture:
            result = getattr(ascendc, name)(*positional, **keywords, cu_seqlens_q=cpu_offsets)
            result.clone()
    nodes = capture.build_nodes()
    native = [
        node for node in nodes.values() if node.annotations["raw_op_type"] == f"cann_ops_transformer.{name}.default"
    ]
    assert len(native) == 1
    assert native[0].attrs["num_heads_q"] == 8
    assert native[0].attrs["head_dim"] == 128
    assert native[0].successors
    assert all(native[0].op_id in nodes[key].predecessors for key in native[0].successors)
    assert result.shape in shapes and result.dtype == torch.int32 and result.device.type == "meta"
    assert cpu_offsets.device.type == "cpu" and cpu_offsets.tolist() == [0, 128]
    assert getattr(ascendc, name) is opaque


@pytest.mark.parametrize(
    "invalid_call", ["unknown_keyword", "duplicate_argument", "missing_argument", "extra_positional"]
)
def test_opaque_vendor_metadata_wrapper_rejects_invalid_schema_arguments(monkeypatch, invalid_call):
    prepared = prepare_config(SimulationConfig())
    from torchtitan_npu.override.deepseek_v4.sparse_attn import ascendc

    def opaque(*args, **kwargs):
        raise AssertionError("Invalid metadata arguments must not execute the wrapper")

    monkeypatch.setattr(ascendc, "lightning_indexer_metadata", opaque)
    arguments = [8, 1, 128, 512]
    keywords = {"cu_seqlens_q": torch.tensor([0, 128], dtype=torch.int32)}
    if invalid_call == "unknown_keyword":
        keywords["unsupported_option"] = 1
    elif invalid_call == "duplicate_argument":
        keywords["num_heads_q"] = 8
    elif invalid_call == "missing_argument":
        arguments = arguments[:3]
    else:
        arguments.append(None)
    with meta_runtime() as runtime:
        runtime.configure_model(prepared)
        with pytest.raises(TypeError):
            ascendc.lightning_indexer_metadata(*arguments, **keywords)
    assert ascendc.lightning_indexer_metadata is opaque


def test_native_smoke_with_opaque_metadata_wrappers_keeps_gradients_and_memory(monkeypatch):
    from torchtitan_simulator.compat.cann_metadata import METADATA_OPERATORS
    from torchtitan_simulator.runner import simulate

    from torchtitan_npu.override.deepseek_v4.sparse_attn import ascendc

    options = SimulationConfig(seq_len=128, local_batch_size=1)
    reference = simulate(options).iteration.schedule.annotations

    def opaque(*args, **kwargs):
        raise AssertionError("Native model metadata must use the dispatcher")

    for name in METADATA_OPERATORS:
        monkeypatch.setattr(ascendc, name, opaque)
    workload = simulate(options)
    actual = workload.iteration.schedule.annotations
    assert actual["gradient_validation"] == reference["gradient_validation"]
    assert len(actual["gradient_validation"]) == 112
    assert actual["capture_validation"]["saved_slots"] == reference["capture_validation"]["saved_slots"]
    assert actual["memory_plan"].peak_active_bytes == reference["memory_plan"].peak_active_bytes
    assert actual["memory_plan"].persistent_param_bytes == reference["memory_plan"].persistent_param_bytes
    assert actual["capture_validation"]["graph_acyclic"]
    assert actual["capture_validation"]["peak_storage_unique"]
    assert all(getattr(ascendc, name) is opaque for name in METADATA_OPERATORS)


def test_dsv4_carry_bounds_meta_bridge_preserves_multidoc_shape_and_restores_scope():
    from torchtitan_simulator.compat.deepseek_v4 import (
        install_deepseek_v4_input_adapter,
        install_deepseek_v4_meta_support,
    )
    from torchtitan_simulator.compat.patches import PatchScope

    from torchtitan_npu.models.deepseek_v4.cp_compressor import CarryExchange
    from torchtitan_npu.models.deepseek_v4.metadata import KernelFrame
    from torchtitan_npu.models.deepseek_v4.model import DeepSeekV4Model

    original_bounds = CarryExchange._bounds
    had_build_masks = hasattr(DeepSeekV4Model, "build_attention_masks")
    carry = CarryExchange(CarryExchange.Config(ratio=4))
    frame = to_meta_metadata(
        KernelFrame(
            cu_seqlens=torch.tensor([0, 64, 160, 256], dtype=torch.int32),
            seqused=torch.tensor([64, 96, 96], dtype=torch.int32),
        )
    )
    with pytest.raises(RuntimeError, match="abort"), PatchScope() as scope:
        install_deepseek_v4_input_adapter(scope)
        install_deepseek_v4_meta_support(scope)
        assert hasattr(DeepSeekV4Model, "build_attention_masks")
        bounds = carry._bounds(frame.cu_seqlens, first=124, width=132)
        assert bounds.device.type == "meta" and bounds.dtype == torch.int32
        assert bounds.shape == (3,)
        assert bounds._sim_host_attention_values == (0, 36, 132)
        with pytest.raises(RuntimeError, match="host cu_seqlens"):
            carry._bounds(torch.empty(3, dtype=torch.int32, device="meta"), first=0, width=128)
        raise RuntimeError("abort")
    assert CarryExchange._bounds is original_bounds
    assert hasattr(DeepSeekV4Model, "build_attention_masks") is had_build_masks
