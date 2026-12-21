# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import sys
from collections import Counter
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def make_dispatcher(monkeypatch):
    monkeypatch.setitem(sys.modules, "cann_ops_nn", ModuleType("cann_ops_nn"))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[5] / "experiments" / "torchao-npu"))
    pytest.importorskip("torchao_npu")
    cann = sys.modules["cann_ops_transformer"]
    monkeypatch.setattr(cann, "ElasticBuffer", object, raising=False)

    from torchtitan_npu.extensions.adaptor.torchao.moonep_token_dispatcher import get_mxfp8_moonep_dispatcher_cls
    from torchtitan_npu.override.common.token_dispatcher import AscMoonEPTokenDispatcher

    def build(*, quantized_tokens=False):
        fields = dict(num_experts=2, top_k=2, hidden_dim=64, expert_hidden_dim=32, num_max_tokens_per_rank=1)
        cls = AscMoonEPTokenDispatcher
        if quantized_tokens:
            cls = get_mxfp8_moonep_dispatcher_cls(cls)
            fields["mxfp8_quant_params"] = (32, "rint", 1, 0.0)
        return cls.Config(**fields).build()

    return build


@pytest.fixture
def block_quantizer(monkeypatch):
    import torch_npu

    def block(tensor, *, dst_type, scale_alg, dst_type_max):
        assert scale_alg == 0
        num_experts, output_dim, input_dim = tensor.shape
        tile_scales = (
            torch.arange(num_experts * (output_dim // 32) * (input_dim // 32), dtype=torch.uint8).reshape(
                num_experts, output_dim // 32, input_dim // 32
            )
            + 125
        )
        forward_scale = tile_scales.repeat_interleave(32, dim=1).reshape(num_experts, output_dim, input_dim // 64, 2)
        backward_scale = (
            tile_scales.repeat_interleave(32, dim=2)
            .reshape(num_experts, output_dim // 64, 2, input_dim)
            .transpose(-2, -1)
        )
        return tensor.to(torch.float8_e4m3fn), forward_scale, backward_scale.contiguous()

    monkeypatch.setattr(torch_npu, "npu_dynamic_block_mx_quant", block)


def _block_weight(weight):
    from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig
    from torchao_npu.wrapper_tensors.block_mx_wrapper_tensor import BlockMXTrainingWeightWrapperTensor

    return BlockMXTrainingWeightWrapperTensor(weight, BlockMXQuantizeConfig(), MXQuantizeConfig())


def _plan_handle(cu_seqlens, experts_to_copy, vtopk):
    from torchtitan_npu.ops.ascendc import moonep

    return moonep.MoonEPPlanHandle(SimpleNamespace(cu_seqlens=cu_seqlens, experts_to_copy=experts_to_copy, vtopk=vtopk))


@pytest.mark.parametrize(
    ("master_dtype", "compiled"),
    [(torch.float32, False), (torch.bfloat16, True)],
    ids=["mxfp8-tokens-fp32-master", "mxfp8-tokens-bf16-master-aot"],
)
def test_prefetch_restores_block_weights_and_reduces_bf16_gradients(
    make_dispatcher, block_quantizer, master_dtype, compiled
):
    from torchao.prototype.moe_training.utils import unwrap_weight
    from torchao_npu.quantized_tensors.mx_tensor import _mxfp8_dequantize_tensor

    from torchtitan_npu.ops.ascendc import moonep

    cu = torch.tensor([1, 2], dtype=torch.int32)
    copies = torch.tensor([[0], [1]], dtype=torch.int32)
    ids = torch.tensor([[0, 1]], dtype=torch.int32)
    out_dim, in_dim = 64, 128
    shapes = [(1, out_dim, in_dim), (1, out_dim, in_dim), (1, in_dim, out_dim)]
    masters = tuple(
        _block_weight(torch.full(shape, i, dtype=master_dtype, requires_grad=True)) for i, shape in enumerate(shapes, 1)
    )
    dispatcher = make_dispatcher(quantized_tokens=True)
    windows = []

    def prefetch_weight(*, plan, **payloads):
        assert plan.cu_seqlens is cu and plan.experts_to_copy is copies and plan.vtopk is ids
        weights, scales = [], []
        for group in ("gate", "up", "down"):
            weight = payloads[f"local_{group}_weight"]
            scale = payloads[f"local_{group}_scales"]
            assert weight.dtype == torch.float8_e4m3fn and scale.dtype == torch.float8_e8m0fnu
            assert scale.shape[0] == 1 and scale.shape[1] % 32 == 0
            weights.append(weight.flatten(1).repeat(2, 1))
            scales.append(scale.flatten(1).repeat(2, 1))
        windows.extend([*weights, *scales])
        return weights, scales

    def reduce_grad(*, plan, local_gate_grad, local_up_grad, local_down_grad):
        assert plan.cu_seqlens is cu and plan.experts_to_copy is copies and plan.vtopk is ids
        for grad in (local_gate_grad, local_up_grad, local_down_grad):
            assert grad.dtype == torch.bfloat16 and grad.is_contiguous()
        torch.testing.assert_close(local_down_grad, torch.zeros(2, *shapes[2][1:], dtype=torch.bfloat16))
        # The remote expert contributes a down gradient even though this rank never used its down weights.
        return local_gate_grad.sum(0), local_up_grad.sum(0), torch.full_like(local_down_grad[0], 7)

    buffer = SimpleNamespace(prefetch_weight=prefetch_weight, reduce_grad=reduce_grad)
    dispatcher._moonep_buffer = moonep.MoonEPBufferHandle(buffer)

    class ReadQData(torch.autograd.Function):
        # Model the BF16 gradient that grouped_mm returns for its transposed MX weight.
        @staticmethod
        def forward(ctx, weight):
            return weight.to_mx_tensor(-2).qdata.bfloat16()

        @staticmethod
        def backward(ctx, grad):
            return grad

    plan_handle = _plan_handle(cu, copies, ids)

    def prefetch_and_consume(masters, plan_handle):
        staged = dispatcher.prefetch_expert_weights(masters, plan_handle)
        snapshots = []
        for weight in staged:
            mx = unwrap_weight(weight)
            assert weight.dtype == torch.bfloat16
            snapshots.append((mx.qdata, mx.scale1, mx.scale2))
        operands = [ReadQData.apply(unwrap_weight(w.transpose(-2, -1))) for w in staged[:2]]
        return snapshots, operands

    with (
        torch.library._scoped_library("torchtitan_npu", "IMPL", "CPU") as library,
        torch.library._scoped_library("torchao_npu", "IMPL", "CPU") as quant_library,
    ):
        quant_library.impl(_mxfp8_dequantize_tensor._opoverload, _mxfp8_dequantize_tensor._init_fn)
        for op in (moonep.prefetch_weight_quantized, moonep.reduce_grad):
            library.impl(op._opoverload, op._init_fn)
        prefetch = prefetch_and_consume
        if compiled:
            prefetch = torch.compile(prefetch, backend="aot_eager", fullgraph=True)
        snapshots, operands = prefetch(masters, plan_handle)
        assert len(windows) == 6  # One prefetch returns three weight windows and three scale windows.
        for window in windows:
            window.view(torch.uint8).zero_()
        for index, (_, rows, cols) in enumerate(shapes):
            i = index + 1
            q1, s1, s2 = snapshots[index]
            torch.testing.assert_close(q1.float(), torch.full((2, rows, cols), float(i)))
            for row, col in ((0, 0), (32, 32), (rows - 1, cols - 1)):
                expected = 125 + (row // 32) * (cols // 32) + col // 32
                assert s1[:, row, col // 64, (col // 32) % 2].tolist() == [expected] * 2
                assert s2[:, row // 64, col, (row // 32) % 2].tolist() == [expected] * 2

        gate_grad = torch.arange(in_dim, dtype=torch.bfloat16).view(1, in_dim, 1)
        gate_grad = gate_grad.expand(2, in_dim, out_dim).contiguous()
        up_grad = torch.stack([torch.full_like(gate_grad[0], 2), torch.full_like(gate_grad[0], 3)])
        reduced = torch.autograd.grad(operands, masters, grad_outputs=(gate_grad, up_grad))

    torch.testing.assert_close(reduced[0], (2 * torch.arange(in_dim, dtype=master_dtype)).expand(shapes[0]))
    torch.testing.assert_close(reduced[1], torch.full(shapes[1], 5, dtype=master_dtype))
    torch.testing.assert_close(reduced[2], torch.full(shapes[2], 7, dtype=master_dtype))


def test_bf16_prefetch_preserves_weights_and_expert_recipe_under_compile(make_dispatcher):
    from torchao.prototype.moe_training.utils import unwrap_weight
    from torchao_npu.quantized_tensors.mx_tensor import _mxfp8_dequantize_tensor

    from torchtitan_npu.ops.ascendc import moonep

    # 1.0078125 is representable in BF16 and rounds to 1 in E4M3.
    data = torch.full((1, 4, 4), 1.0078125, dtype=torch.float32, requires_grad=True)
    masters = tuple(_block_weight(data + i) for i in range(3))
    dispatcher = make_dispatcher()
    meta = torch.ones(1, dtype=torch.int32)

    def prefetch_weight(*, plan, local_gate_weight, local_up_weight, local_down_weight):
        snapshots = []
        for weight, master in zip((local_gate_weight, local_up_weight, local_down_weight), masters, strict=True):
            assert type(weight) is torch.Tensor and weight.dtype == torch.bfloat16
            torch.testing.assert_close(weight, master.to_tensor().bfloat16())
            snapshots.append(weight.repeat(2, 1, 1))
        return snapshots, None

    def reduce_grad(*, plan, local_gate_grad, local_up_grad, local_down_grad):
        return tuple(grad.sum(0) for grad in (local_gate_grad, local_up_grad, local_down_grad))

    dispatcher._moonep_buffer = moonep.MoonEPBufferHandle(
        SimpleNamespace(prefetch_weight=prefetch_weight, reduce_grad=reduce_grad)
    )
    plan_handle = _plan_handle(meta, meta.reshape(1, 1), meta.reshape(1, 1))

    def prefetch_and_consume(weights, plan_handle):
        staged = dispatcher.prefetch_expert_weights(weights, plan_handle)
        return tuple(unwrap_weight(weight) for weight in staged)

    with (
        torch.library._scoped_library("torchtitan_npu", "IMPL", "CPU") as library,
        torch.library._scoped_library("torchao_npu", "IMPL", "CPU") as quant_library,
    ):
        quant_library.impl(_mxfp8_dequantize_tensor._opoverload, _mxfp8_dequantize_tensor._init_fn)
        for op in (moonep.prefetch_weight, moonep.reduce_grad):
            library.impl(op._opoverload, op._init_fn)
        args = (masters, plan_handle)
        staged = dispatcher.prefetch_expert_weights(*args)
        for weight, master in zip(staged, masters, strict=True):
            assert type(weight) is type(master)
            assert weight.weight_config == master.weight_config
            assert weight.activation_config == master.activation_config
        compiled = torch.compile(prefetch_and_consume, backend="aot_eager", fullgraph=True)
        result = compiled(*args)
        grads = torch.autograd.grad(result, masters, grad_outputs=tuple(torch.ones_like(w) for w in result))
        partial_result = compiled(*args)
        partial_grads = torch.autograd.grad(
            partial_result[0], masters, grad_outputs=torch.ones_like(partial_result[0]), allow_unused=True
        )
    for received, master, grad in zip(result, masters, grads, strict=True):
        torch.testing.assert_close(received, master.to_tensor().bfloat16().repeat(2, 1, 1))
        torch.testing.assert_close(grad, torch.full_like(data, 2))
    torch.testing.assert_close(partial_grads[0], torch.full_like(data, 2))
    torch.testing.assert_close(partial_grads[1], torch.zeros_like(data))
    torch.testing.assert_close(partial_grads[2], torch.zeros_like(data))


@pytest.mark.parametrize("source", ["local-qat", "fsdp-mxfp4", "fsdp-fp8"])
def test_block_prefetch_uses_native_qat_or_prequantized_weights(make_dispatcher, monkeypatch, source):
    import torch_npu
    from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig
    from torchao_npu.quantized_tensors.block_mx_tensor import BlockMXTensor
    from torchao_npu.quantized_tensors.mx_tensor import MXTensor
    from torchao_npu.wrapper_tensors.block_mx_wrapper_tensor import BlockMXTrainingWeightWrapperTensor

    # Distinct block bytes expose whether the receiver reconstructs scale2 from
    # the transmitted scale1 layout instead of receiving a second scale table.
    experts, rows, cols = 2, 96, 160
    codes = torch.arange(experts * rows * cols, dtype=torch.uint8).reshape(experts, rows, cols)
    codes = codes.view(torch.float8_e4m3fn)
    scales = torch.arange(experts * 6, dtype=torch.uint8).reshape(experts, 1, 3, 2)
    scales = scales.repeat(1, rows, 1, 1)
    dgrad = torch.zeros((experts, 2, cols, 2), dtype=torch.uint8)
    for expert in range(experts):
        for row_block in range(3):
            for col in range(cols):
                dgrad[expert, row_block // 2, col, row_block % 2] = scales[
                    expert, row_block * 32, col // 32 // 2, col // 32 % 2
                ]

    fp4 = MXQuantizeConfig(elem_dtype=torch.float4_e2m1fn_x2, dst_type_max=5.0)
    activation = MXQuantizeConfig()
    config = BlockMXQuantizeConfig(
        fsdp_prequantize=source.startswith("fsdp"),
        fsdp_prequantize_dtype="mxfp4" if source == "fsdp-mxfp4" else "fp8",
        mxfp4_fake_quantize_config=None if source == "fsdp-fp8" else fp4,
    )
    packed = torch.full((experts, rows, cols // 2), 0x57, dtype=torch.uint8)
    fp4_scale = torch.full_like(scales, 123)
    weight = torch.ones((experts, rows, cols), dtype=torch.bfloat16)
    if source == "fsdp-mxfp4":
        weight = MXTensor(packed.view(torch.float4_e2m1fn_x2), fp4_scale, torch.bfloat16, -1, fp4, pack_axis=-1)
    elif source == "fsdp-fp8":
        weight = BlockMXTensor(codes, scales, dgrad, torch.bfloat16, config)
    master = BlockMXTrainingWeightWrapperTensor(weight, config, activation)

    def fp4_quantize(tensor, *, axis, dst_type, block_size, round_mode, scale_alg, dst_type_max):
        assert source == "local-qat" and tensor.data_ptr() == weight.data_ptr()
        assert (axis, dst_type, block_size, round_mode, scale_alg, dst_type_max) == (
            -1,
            fp4.npu_elem_dtype,
            32,
            "rint",
            2,
            5.0,
        )
        return packed, fp4_scale

    def to_block(data, src_scales, *, dst_type, x_type):
        assert source != "fsdp-fp8"
        assert data.data_ptr() == packed.data_ptr() and src_scales.data_ptr() == fp4_scale.data_ptr()
        assert (dst_type, x_type) == (config.npu_elem_dtype, fp4.npu_elem_dtype)
        return codes, scales, dgrad

    def prefetch(*args):
        expected = scales.flatten(1)
        for transmitted in args[1:6:2]:
            torch.testing.assert_close(transmitted, expected)
        return tuple(component.repeat_interleave(2, dim=0) for component in args[:6])

    monkeypatch.setattr(torch_npu, "npu_dynamic_mx_quant", fp4_quantize)
    monkeypatch.setattr(torch.ops.cann_ops_nn, "mx_to_block_mx_quant", to_block, raising=False)
    monkeypatch.setattr(torch.ops.torchtitan_npu, "moonep_prefetch_weight_quantized", prefetch)
    dispatcher = make_dispatcher(quantized_tokens=True)
    weights = (master, master, master)
    dispatcher._moonep_buffer = object()
    metadata = torch.zeros(1, dtype=torch.int32)
    staged = dispatcher.prefetch_expert_weights(weights, _plan_handle(metadata, metadata[:, None], metadata[:, None]))

    for received in staged:
        assert received.weight_config is config and received.activation_config is activation
        block = received.to_tensor()
        for actual, expected in ((block.qdata, codes), (block.scale1, scales), (block.scale2, dgrad)):
            torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8).repeat_interleave(2, dim=0))


@pytest.mark.parametrize("prequantized", [False, True], ids=["master", "matching-mx"])
def test_mxfp8_weight_prefetch_sends_forward_axis_and_requantizes_for_dgrad(make_dispatcher, monkeypatch, prequantized):
    import torch_npu
    from torchao_npu.ops.mx_ops import _retrieve_gmm_backward_operands_and_maybe_requantize
    from torchao_npu.quantization.quant_configs import MXQuantizeConfig
    from torchao_npu.quantized_tensors.grouped_mx_tensor import GroupedMXTensor
    from torchao_npu.quantized_tensors.mx_tensor import MXTensor
    from torchao_npu.wrapper_tensors.mx_wrapper_tensor import MXTrainingWeightWrapperTensor

    config = MXQuantizeConfig()
    data = torch.full((1, 64, 96), 1.0625, dtype=torch.bfloat16)
    forward_codes = data.to(torch.float8_e4m3fn)
    forward_scales = torch.full((1, 64, 2, 2), 127, dtype=torch.uint8)
    inner = MXTensor(forward_codes, forward_scales, data.dtype, -1, config) if prequantized else data
    master = MXTrainingWeightWrapperTensor(inner, config, config)
    weights = (master, master, master)
    dispatcher = make_dispatcher(quantized_tokens=True)
    dispatcher._moonep_buffer = object()

    def quantize(tensor, *, axis, **kwargs):
        if tensor.shape == data.shape:
            assert not prequantized
            return forward_codes, forward_scales
        # The dX GEMM contracts over O. It quantizes the decoded forward weight
        # in [E, I, O] order, including its forward FP8 rounding.
        assert axis in (-1, 2) and tensor.shape == (2, 96, 64)
        torch.testing.assert_close(tensor, forward_codes.bfloat16().transpose(1, 2).expand_as(tensor))
        return tensor.to(torch.float8_e4m3fn), torch.full((2, 96, 1, 2), 127, dtype=torch.uint8)

    def prefetch(*args):
        for qdata, scale in zip(args[:6:2], args[1:6:2], strict=True):
            torch.testing.assert_close(qdata.view(torch.uint8), forward_codes.view(torch.uint8))
            torch.testing.assert_close(scale, forward_scales.flatten(1))
        return tuple(component.repeat_interleave(2, dim=0) for component in args[:6])

    monkeypatch.setattr(torch_npu, "npu_dynamic_mx_quant", quantize)
    monkeypatch.setattr(torch_npu, "npu_anti_mx_quant", lambda qdata, scale, **kwargs: qdata.bfloat16())
    monkeypatch.setattr(torch.ops.torchtitan_npu, "moonep_prefetch_weight_quantized", prefetch)
    meta = torch.zeros(1, dtype=torch.int32)
    staged = dispatcher.prefetch_expert_weights(weights, _plan_handle(meta, meta[:, None], meta[:, None]))
    grouped_x = GroupedMXTensor(
        torch.ones(2, 96).to(forward_codes.dtype), torch.zeros(2, 96, 2, dtype=torch.uint8), data.dtype, -2, config
    )
    for wrapper in staged:
        received = wrapper.to_tensor()
        assert isinstance(received, MXTensor) and received.quant_axis == 2
        assert wrapper.weight_config is config and wrapper.activation_config is config
        torch.testing.assert_close(received.scale, forward_scales.expand(2, -1, -1, -1))
        ctx = SimpleNamespace(saved_tensors=(grouped_x, received.transpose(-1, -2), meta))
        _, dgrad_weight, _ = _retrieve_gmm_backward_operands_and_maybe_requantize(ctx)
        assert dgrad_weight.quant_axis == 2 and dgrad_weight.scale.shape == (2, 96, 1, 2)
        expected = forward_codes.transpose(-1, -2).expand(2, -1, -1).view(torch.uint8)
        torch.testing.assert_close(dgrad_weight.qdata.view(torch.uint8), expected)


def test_prefetch_reports_projection_with_mismatched_weight_format(make_dispatcher, block_quantizer):
    from torchao_npu.quantization.quant_configs import MXQuantizeConfig
    from torchao_npu.quantized_tensors.mx_tensor import MXTensor

    data = torch.ones((1, 64, 64), dtype=torch.bfloat16)
    wrong_input = MXTensor(
        data.to(torch.float8_e4m3fn),
        torch.ones((1, 64, 1, 2), dtype=torch.uint8),
        torch.bfloat16,
        -1,
        MXQuantizeConfig(),
    )
    weights = (_block_weight(data), _block_weight(wrong_input), _block_weight(data))
    dispatcher = make_dispatcher(quantized_tokens=True)
    dispatcher._moonep_buffer = object()
    metadata = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(ValueError, match=r"MoonEP up.*packed MXFP4.*float8_e4m3fn"):
        dispatcher.prefetch_expert_weights(weights, _plan_handle(metadata, metadata[:, None], metadata[:, None]))


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [((1, 2, 64, 2), torch.uint8), ((1, 64, 2, 2), torch.int32)],
    ids=["swapped-scale-axes", "wrong-scale-dtype"],
)
def test_block_prefetch_rejects_invalid_scale1_before_flatten(make_dispatcher, shape, dtype):
    from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig
    from torchao_npu.quantized_tensors.block_mx_tensor import BlockMXTensor
    from torchao_npu.wrapper_tensors.block_mx_wrapper_tensor import BlockMXTrainingWeightWrapperTensor

    config = BlockMXQuantizeConfig()
    block = BlockMXTensor(
        torch.empty((1, 64, 128), dtype=torch.float8_e4m3fn),
        torch.empty(shape, dtype=dtype),
        torch.empty((1, 1, 128, 2), dtype=torch.uint8),
        torch.bfloat16,
        config,
    )
    weight = BlockMXTrainingWeightWrapperTensor(block, config, MXQuantizeConfig())
    dispatcher = make_dispatcher(quantized_tokens=True)
    meta = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(ValueError, match=r"MoonEP gate expects BlockMX scale1 .*\(1, 64, 2, 2\)"):
        dispatcher.prefetch_expert_weights((weight, weight, weight), _plan_handle(meta, meta[:, None], meta[:, None]))


@pytest.fixture
def cpu_mesh(monkeypatch, make_dispatcher):
    from torchtitan_npu.override.common import token_dispatcher

    class Mesh:
        def size(self):
            return 2

    make_buffer = Mock(side_effect=SimpleNamespace)
    monkeypatch.setattr(sys.modules["cann_ops_transformer.ops.mc2.moonep"], "Buffer", make_buffer)
    monkeypatch.setattr(token_dispatcher.torch_npu.npu, "current_device", lambda: 0)
    monkeypatch.setattr(token_dispatcher, "get_deepep_group", lambda mesh: mesh)
    monkeypatch.setattr(token_dispatcher.AscMoonEPTokenDispatcher, "_moonep_buffer_cache", {})
    return Mesh(), make_buffer


def test_moonep_windows_are_shared_within_each_transport(make_dispatcher, cpu_mesh):
    mesh, make_buffer = cpu_mesh
    windows = []
    for quantized_tokens in (False, True):
        first = make_dispatcher(quantized_tokens=quantized_tokens)
        second = make_dispatcher(quantized_tokens=quantized_tokens)
        first.wire_meshes(ep_mesh=mesh)
        second.wire_meshes(ep_mesh=mesh)
        assert first._moonep_buffer is second._moonep_buffer
        windows.append(first._moonep_buffer)

    assert windows[0] is not windows[1]
    assert [call.kwargs["weight_dtype"] for call in make_buffer.call_args_list] == [torch.bfloat16, torch.float8_e4m3fn]
    assert all(call.kwargs["grad_dtype"] == "bf16" for call in make_buffer.call_args_list)


@pytest.mark.parametrize("mode", ["eager", "aot-eager", "sac"])
def test_mxfp8_dispatch_routes_virtual_ids_and_restores_router_gradients(
    monkeypatch, make_dispatcher, cpu_mesh, block_quantizer, mode
):
    from torch.utils.checkpoint import DefaultDeviceType, checkpoint, create_selective_checkpoint_contexts
    from torchao.prototype.moe_training.utils import unwrap_weight
    from torchao_npu.ops.mxfp8_all_to_all import _mxfp8_quantize_or_empty
    from torchtitan.distributed.activation_checkpoint import SelectiveAC

    from torchtitan_npu.extensions.adaptor.torchao import moonep_token_dispatcher as adaptor
    from torchtitan_npu.ops.ascendc import moonep
    from torchtitan_npu.override.common.activation_checkpoint import update_save_ops

    ids = torch.tensor([[0, 1]], dtype=torch.int32)
    vtopk = torch.tensor([[3, 2]], dtype=torch.int32)
    cu = torch.tensor([1, 2], dtype=torch.int32)
    copies = torch.tensor([[0], [1]], dtype=torch.int32)
    dispatch_handle = object()
    calls = Counter()

    def plan(counts, ids):
        calls["plan"] += 1
        return SimpleNamespace(vtopk=vtopk, cu_seqlens=cu, experts_to_copy=copies)

    def prefetch_weight(*, plan, **payloads):
        calls["prefetch"] += 1
        weights, scales = [], []
        for group in ("gate", "up", "down"):
            weight = payloads[f"local_{group}_weight"].flatten(1).float()
            # The remote expert has twice the local expert's weight.
            weights.append(torch.cat((weight, weight * 2)).to(torch.float8_e4m3fn))
            scales.append(payloads[f"local_{group}_scales"].flatten(1).repeat(2, 1))
        return weights, scales

    def dispatch(payload, route_weights_sk=None, *, plan, do_cpu_sync):
        qdata, scale = payload
        if route_weights_sk is None:
            calls["combine_backward_quantized"] += 1
            assert not do_cpu_sync and isinstance(payload, tuple)
            torch.testing.assert_close(plan.vtopk, vtopk)
            # The async receive window has one unused row after the two valid rows.
            recv_qdata = torch.cat((qdata.repeat(2, 1), torch.full_like(qdata, -8)))
            recv_scale = torch.cat((scale.repeat(2, 1), torch.full_like(scale, 255)))
            return (recv_qdata, recv_scale), None, plan.cu_seqlens, plan
        calls["dispatch"] += 1
        assert do_cpu_sync and isinstance(payload, tuple)
        assert qdata.dtype == torch.float8_e4m3fn and scale.dtype == torch.uint8
        torch.testing.assert_close(plan.vtopk, vtopk)
        buffer._handle_fwd = dispatch_handle
        return (qdata.repeat(2, 1), scale.repeat(2, 1)), route_weights_sk.flip([1]).flatten(), plan.cu_seqlens, plan

    def check_combine_backward(qdata, scale, *args):
        received = moonep.combine_backward_quantized._init_fn(qdata, scale, *args)
        for actual, sent in zip(received, (qdata, scale), strict=True):
            torch.testing.assert_close(actual.view(torch.uint8), sent.view(torch.uint8).repeat(2, 1))
        return received

    def combine_cached(*, plan, hidden_nvsh, route_weights_nvs, handle):
        assert hidden_nvsh.dtype == torch.bfloat16
        torch.testing.assert_close(plan.vtopk, vtopk)
        combined = hidden_nvsh.sum(0, keepdim=True)
        if route_weights_nvs is None:
            calls["combine"] += 1
            return combined, None, None
        calls["dispatch_backward"] += 1
        scores = route_weights_nvs.flip([0]).reshape(1, 2)
        return combined, scores, None

    def quantize(x, block_size, round_mode, scale_alg, dst_type_max):
        return x.to(torch.float8_e4m3fn), torch.full((x.shape[0], 1, 2), 127, dtype=torch.uint8)

    def wire(qdata, scale, dtype, params, requires_grad):
        return qdata.to(dtype)

    mesh, _ = cpu_mesh
    expert_weights = tuple(_block_weight(torch.ones((1, 64, 64), dtype=torch.bfloat16)) for _ in range(3))
    dispatcher = make_dispatcher(quantized_tokens=True)
    dispatcher.wire_meshes(ep_mesh=mesh)
    buffer = dispatcher._moonep_buffer.value
    buffer.dispatch = dispatch
    buffer._combine_cached = combine_cached
    buffer._plan = plan
    buffer.prefetch_weight = prefetch_weight
    monkeypatch.setattr(adaptor, "_wire_tensor", wire)
    monkeypatch.setattr(DefaultDeviceType, "_default_device_type", "cpu")

    x = torch.zeros((1, 64), dtype=torch.bfloat16)
    x[0, :2] = x.new_tensor([1.0, 2.0])
    x.requires_grad_()
    scores = torch.tensor([[0.5, 0.25]], requires_grad=True)

    def route(x, scores, ids, token_counts):
        routed, counts, state = dispatcher.dispatch(x, scores, ids, token_counts, expert_weights=expert_weights)
        gate = unwrap_weight(state.staged_weights[0])
        multipliers = gate.qdata[:, :1, 0].to(routed.dtype)
        return dispatcher.combine(routed * multipliers, state, x), counts

    with (
        torch.library._scoped_library("torchtitan_npu", "IMPL", "CPU") as moon_library,
        torch.library._scoped_library("torchao_npu", "IMPL", "CPU") as quant_library,
        torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True),
    ):
        for op in (
            moonep.plan,
            moonep.prefetch_weight_quantized,
            moonep.dispatch_quantized,
            moonep.combine,
            moonep.dispatch_backward,
        ):
            moon_library.impl(op._opoverload, op._init_fn)
        moon_library.impl(moonep.combine_backward_quantized._opoverload, check_combine_backward)
        quant_library.impl(_mxfp8_quantize_or_empty._opoverload, quantize)
        run = route
        if mode == "aot-eager":
            run = torch.compile(route, backend="aot_eager", fullgraph=True)
        elif mode.startswith("sac"):
            edits = [
                "+torch.ops.torchtitan_npu.moonep_plan.default",
                "+torch.ops.torchtitan_npu.moonep_dispatch_quantized.default",
                "+torch.ops.torchtitan_npu.moonep_combine.default",
            ]
            policy = update_save_ops(SelectiveAC.Config(), edits=edits).build()
            contexts = partial(create_selective_checkpoint_contexts, list(policy.get_save_ops()))
            run = partial(checkpoint, route, use_reentrant=False, context_fn=contexts, early_stop=False)
        output, counts = run(x, scores, ids, torch.tensor([1, 1]))
        torch.testing.assert_close(counts, torch.tensor([1, 1], dtype=torch.int32))
        upstream = torch.zeros_like(x)
        upstream[0, :2] = x.new_tensor([2.0, 3.0])
        output.backward(upstream)

    torch.testing.assert_close(output, 1.25 * x.detach())
    torch.testing.assert_close(x.grad, 1.25 * upstream)
    torch.testing.assert_close(scores.grad, torch.tensor([[16.0, 8.0]]))
    assert calls == {
        "plan": 1,
        "prefetch": 2 if mode == "sac" else 1,
        "dispatch": 1,
        "combine": 1,
        "dispatch_backward": 1,
        "combine_backward_quantized": 1,
    }
