# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise the real TorchAO wrappers and MoonEP ops with CPU communication windows."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torchao")
pytest.importorskip("torchao_npu")

from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig
from torchao_npu.quantized_tensors.block_mx_tensor import BlockMXTensor
from torchao_npu.quantized_tensors.mx_tensor import MXTensor
from torchao_npu.wrapper_tensors.block_mx_wrapper_tensor import BlockMXTrainingWeightWrapperTensor

from torchtitan_npu.extensions.adaptor.torchao.moonep_token_dispatcher import get_mxfp8_moonep_dispatcher_cls
from torchtitan_npu.extensions.adaptor.torchao.moonep_weights import (
    PrefetchExpertWeights,
    _staged_weight,
    _weight_payload,
)
from torchtitan_npu.ops.ascendc import moonep
from torchtitan_npu.override.common.token_dispatcher import AscMoonEPTokenDispatcher


def _dispatcher(quantized=True):
    cls = get_mxfp8_moonep_dispatcher_cls(AscMoonEPTokenDispatcher) if quantized else AscMoonEPTokenDispatcher
    config = dict(
        num_experts=2,
        top_k=2,
        hidden_dim=64,
        expert_hidden_dim=64,
        num_max_tokens_per_rank=1,
        absorb_router_scores=False,
    )
    if quantized:
        config["_activation_quant_config"] = MXQuantizeConfig()
    return cls.Config(**config).build()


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
    return BlockMXTrainingWeightWrapperTensor(weight, BlockMXQuantizeConfig(), MXQuantizeConfig())


def test_moonep_shares_windows_only_within_each_transport(monkeypatch):
    from cann_ops_transformer.ops.mc2 import moonep as backend

    mesh = SimpleNamespace(size=lambda: 2)
    monkeypatch.setattr(backend, "Buffer", SimpleNamespace)
    monkeypatch.setattr(AscMoonEPTokenDispatcher, "ep_mesh", property(lambda self: mesh))
    monkeypatch.setattr("torchtitan_npu.override.common.token_dispatcher.get_deepep_group", lambda ep_mesh: mesh)
    for quantized, dtype in ((False, torch.bfloat16), (True, torch.float8_e4m3fn)):
        monkeypatch.setattr(AscMoonEPTokenDispatcher, "_moonep_buffer_cache", None)
        first, second = _dispatcher(quantized), _dispatcher(quantized)
        first.init_buffer()
        second.init_buffer()
        assert first._moonep_buffer is second._moonep_buffer
        assert first._moonep_buffer.value.weight_dtype == dtype
        assert first._moonep_buffer.value.grad_dtype == "bf16"


def test_bf16_moonep_uses_bf16_transport_for_torchao_weights(monkeypatch):
    dispatcher = _dispatcher(False)
    w13 = _block_weight(torch.ones(1, 2, 64, 128, dtype=torch.bfloat16))
    w2 = _block_weight(torch.ones(1, 128, 64, dtype=torch.bfloat16))
    calls = []

    monkeypatch.setattr(
        PrefetchExpertWeights,
        "apply",
        lambda *args: calls.append(args) or ("staged_w13", "staged_w2"),
    )

    result = dispatcher.prefetch_local_weights(w13, w2, object(), object())

    assert result == ("staged_w13", "staged_w2")
    assert calls[-1][-1] is False


def test_prefetch_reports_projection_with_mismatched_weight_format():
    data = MXTensor(
        torch.empty(1, 64, 64, dtype=torch.float8_e4m3fn),
        torch.ones(1, 64, 1, 2, dtype=torch.uint8),
        torch.bfloat16,
        -1,
        MXQuantizeConfig(),
    )
    with pytest.raises(ValueError, match=r"MoonEP w2.*packed MXFP4.*float8_e4m3fn"):
        _weight_payload("w2", _block_weight(data))


@pytest.mark.parametrize(
    "shape,dtype",
    [((1, 2, 64, 2), torch.uint8), ((1, 64, 2, 2), torch.int32)],
    ids=["swapped-scale-axes", "wrong-scale-dtype"],
)
def test_block_prefetch_rejects_invalid_scale_before_flatten(shape, dtype):
    config = BlockMXQuantizeConfig()
    block = BlockMXTensor(
        torch.empty(1, 64, 128, dtype=torch.float8_e4m3fn),
        torch.empty(shape, dtype=dtype),
        torch.empty(1, 1, 128, 2, dtype=torch.uint8),
        torch.bfloat16,
        config,
    )
    master = BlockMXTrainingWeightWrapperTensor(block, config, MXQuantizeConfig())
    with pytest.raises(ValueError, match=r"MoonEP w2 expects BlockMX scale1"):
        _weight_payload("w2", master)


@pytest.mark.parametrize("quantized", [False, True], ids=["bf16", "mxfp8"])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "aot-eager"])
def test_fused_weight_snapshots_and_replica_gradients(block_quantizer, quantized, compiled):
    from torchao.prototype.moe_training.utils import unwrap_weight

    dispatcher = _dispatcher(quantized)
    dtype = torch.bfloat16 if compiled else torch.float32
    shapes = ((1, 2, 64, 128), (1, 128, 64))
    masters = tuple(_block_weight(torch.ones(shape, dtype=dtype, requires_grad=True)) for shape in shapes)
    plan = object()
    windows = []

    def prefetch_weight(**payload):
        assert payload.pop("plan") is plan
        weights, scales = [], []
        for group in ("gate_up", "down"):
            weight = payload.pop(f"local_{group}_weight")
            assert weight.dtype == (torch.float8_e4m3fn if quantized else torch.bfloat16)
            weights.append(weight.flatten(1).repeat(2, 1))
            if quantized:
                scale = payload.pop(f"local_{group}_scales")
                assert scale.dtype == torch.float8_e8m0fnu and scale.shape[1] % 32 == 0
                scales.append(scale.repeat(2, 1))
        assert not payload
        windows.extend([*weights, *scales])
        return weights, scales

    def reduce_grad(*, plan, local_gate_up_grad, local_down_grad):
        assert plan is handle.value
        assert local_gate_up_grad.dtype == local_down_grad.dtype == torch.bfloat16
        assert local_down_grad.shape == (2, 128, 64) and not local_down_grad.count_nonzero()
        return local_gate_up_grad.sum(0), torch.full_like(local_down_grad[0], 7)

    class ReadWeight(torch.autograd.Function):
        @staticmethod
        def forward(ctx, weight):
            return weight.to_mx_tensor(-2).qdata.bfloat16() if quantized else weight.clone()

        @staticmethod
        def backward(ctx, grad):
            return grad

    def consume(weights, handle):
        w13, w2 = dispatcher.prefetch_expert_weights(weights, handle)
        operand = unwrap_weight(w13.flatten(1, -2).transpose(-2, -1))
        return ReadWeight.apply(operand), w13.detach(), w2.detach()

    handle = moonep.MoonEPPlanHandle(plan)
    dispatcher._moonep_buffer = moonep.MoonEPBufferHandle(
        SimpleNamespace(prefetch_weight=prefetch_weight, reduce_grad=reduce_grad)
    )
    with torch.library._scoped_library("torchtitan_npu", "IMPL", "CPU") as library:
        for op in (moonep.prefetch_weight_quantized, moonep.prefetch_weight, moonep.reduce_grad):
            library.impl(op._opoverload, op._init_fn)
        run = torch.compile(consume, backend="aot_eager", fullgraph=True) if compiled else consume
        operand, w13, w2 = run(masters, handle)
        for window in windows:
            window.view(torch.uint8).zero_()
        for master, staged in zip(masters, (w13, w2), strict=True):
            assert staged.weight_config == master.weight_config
            assert staged.dtype == (dtype if quantized else torch.bfloat16)
            data = staged.to_tensor()
            if quantized:
                assert isinstance(data, BlockMXTensor)
                assert data.scale1.view(torch.uint8).min() == 125
                assert data.scale2.view(torch.uint8).min() == 125
                data = data.qdata.float()
            torch.testing.assert_close(data, torch.ones_like(data))
        grad = torch.tensor([[1, 2], [3, 5]], dtype=torch.bfloat16)[:, None, :, None].expand(2, 128, 2, 64)
        gate_up, down = torch.autograd.grad(operand, masters, grad.reshape_as(operand))
        torch.testing.assert_close(gate_up, torch.tensor([4, 7], dtype=dtype).view(1, 2, 1, 1).expand(shapes[0]))
        torch.testing.assert_close(down, torch.full(shapes[1], 7, dtype=dtype))


@pytest.mark.parametrize("source", ["local-qat", "fsdp-mxfp4", "fsdp-fp8"])
def test_block_prefetch_uses_native_qat_or_prequantized_weights(monkeypatch, source):
    import torch_npu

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

    monkeypatch.setattr(torch_npu, "npu_dynamic_mx_quant", fp4_quantize)
    monkeypatch.setattr(torch.ops.cann_ops_nn, "mx_to_block_mx_quant", to_block, raising=False)
    data, scale = _weight_payload("w2", master)
    torch.testing.assert_close(scale, scales.flatten(1))
    received = _staged_weight(master, data, scale)
    assert received.weight_config is config and received.activation_config is activation
    block = received.to_tensor()
    for actual, expected in ((block.qdata, codes), (block.scale1, scales), (block.scale2, dgrad)):
        torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("prequantized", [False, True], ids=["master", "matching-mx"])
def test_all_mxfp8_grouped_mm_reuses_the_received_axis(monkeypatch, prequantized):
    import torch_npu
    from torchao_npu.ops.mxfp8_deepep_payload import wire_tensor
    from torchao_npu.ops.mxfp8_wire import _mxfp8_dequantize_or_empty
    from torchao_npu.wrapper_tensors.mx_wrapper_tensor import MXTrainingWeightWrapperTensor

    config = MXQuantizeConfig()
    quantized_axes = []

    def quantize(tensor, *, axis, **kwargs):
        quantized_axes.append(tuple(tensor.shape))
        assert axis % tensor.ndim == tensor.ndim - 1
        scale = torch.full((*tensor.shape[:-1], tensor.shape[-1] // 64, 2), 127, dtype=torch.uint8)
        return tensor.to(torch.float8_e4m3fn), scale

    def grouped_mm(inputs, weights, *, group_type, output_dtype, **kwargs):
        a, b = inputs[0].float(), weights[0].float()
        if group_type == 0:
            return [torch.bmm(a.unsqueeze(1), b).squeeze(1).to(output_dtype)]
        assert group_type == 2
        return [torch.bmm(a.t().unsqueeze(2), b.unsqueeze(1)).to(output_dtype)]

    monkeypatch.setattr(torch_npu, "npu_dynamic_mx_quant", quantize)
    monkeypatch.setattr(torch_npu, "npu_anti_mx_quant", lambda x, scale, **kwargs: x.to(kwargs["dst_type"]))
    monkeypatch.setattr(torch_npu, "npu_grouped_dynamic_mx_quant", lambda x, *args, **kwargs: quantize(x, axis=-1))
    monkeypatch.setattr(torch_npu, "npu_grouped_matmul", grouped_mm)
    weight = torch.ones(2, 64, 128, dtype=torch.bfloat16, requires_grad=True)
    if prequantized:
        weight = MXTensor.from_hp(weight, config, -1, config)
        quantized_axes.clear()
    master = MXTrainingWeightWrapperTensor(weight, config, config)
    qdata, scales = _weight_payload("w2", master)
    assert quantized_axes == ([] if prequantized else [(2, 64, 128)])
    staged = _staged_weight(master, qdata, scales)
    assert isinstance(staged.to_tensor(), MXTensor)
    quantized_axes.clear()
    x = torch.ones(2, 128, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.tensor([[1], [2]], dtype=torch.bfloat16).expand(2, 64).contiguous()
    if prequantized:
        x = wire_tensor(x.to(torch.float8_e4m3fn), torch.full((2, 4), 127, dtype=torch.uint8), x.dtype, config, True)
        dy = wire_tensor(
            dy.to(torch.float8_e4m3fn), torch.full((2, 2), 127, dtype=torch.uint8), dy.dtype, config, False
        )
    with torch.library._scoped_library("torchao_npu", "IMPL", "CPU") as library:
        library.impl(_mxfp8_dequantize_or_empty._opoverload, _mxfp8_dequantize_or_empty._init_fn)
        result = torch._grouped_mm(x, staged.transpose(-2, -1), offs=torch.tensor([1, 2], dtype=torch.int32))
        dx, dw = torch.autograd.grad(result, (x, staged), dy)
    if prequantized:
        # Only group-aware wgrad quantization should touch the received rows.
        assert [shape for shape in quantized_axes if len(shape) == 2] == [(2, 128), (2, 64)]
    assert [shape for shape in quantized_axes if len(shape) == 3] == [(2, 128, 64)]
    torch.testing.assert_close(result, torch.full_like(result, 128))
    factors = torch.tensor([1, 2], dtype=torch.bfloat16)
    torch.testing.assert_close(dx, (64 * factors[:, None]).expand(2, 128))
    torch.testing.assert_close(dw, factors[:, None, None].expand(2, 64, 128))


@pytest.mark.parametrize("mode", ["eager", "aot-eager", "checkpoint"])
def test_mxfp8_dispatch_routes_virtual_ids_and_restores_router_gradients(monkeypatch, block_quantizer, mode):
    from torch.utils.checkpoint import DefaultDeviceType, checkpoint, create_selective_checkpoint_contexts
    from torchao.prototype.moe_training.utils import unwrap_weight
    from torchao_npu.ops.mxfp8_wire import _mxfp8_dequantize_or_empty, _mxfp8_quantize_or_empty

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
        for group in ("gate_up", "down"):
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
        assert handle is dispatch_handle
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

    def dequantize(qdata, scale, block_size, dtype):
        assert block_size == 32 and torch.all(scale == 127)
        return qdata.to(dtype)

    class ReadRows(torch.autograd.Function):
        # Like the expert GEMM, consume a real MXTensor and return a dense dgrad.
        @staticmethod
        def forward(ctx, rows):
            return torch.ops.torchao_npu.mxfp8_dequantize_tensor(rows)

        @staticmethod
        def backward(ctx, grad):
            return grad

    expert_weights = tuple(
        _block_weight(torch.ones(shape, dtype=torch.bfloat16)) for shape in ((1, 2, 64, 64), (1, 64, 64))
    )
    dispatcher = _dispatcher()
    dispatcher._moonep_world_size = 2
    buffer = SimpleNamespace()
    dispatcher._moonep_buffer = moonep.MoonEPBufferHandle(buffer)
    buffer.dispatch = dispatch
    buffer._combine_cached = combine_cached
    buffer._plan = plan
    buffer.prefetch_weight = prefetch_weight
    monkeypatch.setattr(DefaultDeviceType, "_default_device_type", "cpu")

    x = torch.zeros((1, 64), dtype=torch.bfloat16)
    x[0, :2] = x.new_tensor([1.0, 2.0])
    x.requires_grad_()
    scores = torch.tensor([[0.5, 0.25]], requires_grad=True)

    def route(x, scores, ids, token_counts):
        routed, counts, state = dispatcher.dispatch(x, scores, ids, token_counts, expert_weights=expert_weights)
        gate = unwrap_weight(state.staged_weights[0])
        multipliers = gate.qdata[:, 0, :1, 0].to(routed.dtype)
        return dispatcher.combine(ReadRows.apply(routed) * multipliers, state, x), counts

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
        quant_library.impl(_mxfp8_dequantize_or_empty._opoverload, dequantize)
        run = route
        if mode == "aot-eager":
            run = torch.compile(route, backend="aot_eager", fullgraph=True)
        elif mode == "checkpoint":
            from functools import partial

            save = [moonep.plan._opoverload, moonep.dispatch_quantized._opoverload, moonep.combine._opoverload]
            contexts = partial(create_selective_checkpoint_contexts, save)
            run = partial(checkpoint, route, use_reentrant=False, context_fn=contexts, early_stop=False)
        output, counts = run(x, scores, ids, torch.tensor([1, 1]))
        torch.testing.assert_close(counts, cu)
        upstream = torch.zeros_like(x)
        upstream[0, :2] = x.new_tensor([2.0, 3.0])
        output.backward(upstream)

    torch.testing.assert_close(output, 1.25 * x.detach())
    torch.testing.assert_close(x.grad, 1.25 * upstream)
    torch.testing.assert_close(scores.grad, torch.tensor([[16.0, 8.0]]))
    assert calls == {
        "plan": 1,
        "prefetch": 2 if mode == "checkpoint" else 1,
        "dispatch": 1,
        "combine": 1,
        "dispatch_backward": 1,
        "combine_backward_quantized": 1,
    }
