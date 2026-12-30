# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch
import torch.nn.functional as F
import torch_npu
from torchao_npu.quantization.quant_configs import Int8QuantizeConfig
from torchao_npu.quantization.quant_primitives.int8 import quantize_int8
from torchao_npu.wrapper_tensors.int8_wrapper_tensor import Int8TrainingWeightWrapperTensor


def _wrap(weight):
    return Int8TrainingWeightWrapperTensor(
        weight,
        weight_config=Int8QuantizeConfig(quant_mode="perchannel"),
        activation_config=Int8QuantizeConfig(quant_mode="pertoken"),
    )


def test_weight_quantization_uses_per_output_channel_dynamic_quant():
    weight = torch.tensor(
        [[1.0, -2.0, 0.5], [0.25, -0.5, 0.125]],
        device="npu",
        dtype=torch.bfloat16,
    )
    config = Int8QuantizeConfig(quant_mode="perchannel")

    quantized, scale, _ = quantize_int8(weight.t(), config, compute_dtype=weight.dtype)

    reference_scale = weight.float().abs().amax(dim=-1) / 127.0
    reference = (weight.float() / reference_scale.unsqueeze(-1)).round().clamp(-128, 127).to(torch.int8)
    torch.testing.assert_close(scale.cpu(), reference_scale.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(quantized.cpu(), reference.cpu(), rtol=0, atol=0)
    assert quantized.dtype is torch.int8


def test_activation_quantization_uses_per_token_dynamic_quant():
    activation = torch.tensor(
        [[[1.0, -2.0], [0.5, 0.25]], [[-0.25, 0.125], [2.0, -1.0]]],
        device="npu",
        dtype=torch.bfloat16,
    )
    config = Int8QuantizeConfig(quant_mode="pertoken")

    quantized, scale, compute_dtype = quantize_int8(activation, config)

    rows = activation.reshape(-1, activation.shape[-1]).to(compute_dtype)
    reference_scale = rows.float().abs().amax(dim=-1) / 127.0
    reference = (rows.float() / reference_scale.unsqueeze(-1)).round().clamp(-128, 127).to(torch.int8)
    torch.testing.assert_close(scale.cpu(), reference_scale.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(quantized.cpu(), reference.cpu(), rtol=0, atol=0)
    assert quantized.shape == (4, 2)
    assert quantized.dtype is torch.int8


@pytest.mark.parametrize("mode", ["pertoken", "perchannel"])
def test_zero_and_tiny_rows_preserve_native_quantization(mode):
    rows = torch.tensor([[2.0**-36, -(2.0**-37)], [0, 0]], device="npu", dtype=torch.bfloat16)
    operand = rows if mode == "pertoken" else rows.t()

    codes, scales, _ = quantize_int8(operand, Int8QuantizeConfig(quant_mode=mode))

    expected_codes, expected_scales = torch_npu.npu_dynamic_quant(rows, dst_type=torch.int8, quant_mode="pertoken")
    torch.testing.assert_close(codes, expected_codes, atol=0, rtol=0)
    torch.testing.assert_close(scales, expected_scales.float(), atol=0, rtol=0)
    restored = codes.float() * scales.unsqueeze(-1)
    torch.testing.assert_close(restored[1], torch.zeros_like(restored[1]), atol=0, rtol=0)
    torch.testing.assert_close(restored[0], rows[0].float(), atol=0, rtol=0.02)


@pytest.mark.parametrize("alpha,beta", [(2, 0), (-0.5, 2), (0, 1)])
def test_addmm_scalars_broadcast_and_keyword_arguments(alpha, beta):
    x = torch.randint(-8, 9, (4, 64)).float()
    w = torch.randint(-8, 9, (32, 64)).float()
    x[:, 0] = w[:, -1] = 127  # Unit scales make the integer product exact.
    bias = torch.full((32,), float("nan") if beta == 0 else 3.0)
    wrapped_t = _wrap(w.npu().requires_grad_()).t()
    bias_device = bias.npu().requires_grad_()
    actual = torch.addmm(input=bias_device, mat1=x.npu(), mat2=wrapped_t, alpha=alpha, beta=beta)

    expected = (x @ w.T).bfloat16().float() * alpha
    if beta:
        expected = expected + beta * bias
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(bias_device.addmm(x.npu(), wrapped_t, alpha=alpha, beta=beta), actual)
    (bias_grad,) = torch.autograd.grad(actual.sum(), bias_device)
    torch.testing.assert_close(bias_grad.cpu(), torch.full_like(bias, 4 * beta))
    output_buffer = torch.empty_like(actual)
    with pytest.raises(NotImplementedError, match="out="):
        torch.addmm(bias_device, x.npu(), wrapped_t, out=output_buffer)


@pytest.mark.parametrize(
    "dtype,weight_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
        (torch.float16, torch.float16),
        (torch.float16, torch.float32),
        (torch.float32, torch.float16),
    ],
)
def test_vector_linear_matmul_and_ste_match_compute_dtype(dtype, weight_dtype):
    compute_dtype = torch.bfloat16 if dtype == torch.float32 else dtype
    # Dither values around rounding thresholds before applying the compute dtype.
    x = (torch.arange(64).float().remainder(7) + 0.499).to(dtype)
    w = (torch.arange(32 * 64).float().reshape(32, 64).remainder(11) - 5.501).to(weight_dtype)
    w[:, 0] = 2.505859375  # Rounds to different INT8 codes in BF16 and FP16.
    x[0] = w[:, -1] = 127
    upstream = torch.linspace(-0.125, 0.25, 32).to(dtype)
    weights = _wrap(w.npu().requires_grad_())
    inputs = x.npu().requires_grad_()

    actual = F.linear(input=inputs, weight=weights)
    actual_mm = torch.matmul(input=inputs, other=weights.t())
    dx, dw = torch.autograd.grad(actual, (inputs, weights), upstream.npu())

    xq = x.to(compute_dtype).round().float()
    wq = w.to(compute_dtype).round().float()
    dy = upstream.to(compute_dtype).float()
    expected = (xq @ wq.T).to(compute_dtype).to(dtype)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_mm.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close((inputs @ weights.t()).cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(inputs.unsqueeze(0).mm(weights.t()).cpu()[0], expected, rtol=0, atol=0)
    torch.testing.assert_close(dx.cpu(), (dy @ wq).to(compute_dtype).to(dtype), rtol=0, atol=0)
    torch.testing.assert_close(dw.cpu(), torch.outer(dy, xq).to(compute_dtype).to(weight_dtype), rtol=0, atol=0)
    with pytest.raises(ValueError, match="two-dimensional input"):
        torch.mm(input=inputs, mat2=weights.t())
    with pytest.raises(ValueError, match="two-dimensional weight"):
        torch.matmul(inputs, weights.unsqueeze(0))


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_compiled_linear_matches_eager_output_and_gradients(backend):
    generator = torch.Generator().manual_seed(23)
    inputs = torch.randn(4, 64, generator=generator, dtype=torch.bfloat16).npu().requires_grad_()
    weight = _wrap(torch.randn(32, 64, generator=generator, dtype=torch.bfloat16).npu().requires_grad_())
    upstream = torch.randn(4, 32, generator=generator, dtype=torch.bfloat16).npu()

    def project(inputs, weight):
        return F.linear(inputs, weight)

    expected = project(inputs, weight)
    actual = torch.compile(project, backend=backend, fullgraph=True)(inputs, weight)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for grad, ref in zip(
        torch.autograd.grad(actual, (inputs, weight), upstream),
        torch.autograd.grad(expected, (inputs, weight), upstream),
        strict=True,
    ):
        torch.testing.assert_close(grad, ref, rtol=0, atol=0)
