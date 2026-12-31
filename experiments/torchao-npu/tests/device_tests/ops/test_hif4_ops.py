# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import cann_ops_nn
import pytest
import torch
from assets.hif4_reference import hif4_reference
from torchao.quantization import quantize_
from torchao_npu import HiF4QuantizeConfig, ParamSwapConfig
from torchao_npu.wrapper_tensors import HiF4TrainingWeightWrapperTensor


def _run(x, w, dy, ax, aw, op, **kwargs):
    inputs = x.to("npu").requires_grad_()
    configs = dict(activation_config=HiF4QuantizeConfig(ax), weight_config=HiF4QuantizeConfig(aw))
    if op is torch.nn.Linear:
        layer = op(w.size(1), w.size(0), bias=False, dtype=x.dtype, device="npu")
        layer.weight.detach().copy_(w)
        quantize_(layer, ParamSwapConfig(**configs))
        weight = layer.weight
        assert isinstance(weight, HiF4TrainingWeightWrapperTensor)
        y = layer(inputs)
    else:
        weight = HiF4TrainingWeightWrapperTensor(w.to("npu").requires_grad_(), **configs)
        y = op(inputs, weight.mT, **kwargs)
    y.backward(dy.to("npu"))
    assert y.shape == dy.shape and inputs.grad.shape == x.shape and weight.grad.shape == w.shape
    return y, inputs.grad, weight.grad


def _check_constant(actual, length, sign=1):
    # A unit block decodes to 6 * (5/32) = 15/16.
    expected = torch.full_like(actual, sign * length * (15 / 16) ** 2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale_alg", [0, 1])
def test_hif4_linear_native_forward_and_backward(dtype, scale_alg):
    x, w = torch.ones(64, 128, dtype=dtype), torch.ones(64, 128, dtype=dtype)
    w[32:].neg_()
    y, dx, dw = _run(x, w, torch.ones(64, 64, dtype=dtype), scale_alg, scale_alg, torch.nn.Linear)
    _check_constant(y[:, :32], 128)
    _check_constant(y[:, 32:], 128, -1)
    _check_constant(dw, 64)
    torch.testing.assert_close(dx, torch.zeros_like(dx))


def test_hif4_grouped_mm_native_expert_gradients():
    x = torch.ones(128, 128, dtype=torch.bfloat16)
    w = torch.ones(2, 64, 128, dtype=x.dtype)
    w[1].neg_()
    offsets = torch.tensor([48, 128], dtype=torch.int32, device="npu")
    y, dx, dw = _run(x, w, torch.ones(128, 64, dtype=x.dtype), 0, 0, torch._grouped_mm, offs=offsets)
    for i, rows, sign in ((0, slice(0, 48), 1), (1, slice(48, 128), -1)):
        _check_constant(y[rows], 128, sign)
        _check_constant(dx[rows], 64, sign)
        _check_constant(dw[i], rows.stop - rows.start)


def _device_reference(t, alg):
    rows, cols = t.shape
    padded = torch.nn.functional.pad(t, (0, -cols % 64, 0, -rows % 64))
    q, scale = cann_ops_nn.dynamic_hi_f4_quant(padded.contiguous().to("npu"), axis=-1, scale_alg=alg)
    return cann_ops_nn.anti_hi_f4_quant(q, scale, dst_type=27).cpu()[:rows, :cols].float()


@pytest.mark.parametrize("scale_alg", [0, 1])
def test_hif4_quantizer_unit_blocks(scale_alg):
    values = torch.ones(64, 128, dtype=torch.bfloat16)
    values[:, 64:] = -2
    torch.testing.assert_close(_device_reference(values, scale_alg), values.float() * (15 / 16), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("alg", [0, 1])
def test_hif4_wire_bytes(dtype, alg):
    x = torch.zeros(64, 128, dtype=dtype)
    x[1:, :2] = torch.tensor([7.75, -7.75])
    x[1:, 8:14] = torch.tensor([0.125, 0.375, 0.625, 0.875, 0.125244140625, 0.125732421875])
    x[1:, 16:40:8] = torch.tensor([3.75, 1.875, 4])
    x[1:, 63:65] = torch.tensor([7, -14])
    x[2::2, 64:] = 1
    ref = hif4_reference(x, alg)
    q, scale = cann_ops_nn.dynamic_hi_f4_quant(x.to("npu"), axis=-1, scale_alg=alg)
    torch.testing.assert_close(q.cpu(), ref.packed, rtol=0, atol=0)
    torch.testing.assert_close(scale.cpu().contiguous().view(torch.uint8), ref.scales, rtol=0, atol=0)


def _compare(name, actual, lhs, rhs, ax, aw, device_check):
    assert actual.dtype == lhs.dtype
    result = actual.detach().cpu().float()
    refs = {"plain": lhs.float() @ rhs.float().T}
    refs["cpu"] = hif4_reference(lhs, ax).decoded @ hif4_reference(rhs, aw).decoded.T
    if device_check:
        refs["device"] = _device_reference(lhs, ax) @ _device_reference(rhs, aw).T
    for label, product in refs.items():
        ref = product.to(lhs.dtype).float()
        assert result.shape == ref.shape and result.numel()
        assert result.isfinite().all() and ref.isfinite().all()
        error = (result - ref).abs()
        relative = error / ref.abs().clamp_min(1e-4)
        rel_l2 = error.norm() / ref.norm()
        cos = torch.nn.functional.cosine_similarity(result.flatten(), ref.flatten(), dim=0)
        print(
            f"{name} {label} MEAN_AE={error.mean():.7g} MAX_RE={relative.max():.7g} "
            f"MEAN_RE={relative.mean():.7g} COS={cos:.7g} rel_l2={rel_l2:.7g}"
        )
        if label == "plain":
            assert rel_l2 > 0, f"{name} exactly matches unquantized {lhs.dtype}"
        else:
            assert rel_l2 <= torch.finfo(lhs.dtype).eps, f"{name} {label} rel_l2={rel_l2.item()}"


@pytest.mark.parametrize("op", [torch.bmm, torch.matmul])
@pytest.mark.parametrize("ax,aw", [(0, 1), (1, 0)])
def test_hif4_batched_products(op, ax, aw):
    generator = torch.Generator().manual_seed(1637)
    x = torch.randn(2, 64, 128, generator=generator).bfloat16()
    w = torch.randn(2, 192, 128, generator=generator).bfloat16()
    dy = torch.randn(2, 64, 192, generator=generator).bfloat16()
    y, dx, dw = _run(x, w, dy, ax, aw, op)
    for i in range(x.size(0)):
        _compare(f"batch={i} Y", y[i], x[i], w[i], ax, aw, True)
        _compare(f"batch={i} dX", dx[i], dy[i], w[i].T, ax, aw, True)
        _compare(f"batch={i} dW", dw[i], dy[i].T, x[i].T, ax, aw, True)


@pytest.mark.parametrize("grouped", [False, True], ids=["dense", "grouped"])
@pytest.mark.parametrize(
    "sizes,n,k,dtype,ax,aw",
    [
        ([48, 80], 64, 128, torch.bfloat16, 0, 0),
        ([32, 64, 96], 96, 80, torch.float16, 0, 1),
        ([63, 65, 32], 128, 96, torch.bfloat16, 1, 0),
        ([64, 64], 64, 64, torch.float16, 1, 1),
    ],
)
def test_hif4_random_products_against_independent_references(grouped, sizes, n, k, dtype, ax, aw):
    generator = torch.Generator().manual_seed(20261216)
    sizes = sizes if grouped else [k]
    x = torch.randn(sum(sizes), k, generator=generator).to(dtype)
    dy = torch.randn(sum(sizes), n, generator=generator).to(dtype)
    w = torch.randn(len(sizes), n, k, generator=generator).to(dtype)
    if grouped:
        offsets = torch.tensor(sizes).cumsum(0).to("npu", torch.int32)
        y, dx, dw = _run(x, w, dy, ax, aw, torch._grouped_mm, offs=offsets)
    else:
        y, dx, dw = _run(x, w[0], dy, ax, aw, torch.nn.Linear)
        dw = dw.unsqueeze(0)
    # Split before transposing so dW restarts its 64-token blocks at each expert.
    check_device = ax == aw == 0
    for i, (xi, gi, yi, dxi) in enumerate(zip(*(t.split(sizes) for t in (x, dy, y, dx)), strict=True)):
        _compare(f"expert={i} Y", yi, xi, w[i], ax, aw, check_device)
        _compare(f"expert={i} dX", dxi, gi, w[i].T, ax, aw, check_device)
        _compare(f"expert={i} dW", dw[i], gi.T, xi.T, ax, aw, check_device)
