# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from itertools import pairwise
from operator import matmul
from unittest.mock import Mock

import cann_ops_nn
import pytest
import torch
import torch.distributed.checkpoint as dcp
from torchao.core.config import config_from_dict, config_to_dict
from torchao.quantization import quantize_
from torchao_npu import HiF4QuantizeConfig, ParamSwapConfig
from torchao_npu.ops import hif4_ops
from torchao_npu.wrapper_tensors import HiF4TrainingWeightWrapperTensor
from torchao_npu.wrapper_tensors.hif4_wrapper_tensor import _wrap_hif4


def _prepare(layer):
    config = ParamSwapConfig(weight_config=HiF4QuantizeConfig(scale_alg=1), activation_config=HiF4QuantizeConfig())
    quantize_(layer, config, filter_fn=lambda m, fqn: isinstance(m, torch.nn.Linear))
    assert isinstance(layer.weight, HiF4TrainingWeightWrapperTensor)


def test_hif4_config_round_trip():
    config = ParamSwapConfig(weight_config=HiF4QuantizeConfig(scale_alg=1), activation_config=HiF4QuantizeConfig())
    restored = config_from_dict(config_to_dict(config))
    assert (restored.weight_config, restored.activation_config) == (HiF4QuantizeConfig(1), HiF4QuantizeConfig())


def test_hif4_dcp_round_trip(tmp_path):
    source, restored = (torch.nn.Linear(64, 8, dtype=torch.bfloat16) for _ in range(2))
    expected = source.weight.detach().clone()
    for param in restored.parameters():
        param.detach().zero_()
    _prepare(source)
    _prepare(restored)
    dcp.save({"model": source.state_dict()}, checkpoint_id=tmp_path, no_dist=True)
    dcp.load({"model": restored.state_dict()}, checkpoint_id=tmp_path, no_dist=True)
    assert isinstance(restored.weight, HiF4TrainingWeightWrapperTensor)
    assert restored.weight.weight_config == HiF4QuantizeConfig(scale_alg=1)
    assert restored.weight.activation_config == HiF4QuantizeConfig(scale_alg=0)
    torch.testing.assert_close(restored.weight.to_tensor(), expected, rtol=0, atol=0)
    torch.testing.assert_close(restored.bias, source.bias, rtol=0, atol=0)


def test_wrap_hif4_skips_low_rank_parameters_without_config():
    layer = torch.nn.Linear(64, 8)
    assert _wrap_hif4(layer, "proj.bias", layer.bias) is layer.bias
    for shape in [(), (8,)]:
        scale = torch.nn.Parameter(torch.ones(shape))
        assert _wrap_hif4(layer, "scale", scale) is scale
    with pytest.raises(ValueError, match="ParamSwapConfig"):
        _wrap_hif4(layer, "proj.weight", layer.weight)


def test_prepare_skips_vector_parameters():
    layer = torch.nn.Linear(64, 8)
    scale = torch.nn.Parameter(torch.ones(8))
    layer.register_parameter("scale", scale)
    with pytest.warns(UserWarning, match="Skipping scale") as skipped:
        _prepare(layer)
    assert len(skipped) == 1 and layer.scale is scale


def test_hif4_requires_valid_scale_and_paired_configs():
    with pytest.raises(ValueError, match="scale_alg"):
        HiF4QuantizeConfig(2)
    with pytest.raises(ValueError, match="both"):
        ParamSwapConfig(weight_config=HiF4QuantizeConfig())


@pytest.fixture
def products(monkeypatch):
    """Pack integer pairs into bytes to check operand layout and scale routing."""
    calls = []

    def pack(x):
        assert x.is_contiguous() and x.size(-1) % 64 == 0
        codes = x.to(torch.uint8)
        return (codes[..., ::2] << 4) | codes[..., 1::2]

    def unpack(q):
        assert q.dtype == torch.uint8
        return torch.stack((q >> 4, q & 15), -1).flatten(-2).float()

    def quant(x, *, axis, scale_alg):
        assert axis == -1
        return pack(x), torch.full((*x.shape[:-1], x.size(-1) // 64, 1), float(scale_alg))

    def grouped_quant(x, offsets, *, scale_alg):
        assert offsets.dtype == torch.int32
        return pack(x), torch.full((x.size(0) // 64 + offsets.numel(), x.size(1), 1), float(scale_alg))

    class Native:
        def mm(self, a, b, sa, sb, out):
            calls.append("mm")
            for q, scale, alg in ((a, sa, 0), (b, sb, 1)):
                assert scale.shape == (*q.shape[:-1], q.size(-1) // 32, 1) and (scale == alg).all()
            out.copy_(unpack(a) @ unpack(b).mT)

        def gmm(self, a, b, sa, sb, offsets, mode, out):
            calls.append(mode)
            assert offsets.dtype == torch.int64
            assert (sa == 0).all() and (sb == 1).all()
            for i, (start, end) in enumerate(pairwise([0, *offsets.tolist()])):
                if mode == 0:
                    assert sb.shape == (b.size(0), b.size(1) // 32, b.size(2), 1)
                    out[start:end].copy_(unpack(a)[start:end] @ unpack(b.mT)[i].T)
                else:
                    assert mode == 2 and sa.size(0) == a.size(0) * 2 and sb.size(1) == b.size(1) * 2
                    out[i].copy_(unpack(a.T)[start:end].T @ unpack(b)[start:end])

    monkeypatch.setattr(cann_ops_nn, "dynamic_hi_f4_quant", quant, raising=False)
    monkeypatch.setattr(cann_ops_nn, "grouped_dynamic_hi_f4_quant", grouped_quant, raising=False)
    monkeypatch.setattr(cann_ops_nn, "anti_hi_f4_quant", Mock(side_effect=AssertionError("dequant")), raising=False)
    monkeypatch.setattr(hif4_ops, "_native", Native)
    return calls


def _values(*shape, dtype=torch.bfloat16):
    return torch.randint(0, 3, shape).to(dtype).requires_grad_()


def test_fp32_rounds_to_bf16_before_packing(products):
    # The mock packer truncates 0.999 to zero unless BF16 rounding happens first.
    x = torch.full((1, 64), 0.999, requires_grad=True)
    w = _wrapped(torch.full((1, 64), 0.999, requires_grad=True))
    y = torch.nn.functional.linear(x, w)
    torch.testing.assert_close(y, torch.full((1, 1), 64.0))
    y.backward(torch.full_like(y, 0.999))
    torch.testing.assert_close(x.grad, torch.ones(1, 64))
    torch.testing.assert_close(w.grad, torch.ones(1, 64))
    assert products == ["mm"] * 3


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_linear_packed_forward_and_both_gradients(dtype, products):
    layer = torch.nn.Linear(65, 7, dtype=dtype)
    w = _values(7, 65, dtype=dtype)
    layer.weight.detach().copy_(w.detach())
    bias = layer.bias
    _prepare(layer)
    assert layer.bias is bias
    x = _values(2, 3, 65, dtype=dtype)
    actual = layer(x)
    torch.testing.assert_close(actual, x.detach() @ w.detach().T + bias.detach())
    actual.sum().backward()
    torch.testing.assert_close(x.grad, w.sum(0).expand_as(x))
    torch.testing.assert_close(layer.weight.grad, x.sum((0, 1)).expand_as(w))
    torch.testing.assert_close(bias.grad, torch.full_like(bias, 6))
    assert products == ["mm"] * 3


def _wrapped(w):
    return HiF4TrainingWeightWrapperTensor(w, HiF4QuantizeConfig(1), HiF4QuantizeConfig(0))


@pytest.mark.parametrize(
    "op,x_shape,w_shape",
    [
        *((op, (3, 128), (5, 128)) for op in (torch.mm, torch.Tensor.mm, torch.matmul, torch.Tensor.matmul, matmul)),
        *((op, (2, 4, 128), (2, 128, 7)) for op in (torch.bmm, torch.Tensor.bmm, torch.matmul)),
        (matmul, (64,), (2, 64, 5)),
        (matmul, (2, 1, 3, 65), (1, 4, 65, 7)),
    ],
)
def test_matrix_products_and_gradients(op, x_shape, w_shape, products):
    x, w = _values(*x_shape), _values(*w_shape)
    wrapped = _wrapped(w)
    expected = x @ (w.T if w.ndim == 2 else w)
    dy = _values(*expected.shape).detach()
    dx, dw = torch.autograd.grad(expected, (x, w), dy)
    actual = op(x, wrapped.T if w.ndim == 2 else wrapped)
    torch.testing.assert_close(actual, expected)
    actual.backward(dy)
    torch.testing.assert_close(x.grad, dx)
    torch.testing.assert_close(wrapped.grad, dw)
    assert products == ["mm"] * 3


def test_grouped_mm_split_m_and_split_k(products):
    x, w = _values(8, 64), _values(2, 128, 64)
    wrapped = _wrapped(w)
    actual = torch._grouped_mm(x, wrapped.mT, offs=torch.tensor([3, 8], dtype=torch.int32))
    torch.testing.assert_close(actual, torch.cat([x[:3] @ w[0].T, x[3:] @ w[1].T]))
    actual.sum().backward()
    torch.testing.assert_close(wrapped.grad, torch.stack([x[:3].sum(0), x[3:].sum(0)])[:, None].expand_as(w))
    torch.testing.assert_close(x.grad, torch.cat([w[0].sum(0).expand(3, -1), w[1].sum(0).expand(5, -1)]))
    assert products == [0, 0, 2]


def test_grouped_mm_positional_output_dtype(products):
    x, w = _values(8, 64), _values(2, 64, 64)
    y = torch._grouped_mm(x, _wrapped(w), torch.tensor([3, 8], dtype=torch.int32), None, torch.float32)
    torch.testing.assert_close(y, torch.cat([x[:3] @ w[0], x[3:] @ w[1]]).float())
    assert products == [0]


def test_no_high_precision_fallback_when_kernel_is_missing(products, monkeypatch):
    error = "aclnnQuantMatmulV5 unavailable"
    monkeypatch.setattr(hif4_ops, "_native", Mock(side_effect=RuntimeError(error)))
    with pytest.raises(RuntimeError, match=error):
        torch.mm(_values(2, 64), _wrapped(_values(64, 3)))


@pytest.mark.parametrize("op", [torch.addmm, torch.Tensor.addmm])
def test_addmm_rejects_wrapped_weight_instead_of_bypassing_hif4(op):
    x, w = _values(3, 64), _wrapped(_values(64, 5))
    with pytest.raises(NotImplementedError, match="HiF4 does not support addmm"):
        op(torch.ones(5, dtype=x.dtype), x, w)
