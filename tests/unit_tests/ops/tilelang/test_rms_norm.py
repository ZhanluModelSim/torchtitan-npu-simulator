# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Check the TileKernels RMSNorm adapters and autograd formula on CPU."""

import logging
import math
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from torchtitan_npu.ops.tilelang import rms_norm

_FWD_MODULE = "tile_kernels.quant.norm_forward_kernel"
_BWD_MODULE = "tile_kernels.quant.norm_backward_kernel"
_FWD_ASC = "tile_kernels.quant.norm_forward_asc"
_BWD_ASC = "tile_kernels.quant.norm_backward_asc"


@pytest.fixture(autouse=True)
def clear_rms_norm_cache():
    rms_norm._reset_tilelang_norm_cache()
    yield
    rms_norm._reset_tilelang_norm_cache()


class _FakeNPUTensor:
    """Minimal metadata object for exercising the eligibility predicate on CPU."""

    def __init__(self, shape, dtype):
        self.shape = tuple(shape)
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = SimpleNamespace(type="npu")

    def numel(self) -> int:
        return math.prod(self.shape)


@pytest.fixture
def cpu_rms_norm(monkeypatch):
    """Run production adapters with CPU stand-ins for the two raw NPU kernels."""
    calls = {"forward": [], "backward": []}

    def norm_forward(x, weight, eps, *, with_rstd=False):
        calls["forward"].append({"x": x, "weight": weight, "eps": eps, "with_rstd": with_rstd})
        x_f = x.detach().float()
        inv_rms = torch.rsqrt(x_f.square().mean(-1) + eps)
        out = x_f * inv_rms.unsqueeze(-1)
        if weight is not None:
            out = out * weight.detach().float()
        rstd = inv_rms.reshape(-1) if with_rstd else None
        return out.to(x.dtype), rstd, x

    def norm_backward(out_grad, x, weight, rstd):
        calls["backward"].append({"out_grad": out_grad, "x": x, "weight": weight, "rstd": rstd})
        x_f = x.detach().float()
        w_f = weight.detach().float() if weight is not None else None
        inv_rms = rstd.detach().float().reshape(-1, 1)
        normalized = x_f * inv_rms
        out_grad_f = out_grad.detach().float()
        dy_w = out_grad_f if w_f is None else out_grad_f * w_f
        mean = (dy_w * normalized).mean(-1, keepdim=True)
        grad_x = inv_rms * (dy_w - normalized * mean)
        grad_w = (out_grad_f * normalized).sum(0).to(weight.dtype) if weight is not None else None
        return grad_x.to(x.dtype), grad_w

    fwd_module = ModuleType(_FWD_MODULE)
    fwd_module.norm_forward = norm_forward
    bwd_module = ModuleType(_BWD_MODULE)
    bwd_module.norm_backward = norm_backward
    package = ModuleType("tile_kernels")
    quant = ModuleType("tile_kernels.quant")
    package.quant = quant
    quant.norm_forward_kernel = fwd_module
    quant.norm_backward_kernel = bwd_module
    monkeypatch.setitem(sys.modules, "tile_kernels", package)
    monkeypatch.setitem(sys.modules, "tile_kernels.quant", quant)
    monkeypatch.setitem(sys.modules, _FWD_MODULE, fwd_module)
    monkeypatch.setitem(sys.modules, _BWD_MODULE, bwd_module)
    fwd_asc = ModuleType(_FWD_ASC)
    bwd_asc = ModuleType(_BWD_ASC)
    fwd_asc.get_norm_forward_kernel_asc = lambda: pytest.fail("unexpected Ascend kernel launch")
    bwd_asc.get_norm_backward_kernel_asc = lambda: pytest.fail("unexpected Ascend kernel launch")
    monkeypatch.setitem(sys.modules, _FWD_ASC, fwd_asc)
    monkeypatch.setitem(sys.modules, _BWD_ASC, bwd_asc)

    library = torch.library.Library("torchtitan_npu", "IMPL", "CPU")
    try:
        library.impl("tilelang_rms_norm_fwd", rms_norm._tilelang_rms_norm_fwd)
        library.impl("tilelang_rms_norm_bwd", rms_norm._tilelang_rms_norm_bwd)
        yield SimpleNamespace(run=rms_norm.tilelang_rms_norm, calls=calls)
    finally:
        library._destroy()


@pytest.mark.parametrize(
    ("shape", "dtype", "affine"),
    [
        pytest.param((6, 256), torch.bfloat16, True, id="2d-bf16"),
        pytest.param((2, 3, 256), torch.float32, True, id="3d-fp32"),
        pytest.param((2, 3, 256), torch.bfloat16, False, id="3d-bf16-no-weight"),
    ],
)
def test_tilelang_rms_norm_matches_torch_reference(cpu_rms_norm, shape, dtype, affine):
    generator = torch.Generator().manual_seed(17)
    x = torch.randn(shape, generator=generator, dtype=dtype)
    weight = torch.randn(shape[-1], generator=generator, dtype=dtype) if affine else None
    upstream = torch.randn(shape, generator=generator, dtype=dtype)
    eps = 1e-5

    actual_x = x.clone().requires_grad_()
    actual_w = weight.clone().requires_grad_() if weight is not None else None
    actual = cpu_rms_norm.run(actual_x, actual_w, eps)
    actual.backward(upstream)

    ref_x = x.float().requires_grad_()
    ref_w = weight.float().requires_grad_() if weight is not None else None
    expected = torch.nn.functional.rms_norm(ref_x, (shape[-1],), ref_w, eps)
    expected.backward(upstream.float())

    tol = 2e-2 if dtype is torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, expected.to(dtype), rtol=tol, atol=tol)
    torch.testing.assert_close(actual_x.grad, ref_x.grad.to(dtype), rtol=tol, atol=tol)
    if weight is not None:
        torch.testing.assert_close(actual_w.grad, ref_w.grad.to(dtype), rtol=tol, atol=tol)


def test_tilelang_rms_norm_preserves_fp32_weight_precision(cpu_rms_norm):
    # Both scales round to 1 in BF16. These activations expose the difference even after rounding y and dx.
    x = torch.tensor([2, 3], dtype=torch.bfloat16).repeat(2, 64).requires_grad_()
    weight = torch.tensor([1 + 2**-10, 1 - 2**-10], dtype=torch.float32).repeat(64).requires_grad_()
    upstream = torch.ones_like(x)

    out = cpu_rms_norm.run(x, weight, 1e-5)
    dx, dw = torch.autograd.grad(out, (x, weight), upstream)

    ref_x = x.detach().float().requires_grad_()
    ref_w = weight.detach().requires_grad_()
    expected = torch.nn.functional.rms_norm(ref_x, (128,), ref_w, 1e-5)
    ref_dx, ref_dw = torch.autograd.grad(expected, (ref_x, ref_w), upstream.float())
    torch.testing.assert_close(out, expected.bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(dx, ref_dx.bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(dw, ref_dw, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("dtype", "weight_dtype"),
    [
        pytest.param(torch.bfloat16, torch.float32, id="bf16-fp32"),
        pytest.param(torch.float32, torch.bfloat16, id="fp32-bf16"),
    ],
)
def test_tilelang_rms_norm_adapters_normalize_layout_and_dtypes(cpu_rms_norm, dtype, weight_dtype):
    batch, seq, hidden = 2, 3, 256
    generator = torch.Generator().manual_seed(23)
    x = torch.randn(seq, batch, hidden, generator=generator, dtype=dtype).transpose(0, 1)
    weight = torch.randn(hidden * 2, generator=generator, dtype=weight_dtype)[::2]
    upstream = torch.randn(seq, batch, hidden, generator=generator, dtype=torch.float32).transpose(0, 1)
    assert not x.is_contiguous() and x.stride(-1) == 1
    assert not weight.is_contiguous()
    assert not upstream.is_contiguous()

    out, rstd = rms_norm._run_norm_forward(x, weight, 1e-5)
    grad_x, grad_w = rms_norm._run_norm_backward(upstream, x, weight, rstd)

    forward_call = cpu_rms_norm.calls["forward"][0]
    backward_call = cpu_rms_norm.calls["backward"][0]
    assert forward_call["x"].shape == x.shape and forward_call["x"].stride(-1) == 1
    assert forward_call["weight"].is_contiguous()
    torch.testing.assert_close(forward_call["weight"], weight, rtol=0, atol=0)
    assert forward_call["eps"] == 1e-5 and forward_call["with_rstd"] is True
    assert rstd.shape == (batch * seq,) and rstd.dtype is torch.float32
    assert out.shape == x.shape and out.dtype is x.dtype
    assert backward_call["x"].shape == (batch * seq, hidden)
    assert backward_call["out_grad"].shape == (batch * seq, hidden)
    assert backward_call["out_grad"].dtype is x.dtype
    assert backward_call["weight"].is_contiguous()
    torch.testing.assert_close(backward_call["weight"], weight, rtol=0, atol=0)
    assert backward_call["rstd"].shape == (batch * seq,)
    assert backward_call["rstd"].dtype is torch.float32 and backward_call["rstd"].is_contiguous()
    assert grad_x.shape == x.shape and grad_x.dtype is x.dtype
    assert grad_w.shape == weight.shape and grad_w.dtype is weight.dtype


def test_tilelang_rms_norm_meta_infers_forward_and_backward(monkeypatch):
    monkeypatch.setattr(rms_norm, "_load_tilelang_norm", lambda: pytest.fail("unexpected runtime kernel import"))
    x = torch.empty(2, 3, 256, device="meta", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.empty(256, device="meta", dtype=torch.float32, requires_grad=True)

    out, rstd = rms_norm.tilelang_rms_norm_fwd_op(x, weight, 1e-5)
    grad_x, grad_w = torch.autograd.grad(out.sum(), (x, weight))

    assert out.shape == x.shape and out.dtype == x.dtype
    assert rstd.shape == (6,) and rstd.dtype is torch.float32
    assert not rstd.requires_grad
    assert grad_x.shape == x.shape and grad_w.shape == weight.shape
    assert grad_x.dtype == x.dtype and grad_w.dtype == weight.dtype

    out_none, _ = rms_norm.tilelang_rms_norm_fwd_op(x, None, 1e-5)
    (grad_x_none,) = torch.autograd.grad(out_none.sum(), (x,))
    assert grad_x_none.shape == x.shape


def test_tilelang_rms_norm_meta_returns_contiguous_strides_for_transposed_input():
    x = torch.empty(3, 2, 256, device="meta", dtype=torch.bfloat16).transpose(0, 1)
    assert x.stride() == (256, 512, 1)

    out, rstd = rms_norm.tilelang_rms_norm_fwd_op(x, None, 1e-5)
    grad_x, _ = rms_norm.tilelang_rms_norm_bwd_op(torch.ones_like(out), x, None, rstd)

    assert out.stride() == (768, 256, 1)
    assert grad_x.stride() == (768, 256, 1)


@pytest.mark.parametrize("missing_module", [_FWD_ASC, _BWD_ASC], ids=["forward", "backward"])
def test_tilelang_rms_norm_rejects_missing_ascend_backend(cpu_rms_norm, monkeypatch, missing_module):
    monkeypatch.setitem(sys.modules, missing_module, None)
    monkeypatch.setattr(rms_norm, "_is_nd_format", lambda x: True)
    x = _FakeNPUTensor((2, 128), torch.bfloat16)

    assert not rms_norm.can_use_tilelang_rms_norm(x)
    assert missing_module in rms_norm.tilelang_rms_norm_unavailable_reason(x)
    assert not cpu_rms_norm.calls["forward"]


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        pytest.param((6, 128), torch.bfloat16, id="2d-bf16"),
        pytest.param((2, 3, 7168), torch.float32, id="3d-max-hidden-fp32"),
    ],
)
def test_can_use_tilelang_rms_norm_accepts_supported_inputs(monkeypatch, shape, dtype):
    monkeypatch.setattr(rms_norm, "_is_nd_format", lambda x: True)
    monkeypatch.setattr(rms_norm, "_load_tilelang_norm", lambda: (object(), object()))

    assert rms_norm.can_use_tilelang_rms_norm(_FakeNPUTensor(shape, dtype))


@pytest.mark.parametrize(
    ("shape", "dtype", "reason"),
    [
        pytest.param((4, 128), torch.float16, "dtype", id="fp16"),
        pytest.param((4, 128), torch.int32, "dtype", id="int32"),
        pytest.param((128,), torch.bfloat16, "rank", id="1d"),
        pytest.param((2, 3, 4, 128), torch.bfloat16, "rank", id="4d"),
        pytest.param((0, 128), torch.bfloat16, "empty", id="zero-tokens"),
        pytest.param((4, 0), torch.bfloat16, "empty", id="zero-hidden"),
        pytest.param((4, 64), torch.bfloat16, "hidden", id="hidden-below-align"),
        pytest.param((4, 7296), torch.bfloat16, "hidden", id="hidden-too-large"),
        pytest.param((4, 256), torch.bfloat16, "format", id="non-nd-format"),
    ],
)
def test_can_use_tilelang_rms_norm_rejects_ineligible_inputs(monkeypatch, shape, dtype, reason):
    monkeypatch.setattr(rms_norm, "_is_nd_format", lambda x: reason != "format")
    monkeypatch.setattr(rms_norm, "_load_tilelang_norm", lambda: pytest.fail("unexpected runtime kernel import"))

    x = _FakeNPUTensor(shape, dtype)
    assert not rms_norm.can_use_tilelang_rms_norm(x)
    assert reason in rms_norm.tilelang_rms_norm_unavailable_reason(x)


def test_is_nd_format_requires_nd_layout(monkeypatch):
    torch_npu = ModuleType("torch_npu")
    torch_npu.get_npu_format = lambda x: 3
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)

    assert not rms_norm._is_nd_format(_FakeNPUTensor((4, 128), torch.bfloat16))
    torch_npu.get_npu_format = lambda x: rms_norm._ACL_FORMAT_ND
    assert rms_norm._is_nd_format(_FakeNPUTensor((4, 128), torch.bfloat16))


def test_tilelang_norm_probe_and_strict_call_do_not_announce_fallback(monkeypatch, caplog):
    for name in ("tile_kernels", "tile_kernels.quant", _FWD_MODULE, _BWD_MODULE):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setitem(sys.modules, "tile_kernels", None)
    monkeypatch.setattr(rms_norm, "_is_nd_format", lambda x: True)
    x = _FakeNPUTensor((2, 128), torch.bfloat16)

    with caplog.at_level(logging.WARNING):
        assert not rms_norm.can_use_tilelang_rms_norm(x)
        assert "ModuleNotFoundError" in rms_norm.tilelang_rms_norm_unavailable_reason(x)
        with pytest.raises(RuntimeError, match=r"requires the installed tile_kernels.*ModuleNotFoundError"):
            rms_norm._require_tilelang_norm()

    assert "falling back to AscendC RMSNorm" not in caplog.text
