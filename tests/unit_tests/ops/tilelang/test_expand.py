# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Check the mHC expand adapters and their registered autograd formula on CPU."""

import sys
from types import ModuleType

import pytest
import torch

from torchtitan_npu.ops.tilelang import expand

_KERNEL_MODULE = "tile_kernels.mhc.expand_kernel"


@pytest.fixture(autouse=True)
def clear_expand_cache():
    loader = expand._load_expand
    loader.cache_clear()
    yield
    loader.cache_clear()


@pytest.fixture
def cpu_expand(monkeypatch):
    """Run the production adapters with CPU stand-ins for the two raw NPU kernels."""

    def forward(*, x, **kwargs):
        assert kwargs.keys() == {"o"}
        output = kwargs["o"]
        assert x.shape == (6, 128) and output.shape == (6, 4, 128)
        assert x.dtype == output.dtype == torch.bfloat16
        assert x.is_contiguous() and output.is_contiguous()
        output.copy_(x.unsqueeze(1))

    def backward(*, o_grad, x_grad):
        assert o_grad.shape == (6, 4, 128) and x_grad.shape == (6, 128)
        assert o_grad.dtype == x_grad.dtype == torch.bfloat16
        assert o_grad.is_contiguous() and x_grad.is_contiguous()
        x_grad.copy_(o_grad.float().sum(dim=1))

    kernels = ModuleType(_KERNEL_MODULE)
    kernels.expand_to_mhc_fwd = forward
    kernels.expand_to_mhc_bwd = backward
    monkeypatch.setitem(sys.modules, _KERNEL_MODULE, kernels)
    library = torch.library.Library("torchtitan_npu", "IMPL", "CPU")
    try:
        library.impl("tilelang_expand_to_mhc_fwd", expand._expand_fwd)
        library.impl("tilelang_expand_to_mhc_bwd", expand._expand_bwd)
        yield expand.tilelang_expand_to_mhc
    finally:
        library._destroy()


@pytest.mark.parametrize("zero_stride", [False, True], ids=["transposed", "broadcast"])
def test_expand_matches_repeat_with_noncontiguous_gradients(cpu_expand, zero_stride):
    generator = torch.Generator().manual_seed(13)
    x = torch.randn(2, 3, 128, generator=generator, dtype=torch.bfloat16, requires_grad=True)
    ref = x.detach().clone().requires_grad_()
    upstream = torch.randn(2, 3, 128, 4, generator=generator, dtype=x.dtype).transpose(-1, -2)
    if zero_stride:
        upstream = upstream[:, :, :1].expand_as(upstream)
    assert not upstream.is_contiguous()

    actual = cpu_expand(x, 4)
    expected = ref.unsqueeze(2).repeat(1, 1, 4, 1)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(x.grad, ref.grad, rtol=0, atol=0)


def test_expand_autograd_registration(cpu_expand):
    # PyTorch's autograd registration checker only supports CPU, CUDA and XPU.
    x = torch.ones(2, 3, 128, dtype=torch.bfloat16, requires_grad=True)

    torch.library.opcheck(cpu_expand, (x, 4), test_utils=("test_autograd_registration",))


def test_expand_meta_infers_forward_and_backward_without_tile_kernels(monkeypatch):
    monkeypatch.setattr(expand, "_load_expand", lambda: pytest.fail("unexpected runtime kernel import"))
    x = torch.empty(2, 5, 512, device="meta", dtype=torch.bfloat16, requires_grad=True)

    out = expand.tilelang_expand_to_mhc(x, 4)
    (grad,) = torch.autograd.grad(out.sum(), x)

    assert out.shape == (2, 5, 4, 512)
    assert grad.shape == x.shape
    assert out.dtype == grad.dtype == x.dtype
    assert out.device == grad.device == x.device


def test_expand_requires_tile_kernels(monkeypatch):
    monkeypatch.delitem(sys.modules, _KERNEL_MODULE, raising=False)
    monkeypatch.delitem(sys.modules, "tile_kernels.mhc", raising=False)
    monkeypatch.setitem(sys.modules, "tile_kernels", None)

    with pytest.raises(RuntimeError, match="requires the installed tile_kernels") as error:
        expand._load_expand()
    assert _KERNEL_MODULE in str(error.value)


@pytest.mark.parametrize("missing", ["expand_to_mhc_fwd", "expand_to_mhc_bwd"])
def test_expand_reports_missing_kernel_symbol(monkeypatch, missing):
    kernels = ModuleType(_KERNEL_MODULE)
    kernels.expand_to_mhc_fwd = kernels.expand_to_mhc_bwd = object()
    delattr(kernels, missing)
    monkeypatch.setitem(sys.modules, _KERNEL_MODULE, kernels)

    with pytest.raises(RuntimeError, match="does not provide") as error:
        expand._load_expand()
    assert f"{_KERNEL_MODULE}.{missing}" in str(error.value)


@pytest.mark.parametrize(
    ("shape", "dtype", "hc_mult", "message"),
    [
        pytest.param((2, 128), torch.bfloat16, 4, "contiguous BF16", id="rank"),
        pytest.param((2, 3, 128), torch.float32, 4, "contiguous BF16", id="dtype"),
        pytest.param((2, 3, 128), torch.bfloat16, 2, "hc_mult=4", id="branches"),
        pytest.param((2, 3, 192), torch.bfloat16, 4, "divisible by 128", id="hidden"),
    ],
)
def test_expand_meta_rejects_invalid_inputs(shape, dtype, hc_mult, message):
    x = torch.empty(shape, device="meta", dtype=dtype)

    with pytest.raises(ValueError, match=message):
        expand.tilelang_expand_to_mhc(x, hc_mult)


def test_expand_meta_rejects_noncontiguous_input():
    x = torch.empty(3, 2, 128, dtype=torch.bfloat16, device="meta").transpose(0, 1)

    with pytest.raises(ValueError, match="contiguous"):
        expand.tilelang_expand_to_mhc(x, 4)


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        pytest.param((2, 3, 128), torch.bfloat16, id="rank"),
        pytest.param((2, 3, 2, 128), torch.bfloat16, id="branches"),
        pytest.param((2, 3, 4, 128), torch.float32, id="dtype"),
    ],
)
def test_expand_backward_meta_rejects_invalid_gradient(shape, dtype):
    grad = torch.empty(shape, device="meta", dtype=dtype)

    with pytest.raises(ValueError, match="expand backward"):
        expand._tilelang_expand_to_mhc_bwd(grad)
