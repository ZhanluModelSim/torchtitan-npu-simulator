# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Check V4.1 HcPre adapters and autograd with CPU stand-ins for the raw NPU kernels."""

import sys
import types
from unittest.mock import Mock

import pytest
import torch

from torchtitan_npu.models.deepseek_v4_1.mhc import HcPre
from torchtitan_npu.ops.tilelang import mhc_pre_v41 as v41

_ADAPTER_LOADERS = (
    v41._load_reduce_rmsnorm_v41,
    v41._load_split_bwd_v41,
    v41._load_apply_bwd_v41,
    v41._load_sinkhorn_v41,
    v41._load_sinkhorn_bwd_v41,
)
_NORM_MODULE = "tile_kernels.mhc.norm_fn_kernel"


@pytest.fixture(autouse=True)
def clear_adapter_caches():
    for loader in _ADAPTER_LOADERS:
        loader.cache_clear()
    yield
    for loader in _ADAPTER_LOADERS:
        loader.cache_clear()


def _install_fake_kernel(monkeypatch, module_name, kernel_name, kernel):
    """Expose one fake kernel through the ``tile_kernels`` import path."""
    monkeypatch.setitem(sys.modules, "tile_kernels", types.ModuleType("tile_kernels"))
    monkeypatch.setitem(sys.modules, "tile_kernels.mhc", types.ModuleType("tile_kernels.mhc"))
    module = types.ModuleType(module_name)
    setattr(module, kernel_name, kernel)
    monkeypatch.setitem(sys.modules, module_name, module)


def _install_cpu_reduce_kernels(monkeypatch, *, tokens, width, norm_eps):
    """Emulate the single-split, single-group mHC4 raw kernels and record backward calls."""

    def forward(*, out_mul_splitted, sqrsum_splitted, out_mul, sqrsum, out, rms_group_size, rms_eps, n_splits):
        assert (rms_group_size, rms_eps, n_splits) == (width, norm_eps, 1)
        assert out_mul_splitted.shape == (1, tokens, 1, 24)
        assert sqrsum_splitted.shape == (1, tokens, 1)
        assert out_mul.shape == (tokens, 1, 24) and sqrsum.shape == (tokens, 1)
        assert out.shape == (tokens, 24)
        for tensor in (out_mul_splitted, sqrsum_splitted, out_mul, sqrsum, out):
            assert tensor.dtype == torch.float32 and tensor.is_contiguous()
        out_mul.copy_(out_mul_splitted.sum(0))
        sqrsum.copy_(sqrsum_splitted.sum(0))
        out.copy_(out_mul.squeeze(1) * torch.rsqrt(sqrsum / rms_group_size + rms_eps))

    def backward(*, out_grad, out_mul, sqrsum, out_mul_grad, sqrsum_grad, rms_group_size, rms_eps):
        assert (rms_group_size, rms_eps) == (width, norm_eps)
        assert out_grad.shape == (tokens, 24)
        assert out_mul_grad.shape == out_mul.shape == (tokens, 1, 24)
        assert sqrsum_grad.shape == sqrsum.shape == (tokens, 1)
        for tensor in (out_grad, out_mul, sqrsum, out_mul_grad, sqrsum_grad):
            assert tensor.dtype == torch.float32 and tensor.is_contiguous()
        inv_rms = torch.rsqrt(sqrsum / rms_group_size + rms_eps)
        out_mul_grad.copy_((out_grad * inv_rms).unsqueeze(1))
        dot = (out_grad * out_mul.squeeze(1)).sum(-1, keepdim=True)
        sqrsum_grad.copy_(-0.5 * dot * inv_rms.pow(3) / rms_group_size)

    kernels = types.ModuleType(_NORM_MODULE)
    kernels.mhc_reduce_partials_and_rmsnorm_fwd = forward
    kernels.mhc_reduce_partials_and_rmsnorm_bwd = Mock(wraps=backward)
    monkeypatch.setitem(sys.modules, _NORM_MODULE, kernels)
    return kernels.mhc_reduce_partials_and_rmsnorm_bwd


@pytest.mark.parametrize("scale", [0.5, 1e-10], ids=["normal", "near-epsilon"])
def test_reduce_rmsnorm_matches_normalize_then_project(monkeypatch, scale):
    """Emulate just the raw kernels and check both input paths against dense autograd."""
    batch, seq, hidden = 2, 32, 64
    tokens, width = batch * seq, 4 * hidden
    norm_eps = 1e-20
    generator = torch.Generator().manual_seed(19)
    x = (torch.randn(batch, seq, 4, hidden, generator=generator) * scale).bfloat16()
    weight = torch.randn(24, width, generator=generator) / width**0.5
    upstream = torch.randn(batch, 24, seq, generator=generator).transpose(1, 2)
    _install_cpu_reduce_kernels(monkeypatch, tokens=tokens, width=width, norm_eps=norm_eps)

    mixes, logits, sqr_sum = v41._reduce_rmsnorm_v41(x, weight, norm_eps)
    grad_x, grad_weight = v41._reduce_rmsnorm_bwd_v41(upstream, x, weight, logits, sqr_sum, norm_eps)

    x_ref = x.float().requires_grad_()
    weight_ref = weight.clone().requires_grad_()
    normalized = torch.nn.functional.rms_norm(x_ref.flatten(2), (width,), eps=norm_eps)
    expected = torch.nn.functional.linear(normalized, weight_ref)
    expected_x, expected_weight = torch.autograd.grad(expected, (x_ref, weight_ref), upstream)
    torch.testing.assert_close(mixes, expected)
    torch.testing.assert_close(grad_weight, expected_weight)
    torch.testing.assert_close(grad_x * scale, expected_x * scale)


def test_hc_pre_backward_composition_matches_reference(monkeypatch):
    """Run the real backward composition with CPU derivatives at the device boundaries."""
    batch, seq, hidden = 2, 32, 64
    eps, norm_eps, iters = 1e-6, 1e-20, 3
    generator = torch.Generator().manual_seed(27)
    reference = HcPre.Config(dim=hidden, hc_eps=eps, norm_eps=norm_eps, sinkhorn_iters=iters).build()
    weight, scale, base = reference.hc_fn, reference.hc_scale, reference.hc_base
    with torch.no_grad():
        weight.normal_(std=(4 * hidden) ** -0.5, generator=generator)
        scale.copy_(torch.tensor([0.7, -0.4, 0.6]))
        base.normal_(std=0.1, generator=generator)
    x = torch.randn(batch, seq, 4, hidden, generator=generator, dtype=torch.bfloat16, requires_grad=True)
    pre_mix = torch.randn(batch, seq, 4, generator=generator).softmax(-1).requires_grad_()
    outputs = reference(x, pre_mix)
    upstream = tuple(torch.randn(t.shape, dtype=t.dtype, generator=generator) for t in outputs)
    expected = torch.autograd.grad(outputs, (x, pre_mix, weight, scale, base), upstream)

    reduce_bwd = _install_cpu_reduce_kernels(monkeypatch, tokens=batch * seq, width=4 * hidden, norm_eps=norm_eps)
    with torch.no_grad():
        mixes, logits, sqr_sum = v41._reduce_rmsnorm_v41(x, weight, norm_eps)
        post = (2 * torch.sigmoid(mixes[..., 4:8] * scale[1] + base[4:8])).unsqueeze(-1)
        sinkhorn_in = (mixes[..., 8:] * scale[2] + base[8:]).unflatten(-1, (4, 4))

    def apply_bwd(grad, residual, mix):
        dy = grad.float().unsqueeze(-2)
        return (dy * mix.unsqueeze(-1)).to(residual.dtype), (dy * residual.float()).sum(-1)

    def sinkhorn_bwd(grad, source, repeat, hc_eps):
        assert (repeat, hc_eps) == (iters, eps)
        source = source.detach().requires_grad_()
        matrix = source.softmax(-1) + hc_eps
        for step in range(2 * repeat - 1):
            dim = -2 if step % 2 == 0 else -1
            matrix = matrix / (matrix.sum(dim, keepdim=True) + hc_eps)
        return torch.autograd.grad(matrix, source, grad)[0]

    def split_bwd(d_pre, d_post, d_comb, inputs, post_mix, scales, bias, post_mult):
        pre = torch.sigmoid(inputs[..., :4] * scales[0] + bias[:4])
        post_value = post_mix.squeeze(-1)
        parts = (d_pre * pre * (1 - pre), d_post * post_value * (1 - post_value / post_mult), d_comb.flatten(2))
        d_scale = torch.stack([(g * m).sum() for g, m in zip(parts, inputs.split((4, 4, 16), -1), strict=True)])
        d_mixes = torch.cat([g * s for g, s in zip(parts, scales, strict=True)], -1)
        return d_mixes, d_scale, torch.cat(parts, -1).sum((0, 1))

    monkeypatch.setattr(v41, "_load_apply_bwd_v41", lambda: apply_bwd)
    monkeypatch.setattr(v41, "_load_sinkhorn_bwd_v41", lambda: sinkhorn_bwd)
    monkeypatch.setattr(v41, "_load_split_bwd_v41", lambda: split_bwd)

    # Call the decorated implementation directly to bypass NPU-only dispatch on CPU.
    actual = v41.tilelang_mhc_pre_v41_bwd_op._init_fn(
        *upstream, x, logits, sqr_sum, mixes, post, sinkhorn_in, weight, scale, base, pre_mix, eps, norm_eps, iters
    )

    reduce_bwd.assert_called_once()
    # Apply rounds its direct contribution to BF16 before the FP32 RMS gradient is added.
    assert actual[0].shape == x.shape
    assert actual[0].dtype == x.dtype
    error = torch.linalg.vector_norm(actual[0].float() - expected[0].float())
    assert error < 5e-3 * torch.linalg.vector_norm(expected[0].float())
    torch.testing.assert_close(actual[1:], expected[1:])


@pytest.mark.parametrize("missing", ["mhc_reduce_partials_and_rmsnorm_fwd", "mhc_reduce_partials_and_rmsnorm_bwd"])
def test_reduce_rmsnorm_reports_missing_symbol(monkeypatch, missing):
    kernels = types.ModuleType(_NORM_MODULE)
    kernels.mhc_reduce_partials_and_rmsnorm_fwd = kernels.mhc_reduce_partials_and_rmsnorm_bwd = object()
    delattr(kernels, missing)
    monkeypatch.setitem(sys.modules, _NORM_MODULE, kernels)

    with pytest.raises(RuntimeError, match="does not provide") as error:
        v41._load_reduce_rmsnorm_v41()
    assert f"{_NORM_MODULE}.{missing}" in str(error.value)


def test_split_bwd_adapter_passes_kernel_operands_and_restores_shape(monkeypatch):
    seen = {}
    zero_filled = {}

    def fake_kernel(**kwargs):
        seen.update(kwargs)
        zero_filled["input_mixes_grad"] = torch.count_nonzero(kwargs["input_mixes_grad"]).item() == 0
        zero_filled["mhc_scale_grad"] = torch.count_nonzero(kwargs["mhc_scale_grad"]).item() == 0
        zero_filled["mhc_base_grad"] = torch.count_nonzero(kwargs["mhc_base_grad"]).item() == 0
        kwargs["input_mixes_grad"].fill_(1.5)
        kwargs["mhc_scale_grad"].copy_(torch.tensor([2.0, 3.0, 4.0]))
        kwargs["mhc_base_grad"].fill_(5.0)

    _install_fake_kernel(
        monkeypatch,
        "tile_kernels.mhc.pre_split_mixes_kernel",
        "mhc_pre_split_mixes_bwd",
        fake_kernel,
    )
    batch, seq, hc_mult = 2, 32, 4
    total_mix = 2 * hc_mult + hc_mult * hc_mult
    tokens = batch * seq
    pre_grad = torch.randn(batch, seq, hc_mult, 1)
    post_grad = torch.randn(batch, seq, hc_mult, 1)
    comb_grad = torch.randn(batch, seq, hc_mult, hc_mult)
    input_mixes = torch.randn(batch, seq, total_mix)
    post_mix = torch.randn(batch, seq, hc_mult, 1)
    hc_scale = torch.randn(3)
    hc_base = torch.randn(total_mix)

    grad_mixes, grad_scale, grad_base = v41._load_split_bwd_v41()(
        pre_grad,
        post_grad,
        comb_grad,
        input_mixes,
        post_mix,
        hc_scale,
        hc_base,
        2.0,
    )

    assert set(seen) == {
        "pre_layer_mix_grad",
        "post_layer_mix_grad",
        "comb_res_mix_grad",
        "input_mixes",
        "post_layer_mix",
        "mhc_scale",
        "mhc_base",
        "input_mixes_grad",
        "mhc_scale_grad",
        "mhc_base_grad",
        "mhc_post_mult_value",
    }
    expected_shapes = {
        "pre_layer_mix_grad": (tokens, hc_mult),
        "post_layer_mix_grad": (tokens, hc_mult),
        "comb_res_mix_grad": (tokens, hc_mult * hc_mult),
        "input_mixes": (tokens, total_mix),
        "post_layer_mix": (tokens, hc_mult),
        "mhc_scale": (3,),
        "mhc_base": (total_mix,),
        "input_mixes_grad": (tokens, total_mix),
        "mhc_scale_grad": (3,),
        "mhc_base_grad": (total_mix,),
    }
    for name, shape in expected_shapes.items():
        tensor = seen[name]
        assert tensor.shape == shape, name
        assert tensor.dtype is torch.float32, name
        assert tensor.is_contiguous(), name
    assert isinstance(seen["mhc_post_mult_value"], float)
    assert seen["mhc_post_mult_value"] == 2.0
    assert all(zero_filled.values())

    assert grad_mixes.shape == (batch, seq, total_mix)
    torch.testing.assert_close(grad_mixes, torch.full_like(grad_mixes, 1.5))
    torch.testing.assert_close(grad_scale, torch.tensor([2.0, 3.0, 4.0]))
    torch.testing.assert_close(grad_base, torch.full((total_mix,), 5.0))


def test_split_bwd_adapter_casts_bf16_non_contiguous_inputs(monkeypatch):
    seen = {}

    def fake_kernel(**kwargs):
        seen.update(kwargs)

    _install_fake_kernel(
        monkeypatch,
        "tile_kernels.mhc.pre_split_mixes_kernel",
        "mhc_pre_split_mixes_bwd",
        fake_kernel,
    )
    batch, seq, hc_mult = 2, 32, 4
    total_mix = 2 * hc_mult + hc_mult * hc_mult
    tokens = batch * seq

    def non_contiguous_bf16(*shape):
        # Store [seq, batch, ...] so the model-shaped transposed view is
        # non-contiguous and triggers both the .float() and .contiguous() casts.
        stored = torch.randn(shape[1], shape[0], *shape[2:], dtype=torch.bfloat16)
        return stored.transpose(0, 1)

    pre_grad = non_contiguous_bf16(batch, seq, hc_mult, 1)
    post_grad = non_contiguous_bf16(batch, seq, hc_mult, 1)
    comb_grad = non_contiguous_bf16(batch, seq, hc_mult, hc_mult)
    input_mixes = non_contiguous_bf16(batch, seq, total_mix)
    post_mix = non_contiguous_bf16(batch, seq, hc_mult, 1)
    hc_scale = torch.randn(3, dtype=torch.bfloat16)
    hc_base = torch.randn(total_mix, dtype=torch.bfloat16)
    assert input_mixes.dtype is torch.bfloat16
    assert not input_mixes.is_contiguous()

    v41._load_split_bwd_v41()(
        pre_grad,
        post_grad,
        comb_grad,
        input_mixes,
        post_mix,
        hc_scale,
        hc_base,
        2.0,
    )

    for name, expected_shape in {
        "pre_layer_mix_grad": (tokens, hc_mult),
        "post_layer_mix_grad": (tokens, hc_mult),
        "comb_res_mix_grad": (tokens, hc_mult * hc_mult),
        "input_mixes": (tokens, total_mix),
        "post_layer_mix": (tokens, hc_mult),
        "mhc_scale": (3,),
        "mhc_base": (total_mix,),
    }.items():
        tensor = seen[name]
        assert tensor.shape == expected_shape, name
        assert tensor.dtype is torch.float32, name
        assert tensor.is_contiguous(), name

    torch.testing.assert_close(seen["input_mixes"], input_mixes.reshape(tokens, total_mix).float(), rtol=0, atol=0)
    torch.testing.assert_close(seen["pre_layer_mix_grad"], pre_grad.reshape(tokens, hc_mult).float(), rtol=0, atol=0)
    torch.testing.assert_close(seen["mhc_scale"], hc_scale.reshape(-1).float(), rtol=0, atol=0)
    torch.testing.assert_close(seen["mhc_base"], hc_base.reshape(-1).float(), rtol=0, atol=0)


def test_split_bwd_rejects_non_mhc4(monkeypatch):
    calls = []

    def fake_kernel(**kwargs):
        calls.append(kwargs)

    _install_fake_kernel(
        monkeypatch,
        "tile_kernels.mhc.pre_split_mixes_kernel",
        "mhc_pre_split_mixes_bwd",
        fake_kernel,
    )
    hc_mult = 3
    total_mix = 2 * hc_mult + hc_mult * hc_mult
    with pytest.raises(RuntimeError, match="mhc_mult=4"):
        v41._load_split_bwd_v41()(
            torch.zeros(1, 64, hc_mult, 1),
            torch.zeros(1, 64, hc_mult, 1),
            torch.zeros(1, 64, hc_mult, hc_mult),
            torch.zeros(1, 64, total_mix),
            torch.zeros(1, 64, hc_mult, 1),
            torch.zeros(3),
            torch.zeros(total_mix),
            2.0,
        )
    assert calls == []


def test_split_bwd_requires_64_token_blocks(monkeypatch):
    calls = []

    def fake_kernel(**kwargs):
        calls.append(kwargs)

    _install_fake_kernel(
        monkeypatch,
        "tile_kernels.mhc.pre_split_mixes_kernel",
        "mhc_pre_split_mixes_bwd",
        fake_kernel,
    )
    hc_mult = 4
    total_mix = 2 * hc_mult + hc_mult * hc_mult
    with pytest.raises(RuntimeError, match="multiple of 64"):
        v41._load_split_bwd_v41()(
            torch.zeros(1, 63, hc_mult, 1),
            torch.zeros(1, 63, hc_mult, 1),
            torch.zeros(1, 63, hc_mult, hc_mult),
            torch.zeros(1, 63, total_mix),
            torch.zeros(1, 63, hc_mult, 1),
            torch.zeros(3),
            torch.zeros(total_mix),
            2.0,
        )
    assert calls == []


def test_apply_bwd_adapter_casts_operands_and_zero_fills_x_grad(monkeypatch):
    seen = {}
    zero_filled = {}

    def fake_kernel(**kwargs):
        seen.update(kwargs)
        zero_filled["x_grad"] = torch.count_nonzero(kwargs["x_grad"]).item() == 0
        kwargs["x_grad"].fill_(1.25)
        tokens, heads = kwargs["x"].shape[:2]
        return torch.full((tokens, heads), 0.75, dtype=torch.float32, device=kwargs["x"].device)

    _install_fake_kernel(
        monkeypatch,
        "tile_kernels.mhc.pre_apply_mix_kernel",
        "mhc_pre_apply_mix_bwd",
        fake_kernel,
    )
    batch, seq, heads, hidden = 2, 3, 4, 8
    tokens = batch * seq
    x = torch.randn(batch, seq, heads, hidden)
    mix = torch.randn(batch, seq, heads)
    o_grad = torch.randn(batch, seq, hidden)

    x_grad, mix_grad = v41._load_apply_bwd_v41()(o_grad, x, mix)

    assert set(seen) == {"o_grad", "x", "mix", "x_grad"}
    expected = {
        "o_grad": ((tokens, hidden), torch.bfloat16),
        "x": ((tokens, heads, hidden), torch.bfloat16),
        "mix": ((tokens, heads), torch.float32),
        "x_grad": ((tokens, heads, hidden), torch.bfloat16),
    }
    for name, (shape, dtype) in expected.items():
        tensor = seen[name]
        assert tensor.shape == shape, name
        assert tensor.dtype is dtype, name
        assert tensor.is_contiguous(), name
    assert all(zero_filled.values())

    assert x_grad.shape == (batch, seq, heads, hidden)
    assert x_grad.dtype is torch.bfloat16
    torch.testing.assert_close(x_grad, torch.full_like(x_grad, 1.25))
    assert mix_grad.shape == (batch, seq, heads)
    assert mix_grad.dtype is torch.float32
    torch.testing.assert_close(mix_grad, torch.full_like(mix_grad, 0.75))


def test_sinkhorn_adapter_casts_input_and_restores_shape(monkeypatch):
    seen = {}

    def fake_kernel(*, comb_res_mix, comb_res_mix_out, repeat, eps):
        seen.update(source=comb_res_mix, out=comb_res_mix_out, repeat=repeat, eps=eps)
        comb_res_mix_out.fill_(0.25)

    _install_fake_kernel(
        monkeypatch,
        "tile_kernels.mhc.sinkhorn_kernel",
        "mhc_sinkhorn_fwd",
        fake_kernel,
    )
    batch, seq, heads = 2, 3, 4
    generator = torch.Generator().manual_seed(0)
    comb = torch.randn(seq, batch, heads, heads, dtype=torch.bfloat16, generator=generator).transpose(0, 1)
    assert not comb.is_contiguous()

    result = v41._load_sinkhorn_v41()(comb, 7, 1e-6)

    tokens = batch * seq
    source = seen["source"]
    assert source.shape == (tokens, heads, heads)
    assert source.dtype is torch.float32
    assert source.is_contiguous()
    torch.testing.assert_close(source, comb.reshape(tokens, heads, heads).float(), rtol=0, atol=0)
    out = seen["out"]
    assert out.shape == (tokens, heads, heads)
    assert out.dtype is torch.float32
    assert out.is_contiguous()
    assert isinstance(seen["repeat"], int) and seen["repeat"] == 7
    assert isinstance(seen["eps"], float) and seen["eps"] == 1e-6
    assert result.shape == (batch, seq, heads, heads)
    assert result.dtype is torch.float32
    torch.testing.assert_close(result, torch.full_like(result, 0.25))


def test_sinkhorn_adapter_isolates_contiguous_input_from_kernel_writes(monkeypatch):
    def fake_kernel(*, comb_res_mix, comb_res_mix_out, repeat, eps):
        del repeat, eps
        comb_res_mix.fill_(9.0)
        comb_res_mix_out.fill_(0.5)

    _install_fake_kernel(
        monkeypatch,
        "tile_kernels.mhc.sinkhorn_kernel",
        "mhc_sinkhorn_fwd",
        fake_kernel,
    )
    generator = torch.Generator().manual_seed(0)
    comb = torch.randn(1, 64, 4, 4, generator=generator)
    before = comb.clone()

    result = v41._load_sinkhorn_v41()(comb, 20, 1e-6)

    torch.testing.assert_close(comb, before, rtol=0, atol=0)
    assert result.shape == comb.shape
    torch.testing.assert_close(result, torch.full_like(result, 0.5))


def test_sinkhorn_bwd_adapter_passes_pre_sinkhorn_logits_and_restores_shape(monkeypatch):
    seen = {}

    def fake_kernel(*, grad_output, x, grad_input, repeat, eps):
        seen.update(grad_output=grad_output, x=x, grad_input=grad_input, repeat=repeat, eps=eps)
        grad_input.fill_(1.75)

    _install_fake_kernel(
        monkeypatch,
        "tile_kernels.mhc.sinkhorn_kernel",
        "mhc_sinkhorn_bwd",
        fake_kernel,
    )
    batch, seq, heads = 2, 3, 4
    generator = torch.Generator().manual_seed(0)
    grad_output = torch.randn(seq, batch, heads, heads, dtype=torch.bfloat16, generator=generator).transpose(0, 1)
    sinkhorn_in = torch.randn(batch, seq, heads, heads, dtype=torch.float32, generator=generator)
    assert not grad_output.is_contiguous()

    result = v41._load_sinkhorn_bwd_v41()(grad_output, sinkhorn_in, 20, 1e-6)

    tokens = batch * seq
    expected_shapes = {
        "grad_output": (tokens, heads, heads),
        "x": (tokens, heads, heads),
        "grad_input": (tokens, heads, heads),
    }
    for name, shape in expected_shapes.items():
        tensor = seen[name]
        assert tensor.shape == shape, name
        assert tensor.dtype is torch.float32, name
        assert tensor.is_contiguous(), name
    torch.testing.assert_close(seen["grad_output"], grad_output.reshape(tokens, heads, heads).float(), rtol=0, atol=0)
    torch.testing.assert_close(seen["x"], sinkhorn_in.reshape(tokens, heads, heads), rtol=0, atol=0)
    assert isinstance(seen["repeat"], int) and seen["repeat"] == 20
    assert isinstance(seen["eps"], float) and seen["eps"] == 1e-6
    assert result.shape == (batch, seq, heads, heads)
    assert result.dtype is torch.float32
    torch.testing.assert_close(result, torch.full_like(result, 1.75))


def test_sinkhorn_adapters_reject_non_mhc4(monkeypatch):
    calls = []

    def fake_kernel(**kwargs):
        calls.append(kwargs)

    _install_fake_kernel(monkeypatch, "tile_kernels.mhc.sinkhorn_kernel", "mhc_sinkhorn_fwd", fake_kernel)
    with pytest.raises(RuntimeError, match="mhc_mult=4"):
        v41._load_sinkhorn_v41()(torch.zeros(1, 4, 3, 3), 20, 1e-6)

    _install_fake_kernel(monkeypatch, "tile_kernels.mhc.sinkhorn_kernel", "mhc_sinkhorn_bwd", fake_kernel)
    with pytest.raises(RuntimeError, match="mhc_mult=4"):
        v41._load_sinkhorn_bwd_v41()(torch.zeros(1, 4, 3, 3), torch.zeros(1, 4, 3, 3), 20, 1e-6)
    assert calls == []


def test_sinkhorn_adapters_reject_invalid_shape_or_nonpositive_repeat(monkeypatch):
    calls = []

    def fake_kernel(**kwargs):
        calls.append(kwargs)

    _install_fake_kernel(monkeypatch, "tile_kernels.mhc.sinkhorn_kernel", "mhc_sinkhorn_fwd", fake_kernel)
    with pytest.raises(RuntimeError, match="trailing shape"):
        v41._load_sinkhorn_v41()(torch.zeros(1, 4, 2, 4), 20, 1e-6)
    with pytest.raises(RuntimeError, match="trailing shape"):
        v41._load_sinkhorn_v41()(torch.zeros(4), 20, 1e-6)
    with pytest.raises(ValueError, match="must be positive"):
        v41._load_sinkhorn_v41()(torch.zeros(1, 4, 4, 4), 0, 1e-6)

    _install_fake_kernel(monkeypatch, "tile_kernels.mhc.sinkhorn_kernel", "mhc_sinkhorn_bwd", fake_kernel)
    with pytest.raises(RuntimeError, match="trailing shape"):
        v41._load_sinkhorn_bwd_v41()(torch.zeros(1, 4, 4, 4), torch.zeros(1, 4, 2, 4), 20, 1e-6)
    with pytest.raises(ValueError, match="same shape"):
        v41._load_sinkhorn_bwd_v41()(torch.zeros(1, 2, 4, 4), torch.zeros(1, 4, 4, 4), 20, 1e-6)
    with pytest.raises(ValueError, match="must be positive"):
        v41._load_sinkhorn_bwd_v41()(torch.zeros(1, 4, 4, 4), torch.zeros(1, 4, 4, 4), -1, 1e-6)
    assert calls == []


def test_tile_kernels_adapters_require_package(monkeypatch):
    for name in (
        "tile_kernels",
        "tile_kernels.mhc",
        _NORM_MODULE,
        "tile_kernels.mhc.pre_split_mixes_kernel",
        "tile_kernels.mhc.pre_apply_mix_kernel",
        "tile_kernels.mhc.sinkhorn_kernel",
    ):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setitem(sys.modules, "tile_kernels", None)
    for loader in _ADAPTER_LOADERS:
        with pytest.raises(RuntimeError, match="requires the installed tile_kernels"):
            loader()


def test_adapters_distinguish_missing_symbols_from_missing_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "tile_kernels", types.ModuleType("tile_kernels"))
    monkeypatch.setitem(sys.modules, "tile_kernels.mhc", types.ModuleType("tile_kernels.mhc"))
    monkeypatch.setitem(
        sys.modules,
        "tile_kernels.mhc.pre_split_mixes_kernel",
        types.ModuleType("tile_kernels.mhc.pre_split_mixes_kernel"),
    )
    monkeypatch.setitem(
        sys.modules,
        "tile_kernels.mhc.pre_apply_mix_kernel",
        types.ModuleType("tile_kernels.mhc.pre_apply_mix_kernel"),
    )
    monkeypatch.setitem(
        sys.modules,
        "tile_kernels.mhc.sinkhorn_kernel",
        types.ModuleType("tile_kernels.mhc.sinkhorn_kernel"),
    )

    with pytest.raises(RuntimeError, match="mhc_pre_split_mixes_bwd") as split_error:
        v41._load_split_bwd_v41()
    assert "does not provide" in str(split_error.value)
    assert "loaded CANN environment" not in str(split_error.value)

    with pytest.raises(RuntimeError, match="mhc_pre_apply_mix_bwd") as apply_error:
        v41._load_apply_bwd_v41()
    assert "does not provide" in str(apply_error.value)
    assert "loaded CANN environment" not in str(apply_error.value)

    with pytest.raises(RuntimeError, match="mhc_sinkhorn_fwd") as sinkhorn_fwd_error:
        v41._load_sinkhorn_v41()
    assert "does not provide" in str(sinkhorn_fwd_error.value)
    assert "loaded CANN environment" not in str(sinkhorn_fwd_error.value)

    with pytest.raises(RuntimeError, match="mhc_sinkhorn_bwd") as sinkhorn_bwd_error:
        v41._load_sinkhorn_bwd_v41()
    assert "does not provide" in str(sinkhorn_bwd_error.value)
    assert "loaded CANN environment" not in str(sinkhorn_bwd_error.value)


def test_hc_pre_meta_autograd_preserves_output_and_gradient_types():
    with torch.device("meta"):
        x = torch.empty(2, 32, 4, 512, dtype=torch.bfloat16, requires_grad=True)
        pre_mix = torch.empty(2, 32, 4, requires_grad=True)
        weight = torch.empty(24, 2048, requires_grad=True)
        scale = torch.empty(3, requires_grad=True)
        base = torch.empty(24, requires_grad=True)
        inputs = (x, pre_mix, weight, scale, base)
        outputs = v41.tilelang_mhc_pre_v41_fwd_op(*inputs, 4, 20, 1e-6, 1e-20)
        assert len(outputs) == 9
        assert [out.shape for out in outputs[:4]] == [(2, 32, 512), (2, 32, 4), (2, 32, 4), (2, 32, 4, 4)]
        assert outputs[0].dtype == torch.bfloat16
        assert all(out.dtype == torch.float32 for out in outputs[1:])
        assert all(out.requires_grad for out in outputs[:4])
        assert not any(out.requires_grad for out in outputs[4:])
        grads = torch.autograd.grad(outputs[1].sum(), inputs)

    for grad, tensor in zip(grads, inputs, strict=True):
        assert grad.shape == tensor.shape
        assert grad.dtype == tensor.dtype
        assert grad.device == tensor.device


def test_forward_setup_saves_reduce_outputs_and_pre_sinkhorn_logits():
    batch, seq, hc_mult, hidden = 2, 3, 4, 8
    total_mix = 2 * hc_mult + hc_mult * hc_mult
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(batch, seq, hc_mult, hidden, dtype=torch.bfloat16, generator=generator)
    pre_mix = torch.randn(batch, seq, hc_mult, generator=generator)
    hc_fn = torch.randn(total_mix, hc_mult * hidden, generator=generator)
    hc_scale = torch.randn(3, generator=generator)
    hc_base = torch.randn(total_mix, generator=generator)
    inputs = (x, pre_mix, hc_fn, hc_scale, hc_base, hc_mult, 7, 1e-6, 1e-20)
    outputs = v41._tilelang_mhc_pre_v41_fwd_fake(*inputs)
    assert outputs[5].shape == (batch * seq, 1, total_mix)
    assert outputs[6].shape == (batch * seq, 1)
    assert outputs[5].dtype == outputs[6].dtype == torch.float32
    assert outputs[8].shape == (batch, seq, hc_mult, 1)
    recorded = {}

    def save_for_backward(*tensors):
        recorded["saved"] = tensors

    def mark_non_differentiable(*tensors):
        recorded["non_differentiable"] = tensors

    ctx = types.SimpleNamespace(
        save_for_backward=save_for_backward,
        set_materialize_grads=Mock(),
        mark_non_differentiable=mark_non_differentiable,
    )

    v41._tilelang_mhc_pre_v41_setup_context(ctx, inputs, outputs)

    expected_saved = (
        x,
        outputs[5],
        outputs[6],
        outputs[7],
        outputs[8],
        outputs[4],
        hc_fn,
        hc_scale,
        hc_base,
        pre_mix,
    )
    assert len(recorded["saved"]) == len(expected_saved)
    assert all(actual is expected for actual, expected in zip(recorded["saved"], expected_saved, strict=True))
    ctx.set_materialize_grads.assert_called_once_with(False)
    assert len(recorded["non_differentiable"]) == len(outputs[4:])
    assert all(actual is expected for actual, expected in zip(recorded["non_differentiable"], outputs[4:], strict=True))
    assert ctx.eps == 1e-6
    assert ctx.norm_eps == 1e-20
    assert ctx.sinkhorn_iters == 7


@pytest.mark.parametrize("used_outputs", [(0, 1, 2, 3), (1,), (0,)], ids=["all", "pre-only", "y-only"])
def test_backward_feeds_custom_op_and_returns_gradient_slots(monkeypatch, used_outputs):
    batch, seq, hc_mult, hidden = 2, 3, 4, 8
    flat_hidden = hc_mult * hidden
    total_mix = 2 * hc_mult + hc_mult * hc_mult
    x = torch.empty(batch, seq, hc_mult, hidden, dtype=torch.bfloat16)
    reduced_logits = torch.empty(batch * seq, 1, total_mix)
    reduced_sqr_sum = torch.empty(batch * seq, 1)
    mixes = torch.empty(batch, seq, total_mix)
    post = torch.empty(batch, seq, hc_mult, 1)
    sinkhorn_in = torch.empty(batch, seq, hc_mult, hc_mult)
    hc_fn = torch.empty(total_mix, flat_hidden)
    hc_scale = torch.empty(3)
    hc_base = torch.empty(total_mix)
    pre_mix = torch.empty(batch, seq, hc_mult)
    saved = (
        x,
        reduced_logits,
        reduced_sqr_sum,
        mixes,
        post,
        sinkhorn_in,
        hc_fn,
        hc_scale,
        hc_base,
        pre_mix,
    )
    ctx = types.SimpleNamespace(saved_tensors=saved, eps=1.5e-6, norm_eps=1e-20, sinkhorn_iters=9)
    grad_y = x.new_empty((batch, seq, hidden))
    grad_pre = torch.empty_like(pre_mix)
    grad_post = torch.empty_like(pre_mix)
    grad_comb = torch.empty_like(sinkhorn_in)

    recorded = {}

    def record_bwd_op(*args):
        recorded["args"] = args
        return (
            torch.full_like(x, 1.5),
            torch.full((batch, seq, hc_mult), 2.0, dtype=torch.float32),
            torch.full_like(hc_fn, 3.0),
            torch.full((3,), 4.0, dtype=torch.float32),
            torch.full((total_mix,), 5.0, dtype=torch.float32),
        )

    monkeypatch.setattr(v41, "tilelang_mhc_pre_v41_bwd_op", record_bwd_op)
    upstream = (grad_y, grad_pre, grad_post, grad_comb)
    supplied = tuple(grad if i in used_outputs else None for i, grad in enumerate(upstream))
    grads = v41._tilelang_mhc_pre_v41_backward(ctx, *supplied)

    args = recorded["args"]
    assert len(args) == 17
    for i, (actual, expected) in enumerate(zip(args[:4], upstream, strict=True)):
        if i not in used_outputs:
            torch.testing.assert_close(actual, torch.zeros_like(expected))
        else:
            assert actual is expected
    assert all(actual is expected_arg for actual, expected_arg in zip(args[4:14], saved, strict=True))
    assert args[14] == 1.5e-6
    assert args[15] == 1e-20
    assert args[16] == 9
    assert len(grads) == 9
    assert grads[0].dtype is torch.bfloat16
    torch.testing.assert_close(grads[0], torch.full((batch, seq, hc_mult, hidden), 1.5, dtype=torch.bfloat16))
    torch.testing.assert_close(grads[1], torch.full((batch, seq, hc_mult), 2.0))
    torch.testing.assert_close(grads[2], torch.full_like(hc_fn, 3.0))
    torch.testing.assert_close(grads[3], torch.full((3,), 4.0))
    torch.testing.assert_close(grads[4], torch.full((total_mix,), 5.0))
    assert grads[5:] == (None, None, None, None)
