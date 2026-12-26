# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pin the V4.1 mHC backward/Sinkhorn adapters to the TileKernels raw-kernel contract.

The kernels are CPU stand-ins so the tests run without CANN: they only pin the
adapter contract (arguments, dtype/layout casts, caller-owned output buffers,
batch shape restoration and pre-Sinkhorn-logit handoff); device semantics are
validated separately on NPU (see the PR verification notes).
"""

import sys
import types

import pytest
import torch

from torchtitan_npu.ops.tilelang import mhc_pre_v41 as v41

_ADAPTER_LOADERS = (
    v41._load_split_bwd_v41,
    v41._load_apply_bwd_v41,
    v41._load_sinkhorn_v41,
    v41._load_sinkhorn_bwd_v41,
)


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
    torch.testing.assert_close(
        seen["grad_output"], grad_output.reshape(tokens, heads, heads).float(), rtol=0, atol=0
    )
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


def test_forward_setup_saves_pre_sinkhorn_logits_and_iters():
    batch, seq, hc_mult, hidden = 2, 3, 4, 8
    total_mix = 2 * hc_mult + hc_mult * hc_mult
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(batch, seq, hc_mult, hidden, dtype=torch.bfloat16, generator=generator)
    pre_mix = torch.randn(batch, seq, hc_mult, generator=generator)
    hc_fn = torch.randn(total_mix, hc_mult * hidden, generator=generator)
    hc_scale = torch.randn(3, generator=generator)
    hc_base = torch.randn(total_mix, generator=generator)
    inputs = (x, pre_mix, hc_fn, hc_scale, hc_base, hc_mult, 7, 1e-6, 1e-6)
    outputs = (
        torch.empty(batch, seq, hidden),
        torch.empty(batch, seq, hc_mult),
        torch.empty(batch, seq, hc_mult),
        torch.empty(batch, seq, hc_mult, hc_mult),
        torch.empty(batch, seq, hc_mult, hc_mult),
        torch.empty(batch, seq, hc_mult * hidden),
        torch.empty(batch, seq, 1),
        torch.empty(batch, seq, total_mix),
        torch.empty(batch, seq, hc_mult, 1),
        torch.empty(batch, seq, hc_mult, 1),
    )
    recorded = {}

    def save_for_backward(*tensors):
        recorded["saved"] = tensors

    def mark_non_differentiable(*tensors):
        recorded["non_differentiable"] = tensors

    ctx = types.SimpleNamespace(
        save_for_backward=save_for_backward,
        mark_non_differentiable=mark_non_differentiable,
    )

    v41._tilelang_mhc_pre_v41_fwd_setup_context(ctx, inputs, outputs)

    expected_saved = (
        outputs[5],
        outputs[6],
        outputs[7],
        outputs[8],
        outputs[9],
        outputs[4],
        hc_fn,
        hc_scale,
        hc_base,
        pre_mix,
    )
    assert len(recorded["saved"]) == len(expected_saved)
    assert all(actual is expected for actual, expected in zip(recorded["saved"], expected_saved, strict=True))
    assert len(recorded["non_differentiable"]) == len(outputs[4:])
    assert all(
        actual is expected for actual, expected in zip(recorded["non_differentiable"], outputs[4:], strict=True)
    )
    assert ctx.input_dtype is torch.bfloat16
    assert ctx.eps == 1e-6
    assert ctx.sinkhorn_iters == 7


def test_backward_feeds_custom_op_and_returns_gradient_slots(monkeypatch):
    batch, seq, hc_mult, hidden = 2, 3, 4, 8
    flat_hidden = hc_mult * hidden
    total_mix = 2 * hc_mult + hc_mult * hc_mult
    x_float = torch.randn(batch, seq, flat_hidden)
    rsqrt = torch.randn(batch, seq, 1)
    mixes = torch.randn(batch, seq, total_mix)
    pre = torch.randn(batch, seq, hc_mult, 1)
    post = torch.randn(batch, seq, hc_mult, 1)
    sinkhorn_in = torch.randn(batch, seq, hc_mult, hc_mult)
    hc_fn = torch.randn(total_mix, flat_hidden)
    hc_scale = torch.randn(3)
    hc_base = torch.randn(total_mix)
    pre_mix = torch.randn(batch, seq, hc_mult)
    saved = (
        x_float,
        rsqrt,
        mixes,
        pre,
        post,
        sinkhorn_in,
        hc_fn,
        hc_scale,
        hc_base,
        pre_mix,
    )
    ctx = types.SimpleNamespace(saved_tensors=saved, input_dtype=torch.bfloat16, eps=1.5e-6, sinkhorn_iters=9)
    grad_y = torch.randn(batch, seq, hidden)
    grad_pre = torch.randn(batch, seq, hc_mult, 1)
    grad_post = torch.randn(batch, seq, hc_mult, 1)
    grad_comb = torch.randn(batch, seq, hc_mult, hc_mult)

    recorded = {}

    def record_bwd_op(*args):
        recorded["args"] = args
        return (
            torch.full((batch, seq, hc_mult, hidden), 1.5, dtype=torch.float32),
            torch.full((batch, seq, hc_mult), 2.0, dtype=torch.float32),
            torch.full_like(hc_fn, 3.0),
            torch.full((3,), 4.0, dtype=torch.float32),
            torch.full((total_mix,), 5.0, dtype=torch.float32),
        )

    monkeypatch.setattr(v41, "tilelang_mhc_pre_v41_bwd_op", record_bwd_op)
    grads = v41._tilelang_mhc_pre_v41_backward(ctx, grad_y, grad_pre, grad_post, grad_comb)

    args = recorded["args"]
    assert len(args) == 16
    expected = (grad_y, grad_pre, grad_post, grad_comb, *saved)
    assert all(actual is expected_arg for actual, expected_arg in zip(args[:14], expected, strict=True))
    assert args[14] == 1.5e-6
    assert args[15] == 9
    assert len(grads) == 9
    assert grads[0].dtype is torch.bfloat16
    torch.testing.assert_close(grads[0], torch.full((batch, seq, hc_mult, hidden), 1.5, dtype=torch.bfloat16))
    torch.testing.assert_close(grads[1], torch.full((batch, seq, hc_mult), 2.0))
    torch.testing.assert_close(grads[2], torch.full_like(hc_fn, 3.0))
    torch.testing.assert_close(grads[3], torch.full((3,), 4.0))
    torch.testing.assert_close(grads[4], torch.full((total_mix,), 5.0))
    assert grads[5:] == (None, None, None, None)
