# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Single-NPU parity smoke for V4.1 TileLang branch expansion and HcPre.

Prerequisites: one visible Ascend NPU with ``torch_npu``/CANN loaded, and
``tile_kernels >= 2.2.0`` exporting expand, reduce/RMSNorm, split, Sinkhorn and apply.
Expansion uses BF16 [2, 32, D] streams at debug and Flash widths. Hidden size
192, non-contiguous input and FP32 input must use native repeat.
HcPre uses BF16 ``[1, 64, 4, D]`` activations and FP32 ``[1, 64, 4]`` pre_mix.
Kernel tests skip a missing ``tile_kernels`` package. Missing symbols in an
installed package raise RuntimeError.

Runs ``TilelangV41HcPre`` and the model
reference ``HcPre`` with identical parameters, inputs and upstream gradients,
then compares the four forward outputs and the five input/parameter gradients.
The full-output loss exercises the Sinkhorn backward with the saved
pre-Sinkhorn logits, so mis-wiring ``sinkhorn_in`` to the normalized comb fails
here even though the integration smoke only checks finite loss/grad_norm.
Thresholds are forward/loss L2 relative error < 1e-3, gradient L2 relative
error < 5e-3 and cosine similarity >= 0.9999 for every comparison.
"""

import importlib.util
import logging
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("torch_npu")
pytestmark = pytest.mark.smoke


def _assert_numerically_close(actual: torch.Tensor, expected: torch.Tensor, *, max_norm_rel: float, name: str) -> None:
    actual_cpu = actual.detach().double().cpu()
    expected_cpu = expected.detach().double().cpu()
    assert actual_cpu.shape == expected_cpu.shape, f"{name} shape mismatch"
    assert torch.isfinite(actual_cpu).all(), f"{name} should be finite"
    assert torch.isfinite(expected_cpu).all(), f"{name} reference should be finite"
    diff_norm = torch.linalg.vector_norm(actual_cpu - expected_cpu).item()
    expected_norm = max(torch.linalg.vector_norm(expected_cpu).item(), 1e-12)
    norm_rel = diff_norm / expected_norm
    cos = torch.nn.functional.cosine_similarity(actual_cpu.flatten(), expected_cpu.flatten(), dim=0).item()
    logging.getLogger(__name__).info("%s norm_rel=%.8e cosine=%.10f", name, norm_rel, cos)
    assert norm_rel < max_norm_rel, f"{name} norm_rel {norm_rel:.6g} >= {max_norm_rel}"
    assert cos >= 0.9999, f"{name} COS {cos:.6g} < 0.9999"


def _run_hc_pre(module, x_data, pre_mix_data, upstream_grads):
    x = x_data.detach().clone().requires_grad_(True)
    pre_mix = pre_mix_data.detach().clone().requires_grad_(True)
    y, pre, post, comb = module(x, pre_mix)
    loss = (
        (y.float() * upstream_grads["y"]).sum()
        + (pre * upstream_grads["pre"]).sum()
        + (post * upstream_grads["post"]).sum()
        + (comb * upstream_grads["comb"]).sum()
    )
    loss.backward()
    return {
        "loss": loss,
        "outputs": {"y": y, "pre": pre, "post": post, "comb": comb},
        "grads": {
            "x": x.grad,
            "pre_mix": pre_mix.grad,
            "hc_fn": module.hc_fn.grad,
            "hc_scale": module.hc_scale.grad,
            "hc_base": module.hc_base.grad,
        },
    }


def _make_expand_inputs(npu_device, dim):
    if importlib.util.find_spec("tile_kernels") is None:
        pytest.skip("tile_kernels is not installed")

    torch.npu.set_device(npu_device)
    generator = torch.Generator().manual_seed(17)
    x = torch.randn(2, 32, dim, generator=generator).to(npu_device, torch.bfloat16).requires_grad_()
    upstream = torch.randn(2, 32, dim, 4, generator=generator).to(npu_device, x.dtype).transpose(-1, -2)
    return x, upstream


@pytest.mark.parametrize("dim", [512, 5120], ids=["debug", "flash"])
def test_tilelang_v41_expand_matches_repeat_and_reduce(npu_device, monkeypatch, dim):
    from torchtitan_npu.ops.tilelang import expand
    from torchtitan_npu.override.deepseek_v4_1.tilelang import TilelangV41HcPre

    x, upstream = _make_expand_inputs(npu_device, dim)
    ref = x.detach().clone().requires_grad_()
    assert not upstream.is_contiguous()
    forward, backward = expand._load_expand()
    fwd, bwd = Mock(wraps=forward), Mock(wraps=backward)
    monkeypatch.setattr(expand, "_load_expand", lambda: (fwd, bwd))

    actual = TilelangV41HcPre.expand_branches(x, 4)
    expected = ref.unsqueeze(2).repeat(1, 1, 4, 1)
    actual.backward(upstream)
    expected.backward(upstream)
    torch.npu.synchronize()

    fwd.assert_called_once()
    bwd.assert_called_once()
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert x.grad is not None and ref.grad is not None
    _assert_numerically_close(x.grad, ref.grad, max_norm_rel=5e-3, name=f"grad_embeddings[D={dim}]")


@pytest.mark.parametrize(
    ("dim", "dtype", "transpose"),
    [
        pytest.param(192, torch.bfloat16, False, id="64-aligned"),
        pytest.param(512, torch.bfloat16, True, id="noncontiguous"),
        pytest.param(512, torch.float32, False, id="fp32"),
    ],
)
def test_tilelang_v41_expand_falls_back_to_repeat(npu_device, monkeypatch, dim, dtype, transpose):
    from torchtitan_npu.ops.tilelang import expand
    from torchtitan_npu.override.deepseek_v4_1.tilelang import TilelangV41HcPre

    torch.npu.set_device(npu_device)
    monkeypatch.setattr(expand, "_load_expand", lambda: pytest.fail("fallback must not load TileKernels"))
    x = torch.arange(2 * 32 * dim).view(2, 32, dim).to(npu_device, dtype)
    if transpose:
        x = x.transpose(0, 1)
        assert not x.is_contiguous()
    x.requires_grad_()

    with pytest.warns(UserWarning, match="Using torch.repeat"):
        out = TilelangV41HcPre.expand_branches(x, 4)

    torch.testing.assert_close(out, torch.stack([x] * 4, dim=2), rtol=0, atol=0)
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 4))


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_tilelang_v41_expand_opcheck(npu_device, direction):
    from torchtitan_npu.ops.tilelang import expand

    x, upstream = _make_expand_inputs(npu_device, dim=512)
    if direction == "forward":
        op, args = expand.tilelang_expand_to_mhc, (x, 4)
    else:
        op, args = expand._tilelang_expand_to_mhc_bwd, (upstream,)

    # test_autograd_registration is covered by test_expand.py on CPU.
    torch.library.opcheck(op, args, test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"))


def test_tilelang_v41_expand_compiled_backward(npu_device):
    from torchtitan_npu.override.deepseek_v4_1.tilelang import TilelangV41HcPre

    x, upstream = _make_expand_inputs(npu_device, dim=512)
    compiled = torch.compile(TilelangV41HcPre.expand_branches, backend="aot_eager", fullgraph=True)

    eager_out = TilelangV41HcPre.expand_branches(x, 4)
    compiled_out = compiled(x, 4)
    (eager_grad,) = torch.autograd.grad(eager_out, x, upstream)
    (compiled_grad,) = torch.autograd.grad(compiled_out, x, upstream)

    torch.testing.assert_close(compiled_out, eager_out, rtol=0, atol=0)
    torch.testing.assert_close(compiled_grad, eager_grad, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [2048, 4096])
def test_tilelang_v41_reduce_matches_rmsnorm_autograd(npu_device, tokens):
    """Check the input and weight gradients with the large-token kernel tiling."""
    if importlib.util.find_spec("tile_kernels") is None:
        pytest.skip("tile_kernels is not installed")

    from torchtitan_npu.ops.tilelang import mhc_pre_v41 as v41

    torch.npu.set_device(npu_device)
    generator = torch.Generator().manual_seed(19)
    x = torch.randn(1, tokens, 4, 512, generator=generator).to(npu_device, torch.bfloat16)
    weight = (torch.randn(24, 2048, generator=generator) / 2048**0.5).to(npu_device)
    upstream = torch.randn(1, 24, tokens, generator=generator).to(npu_device).transpose(1, 2)
    mixes, logits, sqr_sum = v41._reduce_rmsnorm_v41(x, weight, 1e-20)
    grad_x, grad_weight = v41._reduce_rmsnorm_bwd_v41(upstream, x, weight, logits, sqr_sum, 1e-20)

    x_ref = x.float().requires_grad_()
    weight_ref = weight.clone().requires_grad_()
    flat = x_ref.flatten(2)
    expected = torch.nn.functional.linear(flat, weight_ref) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-20)
    expected_x, expected_weight = torch.autograd.grad(expected, (x_ref, weight_ref), upstream)
    _assert_numerically_close(mixes, expected, max_norm_rel=1e-3, name="mixes")
    _assert_numerically_close(grad_x, expected_x, max_norm_rel=5e-3, name="reduce_grad_x")
    _assert_numerically_close(grad_weight, expected_weight, max_norm_rel=5e-3, name="reduce_grad_hc_fn")


@pytest.mark.parametrize(
    ("dim", "norm_eps", "amplitude"),
    [(512, 1e-6, 0.5), (5120, 1e-20, 1e-4)],
    ids=["debug", "flash-small-input"],
)
def test_tilelang_v41_hcpre_matches_reference_forward_and_backward(npu_device, monkeypatch, dim, norm_eps, amplitude):
    if importlib.util.find_spec("tile_kernels") is None:
        pytest.skip("tile_kernels is not installed")

    from torchtitan_npu.models.deepseek_v4_1.mhc import HcPre
    from torchtitan_npu.ops.tilelang import mhc_pre_v41 as v41
    from torchtitan_npu.override.deepseek_v4_1.tilelang import TilelangV41HcPre

    torch.npu.set_device(npu_device)
    batch, seq, hc_mult = 1, 64, 4
    generator = torch.Generator(device="cpu").manual_seed(20261224)

    x_data = (torch.randn(batch, seq, hc_mult, dim, generator=generator) * amplitude).to(
        device=npu_device, dtype=torch.bfloat16
    )
    pre_mix_data = torch.softmax(torch.randn(batch, seq, hc_mult, generator=generator), dim=-1).to(
        device=npu_device, dtype=torch.float32
    )
    mix_hc = (2 + hc_mult) * hc_mult
    hc_dim = hc_mult * dim
    params = {
        "hc_fn": torch.randn(mix_hc, hc_dim, generator=generator) * (hc_dim**-0.5),
        "hc_base": torch.randn(mix_hc, generator=generator) * 0.1,
        "hc_scale": torch.randn(3, generator=generator) * 0.1,
    }
    upstream_grads = {
        "y": (torch.randn(batch, seq, dim, generator=generator) * 0.5).to(device=npu_device, dtype=torch.float32),
        "pre": (torch.randn(batch, seq, hc_mult, generator=generator) * 0.5).to(device=npu_device, dtype=torch.float32),
        "post": (torch.randn(batch, seq, hc_mult, generator=generator) * 0.5).to(
            device=npu_device, dtype=torch.float32
        ),
        "comb": (torch.randn(batch, seq, hc_mult, hc_mult, generator=generator) * 0.5).to(
            device=npu_device, dtype=torch.float32
        ),
    }

    config = HcPre.Config(hc_mult=hc_mult, dim=dim, sinkhorn_iters=20, hc_eps=1e-6, norm_eps=norm_eps)
    reference = config.build().to(npu_device)
    candidate = (
        TilelangV41HcPre.Config(hc_mult=hc_mult, dim=dim, sinkhorn_iters=20, hc_eps=1e-6, norm_eps=norm_eps)
        .build()
        .to(npu_device)
    )
    with torch.no_grad():
        for name in ("hc_fn", "hc_base", "hc_scale"):
            value = params[name].to(device=npu_device, dtype=torch.float32)
            getattr(reference, name).copy_(value)
            getattr(candidate, name).copy_(value)

    ref_result = _run_hc_pre(reference, x_data, pre_mix_data, upstream_grads)
    forward, backward = v41._load_reduce_rmsnorm_v41()
    fwd, bwd = Mock(wraps=forward), Mock(wraps=backward)
    monkeypatch.setattr(v41, "_load_reduce_rmsnorm_v41", lambda: (fwd, bwd))
    test_result = _run_hc_pre(candidate, x_data, pre_mix_data, upstream_grads)
    torch.npu.synchronize()

    fwd.assert_called_once()
    bwd.assert_called_once()
    assert fwd.call_args.kwargs["rms_eps"] == bwd.call_args.kwargs["rms_eps"] == norm_eps
    assert fwd.call_args.kwargs["n_splits"] == 1
    # Isolate the RMSNorm derivative from the GEMM and the direct apply gradient.
    operands = bwd.call_args.kwargs
    logits = operands["out_mul"].detach().requires_grad_()
    sqr_sum = operands["sqrsum"].detach().requires_grad_()
    normalized = logits.squeeze(1) * torch.rsqrt(sqr_sum / hc_dim + norm_eps)
    d_logits, d_sqr_sum = torch.autograd.grad(normalized, (logits, sqr_sum), operands["out_grad"])
    _assert_numerically_close(operands["out_mul_grad"], d_logits, max_norm_rel=1e-3, name="grad_logits")
    _assert_numerically_close(operands["sqrsum_grad"], d_sqr_sum, max_norm_rel=1e-3, name="grad_sqr_sum")

    _assert_numerically_close(test_result["loss"], ref_result["loss"], max_norm_rel=1e-3, name="loss")
    for name in ("y", "pre", "post", "comb"):
        _assert_numerically_close(
            test_result["outputs"][name],
            ref_result["outputs"][name],
            max_norm_rel=1e-3,
            name=f"forward_{name}",
        )
    for name in ("x", "pre_mix", "hc_fn", "hc_scale", "hc_base"):
        actual = test_result["grads"][name]
        expected = ref_result["grads"][name]
        assert actual is not None, f"grad_{name} should not be None"
        assert expected is not None, f"grad_{name} reference should not be None"
        _assert_numerically_close(actual, expected, max_norm_rel=5e-3, name=f"grad_{name}")


def test_tilelang_v41_hcpre_compiled_pre_only_backward(npu_device):
    """Using only the next layer's pre exercises materialization of the other gradients."""
    if importlib.util.find_spec("tile_kernels") is None:
        pytest.skip("tile_kernels is not installed")

    from torchtitan_npu.ops.tilelang import mhc_pre_v41 as v41

    torch.npu.set_device(npu_device)
    generator = torch.Generator().manual_seed(23)
    inputs = (
        torch.randn(1, 64, 4, 512, generator=generator, dtype=torch.bfloat16),
        torch.randn(1, 64, 4, generator=generator),
        torch.randn(24, 2048, generator=generator) / 2048**0.5,
        torch.randn(3, generator=generator) * 0.1,
        torch.randn(24, generator=generator) * 0.1,
    )
    inputs = tuple(t.to(npu_device).requires_grad_() for t in inputs)
    args = (*inputs, 4, 20, 1e-6, 1e-20)
    torch.library.opcheck(
        v41.tilelang_mhc_pre_v41_fwd_op,
        args,
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )

    compiled = torch.compile(v41.tilelang_mhc_pre_v41, backend="aot_eager", fullgraph=True)
    expected = v41.tilelang_mhc_pre_v41(*args)
    actual = compiled(*args)
    torch.testing.assert_close(actual, expected)
    expected_grads = torch.autograd.grad(expected[1].sum(), inputs)
    actual_grads = torch.autograd.grad(actual[1].sum(), inputs)
    torch.testing.assert_close(actual_grads, expected_grads)
    torch.testing.assert_close(actual_grads[1], torch.zeros_like(inputs[1]))
