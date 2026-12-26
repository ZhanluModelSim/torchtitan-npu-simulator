# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NPU parity smoke for the V4.1 tilelang HcPre Sinkhorn wiring.

Prerequisites: one visible Ascend NPU with ``torch_npu``/CANN loaded, and
``tile_kernels >= 2.2.0`` exporting ``tile_kernels.mhc.sinkhorn_kernel``.
Fixed shape/dtype: ``x`` is ``[1, 64, 4, 512]`` bfloat16, ``pre_mix`` is
``[1, 64, 4]`` float32, ``sinkhorn_iters=20`` and ``hc_eps=norm_eps=1e-6``.
A missing top-level ``tile_kernels`` package skips the test; an older install
without the Sinkhorn symbols fails loudly with the adapter's RuntimeError
instead of being silently skipped.

Runs ``TilelangV41HcPre`` (TileKernels split/Sinkhorn/apply) and the model
reference ``HcPre`` with identical parameters, inputs and upstream gradients,
then compares the four forward outputs and the five input/parameter gradients.
The full-output loss exercises the Sinkhorn backward with the saved
pre-Sinkhorn logits, so mis-wiring ``sinkhorn_in`` to the normalized comb fails
here even though the integration smoke only checks finite loss/grad_norm.
Thresholds are forward/loss L2 relative error < 1e-3, gradient L2 relative
error < 5e-3 and cosine similarity >= 0.9999 for every comparison.
"""

import importlib.util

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


def test_tilelang_v41_hcpre_matches_reference_forward_and_backward(npu_device):
    if importlib.util.find_spec("tile_kernels") is None:
        pytest.skip("tile_kernels is not installed")

    from torchtitan_npu.models.deepseek_v4_1.mhc import HcPre
    from torchtitan_npu.override.deepseek_v4_1.tilelang import TilelangV41HcPre

    torch.npu.set_device(npu_device)
    batch, seq, hc_mult, dim = 1, 64, 4, 512
    generator = torch.Generator(device="cpu").manual_seed(20261224)

    x_data = (torch.randn(batch, seq, hc_mult, dim, generator=generator) * 0.5).to(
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
        "pre": (torch.randn(batch, seq, hc_mult, generator=generator) * 0.5).to(
            device=npu_device, dtype=torch.float32
        ),
        "post": (torch.randn(batch, seq, hc_mult, generator=generator) * 0.5).to(
            device=npu_device, dtype=torch.float32
        ),
        "comb": (torch.randn(batch, seq, hc_mult, hc_mult, generator=generator) * 0.5).to(
            device=npu_device, dtype=torch.float32
        ),
    }

    config = HcPre.Config(hc_mult=hc_mult, dim=dim, sinkhorn_iters=20, hc_eps=1e-6, norm_eps=1e-6)
    reference = config.build().to(npu_device)
    candidate = TilelangV41HcPre.Config(
        hc_mult=hc_mult, dim=dim, sinkhorn_iters=20, hc_eps=1e-6, norm_eps=1e-6
    ).build().to(npu_device)
    with torch.no_grad():
        for name in ("hc_fn", "hc_base", "hc_scale"):
            value = params[name].to(device=npu_device, dtype=torch.float32)
            getattr(reference, name).copy_(value)
            getattr(candidate, name).copy_(value)

    ref_result = _run_hc_pre(reference, x_data, pre_mix_data, upstream_grads)
    test_result = _run_hc_pre(candidate, x_data, pre_mix_data, upstream_grads)
    torch.npu.synchronize()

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
