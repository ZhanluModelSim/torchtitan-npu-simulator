# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Single-NPU parity smoke for TileKernels ``norm_forward`` / ``norm_backward``.

Prerequisites: one visible Ascend NPU with ``torch_npu``/CANN loaded and
TileKernels 2.2.0 exporting ``tile_kernels.quant.norm_forward``
and ``tile_kernels.quant.norm_backward``. Missing packages skip; missing symbols
in an installed package raise RuntimeError.

Covers 2D/3D BF16 and FP32 inputs, optional weight, the custom-op schema and
FakeTensor/AOT dispatch, compiled autograd, and AscendC fallback for an
ineligible hidden size or unavailable runtime.
"""

import importlib.util
import logging

import pytest
import torch

pytest.importorskip("torch_npu")
pytestmark = pytest.mark.smoke


def _require_tile_kernels() -> None:
    if importlib.util.find_spec("tile_kernels") is None:
        pytest.skip("tile_kernels is not installed")


def _assert_numerically_close(actual: torch.Tensor, expected: torch.Tensor, *, max_norm_rel: float, name: str) -> None:
    assert actual.dtype == expected.dtype, f"{name} dtype mismatch: {actual.dtype} != {expected.dtype}"
    actual_cpu = actual.detach().double().cpu()
    expected_cpu = expected.detach().double().cpu()
    assert actual_cpu.shape == expected_cpu.shape, f"{name} shape mismatch"
    assert torch.isfinite(actual_cpu).all(), f"{name} should be finite"
    assert torch.isfinite(expected_cpu).all(), f"{name} reference should be finite"
    diff_norm = torch.linalg.vector_norm(actual_cpu - expected_cpu).item()
    expected_norm = max(torch.linalg.vector_norm(expected_cpu).item(), 1e-12)
    norm_rel = diff_norm / expected_norm
    logging.getLogger(__name__).info("%s norm_rel=%.8e", name, norm_rel)
    assert norm_rel < max_norm_rel, f"{name} norm_rel {norm_rel:.6g} >= {max_norm_rel}"


@pytest.mark.parametrize(
    ("shape", "dtype", "weight_dtype", "max_norm_rel"),
    [
        pytest.param((2, 3, 512), torch.bfloat16, torch.bfloat16, 2e-2, id="3d-bf16"),
        pytest.param((8, 512), torch.float32, torch.float32, 2e-3, id="2d-fp32"),
        pytest.param((2, 3, 256), torch.bfloat16, None, 2e-2, id="3d-bf16-no-weight"),
        # A 2e-2 tolerance also accepts weights rounded to BF16 before the kernel.
        pytest.param((2, 3, 512), torch.bfloat16, torch.float32, 1e-3, id="3d-bf16-fp32-weight"),
        pytest.param((8, 512), torch.float32, torch.bfloat16, 2e-3, id="2d-fp32-bf16-weight"),
    ],
)
def test_tilelang_rms_norm_matches_torch_reference(npu_device, shape, dtype, weight_dtype, max_norm_rel):
    _require_tile_kernels()
    torch.npu.set_device(npu_device)
    from torchtitan_npu.ops.tilelang import tilelang_rms_norm

    generator = torch.Generator().manual_seed(17)
    affine = weight_dtype is not None
    x = torch.randn(shape, generator=generator, dtype=dtype).to(npu_device)
    weight = torch.randn(shape[-1], generator=generator, dtype=weight_dtype).to(npu_device) if affine else None
    upstream = torch.randn(shape, generator=generator, dtype=dtype).to(npu_device)
    eps = 1e-5

    actual_x = x.detach().clone().requires_grad_()
    actual_w = weight.detach().clone().requires_grad_() if affine else None
    actual = tilelang_rms_norm(actual_x, actual_w, eps)
    actual_grads = torch.autograd.grad(actual, (actual_x, actual_w) if affine else (actual_x,), upstream)
    torch.npu.synchronize()

    ref_x = x.detach().cpu().float().requires_grad_()
    ref_w = weight.detach().cpu().float().requires_grad_() if affine else None
    expected = torch.nn.functional.rms_norm(ref_x, (shape[-1],), ref_w, eps)
    expected_grads = torch.autograd.grad(
        expected,
        (ref_x, ref_w) if affine else (ref_x,),
        upstream.detach().cpu().float(),
    )

    _assert_numerically_close(actual, expected.to(dtype), max_norm_rel=max_norm_rel, name="output")
    _assert_numerically_close(
        actual_grads[0],
        expected_grads[0].to(dtype),
        max_norm_rel=max_norm_rel,
        name="grad_x",
    )
    if affine:
        _assert_numerically_close(
            actual_grads[1],
            expected_grads[1].to(weight_dtype),
            max_norm_rel=1e-5 if weight_dtype == torch.float32 else 2e-2,
            name="grad_weight",
        )


@pytest.mark.parametrize(
    ("hidden", "compile_module", "reason"),
    [
        pytest.param(64, False, "hidden=64", id="unaligned"),
        pytest.param(64, True, "hidden=64", id="compiled-unaligned"),
        pytest.param(128, True, "missing runtime", id="compiled-missing-runtime"),
    ],
)
def test_tilelang_rms_norm_override_falls_back(npu_device, monkeypatch, caplog, hidden, compile_module, reason):
    torch.npu.set_device(npu_device)
    from torchtitan_npu.ops.tilelang import rms_norm as ops
    from torchtitan_npu.override.common import rms_norm as rms_norm_override

    monkeypatch.setattr(rms_norm_override, "_warned_fallback_reasons", set())
    if hidden == 128:
        monkeypatch.setattr(ops, "_cached_tilelang_norm", None)
        monkeypatch.setattr(ops, "_tile_kernels_load_error", "OSError: missing runtime")
    monkeypatch.setattr(
        rms_norm_override,
        "tilelang_rms_norm",
        lambda *args, **kwargs: pytest.fail("expected AscendC fallback"),
    )
    module = rms_norm_override.TilelangRMSNorm.Config(normalized_shape=hidden, eps=1e-5).build().to(npu_device)
    run = torch.compile(lambda x: module(x), backend="aot_eager", fullgraph=True) if compile_module else module
    x = torch.linspace(-1, 1, 8 * hidden, dtype=torch.bfloat16).reshape(2, 4, hidden).to(npu_device)
    actual = run(x)
    assert reason in caplog.text
    run(x)
    assert caplog.text.count("falling back to AscendC RMSNorm") == 1
    expected = torch.nn.functional.rms_norm(
        x.detach().cpu().float(),
        (hidden,),
        module.weight.detach().cpu().float(),
        1e-5,
    )
    _assert_numerically_close(actual, expected.to(torch.bfloat16), max_norm_rel=2e-2, name="fallback_output")


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_tilelang_rms_norm_opcheck(npu_device, direction):
    _require_tile_kernels()
    torch.npu.set_device(npu_device)
    from torchtitan_npu.ops.tilelang import rms_norm

    generator = torch.Generator().manual_seed(31)
    x = torch.randn(4, 256, generator=generator, dtype=torch.bfloat16).to(npu_device)
    weight = torch.randn(256, generator=generator, dtype=torch.bfloat16).to(npu_device)
    grad_output = torch.randn(4, 256, generator=generator, dtype=torch.bfloat16).to(npu_device)
    if direction == "forward":
        op, args = rms_norm.tilelang_rms_norm_fwd_op, (x, weight, 1e-5)
    else:
        _, rstd = rms_norm.tilelang_rms_norm_fwd_op(x, weight, 1e-5)
        op, args = rms_norm.tilelang_rms_norm_bwd_op, (grad_output, x, weight, rstd)
    torch.library.opcheck(
        op,
        args,
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32], ids=["bf16-weight", "fp32-weight"])
def test_tilelang_rms_norm_compiled_autograd(npu_device, weight_dtype):
    _require_tile_kernels()
    torch.npu.set_device(npu_device)
    from torchtitan_npu.ops.tilelang import tilelang_rms_norm

    generator = torch.Generator().manual_seed(37)
    x = torch.randn(2, 4, 512, generator=generator, dtype=torch.bfloat16).to(npu_device).requires_grad_()
    weight = torch.randn(512, generator=generator, dtype=weight_dtype).to(npu_device).requires_grad_()
    upstream = torch.randn(2, 4, 512, generator=generator, dtype=torch.bfloat16).to(npu_device)
    compiled = torch.compile(tilelang_rms_norm, backend="aot_eager", fullgraph=True)

    eager_out = tilelang_rms_norm(x, weight, 1e-5)
    compiled_out = compiled(x, weight, 1e-5)
    eager_grads = torch.autograd.grad(eager_out, (x, weight), upstream)
    compiled_grads = torch.autograd.grad(compiled_out, (x, weight), upstream)

    torch.testing.assert_close(compiled_out, eager_out, rtol=0, atol=0)
    torch.testing.assert_close(compiled_grads[0], eager_grads[0], rtol=0, atol=0)
    torch.testing.assert_close(compiled_grads[1], eager_grads[1], rtol=0, atol=0)
