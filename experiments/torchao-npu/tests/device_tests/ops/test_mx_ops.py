# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch_npu
from torchao.float8.float8_utils import compute_error
from torchao_npu.ops import mx_ops
from torchao_npu.quantization.quant_configs import (
    BlockMXQuantizeConfig,
    MXQuantizeConfig,
)
from torchao_npu.quantized_tensors import BlockMXTensor, DualAxisMXTensor, MXTensor

# =========================================================================
# Tests for mxfp4_fake_quantize (autograd.Function wrapper)
# =========================================================================


@pytest.mark.parametrize("axis", [-1, -2])
@pytest.mark.parametrize("shape", [(32, 256), (1024, 1024), (16, 512, 256)])
def test_mxfp4_fake_quantize(shape, axis):
    """mxfp4_fake_quantize: forward SQNR, STE backward, idempotency."""
    from torchao_npu.ops.mx_ops import mxfp4_fake_quantize

    torch.manual_seed(0)
    x = torch.randn(*shape, device="npu", dtype=torch.bfloat16, requires_grad=True)
    config = MXQuantizeConfig(elem_dtype=torch.float4_e2m1fn_x2)

    y = mxfp4_fake_quantize(x, config, axis=axis)

    # Shape and dtype preserved
    assert y.shape == x.shape, f"Shape mismatch: {y.shape} vs {x.shape}"
    assert y.dtype == x.dtype

    # SQNR: FP4 block32 should exceed 12 dB
    sqnr = compute_error(x, y).item()
    assert sqnr > 12, f"SQNR too low: {sqnr:.1f} dB for axis={axis}, shape={shape}"

    # STE backward
    y.sum().backward()
    assert x.grad is not None
    assert torch.equal(x.grad, torch.ones_like(x.grad)), f"STE gradient failed for axis={axis}, shape={shape}"

    # Idempotency: quantize -> dequantize -> quantize -> dequantize
    y2 = mxfp4_fake_quantize(y, config, axis=axis)
    assert torch.equal(y, y2), f"Not idempotent for axis={axis}, shape={shape}"


@pytest.mark.parametrize("round_mode", ["rint", "floor", "round"])
def test_mxfp4_fake_quantize_round_modes(round_mode):
    """Different round_modes should produce different quantization results."""
    from torchao_npu.ops.mx_ops import mxfp4_fake_quantize

    torch.manual_seed(0)
    x = torch.randn(64, 256, device="npu", dtype=torch.bfloat16)
    config = MXQuantizeConfig(elem_dtype=torch.float4_e2m1fn_x2, round_mode=round_mode)

    y = mxfp4_fake_quantize(x, config, axis=-1)
    assert y.shape == x.shape
    assert y.dtype == x.dtype
    # Round mode should not affect shape/dtype, just numerical accuracy
    sqnr = compute_error(x, y).item()
    assert sqnr > 10, f"SQNR too low: {sqnr:.1f} dB for round_mode={round_mode}"


# =========================================================================
# Tests for mxfp8_dequantize
# =========================================================================


@pytest.mark.parametrize("axis", [-1, -2])
@pytest.mark.parametrize("shape", [(32, 256), (1024, 1024)])
@pytest.mark.parametrize("elem_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_mxfp8_dequantize(shape, axis, elem_dtype):
    """mxfp8_dequantize: shape preserved, SQNR vs original, idempotent."""
    from torchao_npu.ops.mx_ops import mxfp8_dequantize

    torch.manual_seed(0)
    x = torch.randn(*shape, device="npu", dtype=torch.bfloat16)
    config = MXQuantizeConfig(elem_dtype=elem_dtype)

    x_q, x_scale = torch_npu.npu_dynamic_mx_quant(
        x,
        axis=axis,
        dst_type=elem_dtype,
        block_size=config.block_size,
        round_mode=config.round_mode,
        scale_alg=config.scale_alg,
    )

    x_dq = mxfp8_dequantize(
        x_q, x_scale, axis=axis, block_size=config.block_size, output_shape=x.shape, output_dtype=x.dtype
    )

    assert x_dq.shape == x.shape, f"Shape mismatch: {x_dq.shape} vs {x.shape}"
    assert x_dq.dtype == x.dtype, f"Dtype mismatch: {x_dq.dtype} vs {x.dtype}"

    sqnr = compute_error(x, x_dq).item()
    threshold = 26 if elem_dtype == torch.float8_e4m3fn else 22
    assert sqnr > threshold, f"SQNR {sqnr:.1f} dB below {threshold} dB for {elem_dtype}"

    # Idempotency: requantize the dequantized output, dequantize again
    x_q2, x_scale2 = torch_npu.npu_dynamic_mx_quant(
        x_dq,
        axis=axis,
        dst_type=elem_dtype,
        block_size=config.block_size,
        round_mode=config.round_mode,
        scale_alg=config.scale_alg,
    )
    x_dq2 = mxfp8_dequantize(
        x_q2, x_scale2, axis=axis, block_size=config.block_size, output_shape=x.shape, output_dtype=x.dtype
    )

    assert torch.equal(x_dq, x_dq2), "Not idempotent"


# =========================================================================
# Tests for to_mx_then_mm (real MX quantized matmul)
# =========================================================================


@pytest.mark.parametrize("device", ["npu"])
@pytest.mark.parametrize(
    "elem_dtype, sqnr_threshold",
    [
        (torch.float8_e4m3fn, 26),
        (torch.float8_e5m2, 21),
    ],
)
def test_to_mx_then_mm_forward(device, elem_dtype, sqnr_threshold):
    """to_mx_then_mm forward produces reasonable SQNR vs bf16 baseline."""
    from torchao_npu.ops.mx_ops import to_mx_then_mm

    torch.manual_seed(0)
    m, k, n = 128, 256, 64
    a = torch.randn(m, k, device=device, dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(k, n, device=device, dtype=torch.bfloat16)

    cfg = MXQuantizeConfig(elem_dtype=elem_dtype)
    y = to_mx_then_mm(a, b, cfg, cfg)
    y_ref = a @ b

    assert y.shape == (m, n), f"Shape mismatch: {y.shape}"
    assert y.dtype == a.dtype

    sqnr = compute_error(y, y_ref).item()
    assert sqnr > sqnr_threshold, f"SQNR {sqnr:.1f} dB below {sqnr_threshold} dB for {elem_dtype}"


@pytest.mark.parametrize("device", ["npu"])
@pytest.mark.parametrize(
    "elem_dtype, sqnr_threshold",
    [
        (torch.float8_e4m3fn, 28),
        (torch.float8_e5m2, 23),
    ],
)
def test_to_mx_then_mm_backward(device, elem_dtype, sqnr_threshold):
    """to_mx_then_mm backward produces meaningful gradients vs bf16 baseline."""
    from torchao_npu.ops.mx_ops import to_mx_then_mm

    torch.manual_seed(1)
    m, k, n = 128, 256, 64
    a = torch.randn(m, k, device=device, dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(k, n, device=device, dtype=torch.bfloat16, requires_grad=True)

    a_ref = a.clone().detach().requires_grad_(True)
    b_ref = b.clone().detach().requires_grad_(True)

    cfg = MXQuantizeConfig(elem_dtype=elem_dtype)
    y = to_mx_then_mm(a, b, cfg, cfg)
    y_ref = a_ref @ b_ref

    loss = y.sum()
    loss.backward()
    loss_ref = y_ref.sum()
    loss_ref.backward()

    assert a.grad is not None and b.grad is not None
    assert a_ref.grad is not None and b_ref.grad is not None

    da_sqnr = compute_error(a.grad, a_ref.grad).item()
    db_sqnr = compute_error(b.grad, b_ref.grad).item()
    assert da_sqnr > sqnr_threshold, f"dA SQNR {da_sqnr:.1f} dB below {sqnr_threshold} dB for {elem_dtype}"
    assert db_sqnr > sqnr_threshold, f"dB SQNR {db_sqnr:.1f} dB below {sqnr_threshold} dB for {elem_dtype}"


# =========================================================================
# Tests for to_mx_then_grouped_mm (real MX quantized grouped matmul)
# =========================================================================


def _make_group_list(m, e, device):
    """Create cumsum group_list for E groups dividing M rows."""
    base = m // e
    rem = m % e
    sizes = [base + 1] * rem + [base] * (e - rem)
    return torch.tensor(sizes, device=device).cumsum(0).to(torch.int64)


@pytest.mark.parametrize("device", ["npu"])
@pytest.mark.parametrize(
    "elem_dtype, sqnr_threshold",
    [
        (torch.float8_e4m3fn, 26),
        (torch.float8_e5m2, 21),
    ],
)
def test_to_mx_then_grouped_mm_forward(device, elem_dtype, sqnr_threshold):
    """to_mx_then_grouped_mm forward produces reasonable SQNR vs bf16 baseline."""
    from torchao_npu.ops.mx_ops import to_mx_then_grouped_mm

    torch.manual_seed(0)
    m, k, n, e = 128, 256, 64, 4
    a = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    b = torch.randn(e, k, n, device=device, dtype=torch.bfloat16)
    group_list = _make_group_list(m, e, device)

    cfg = MXQuantizeConfig(elem_dtype=elem_dtype)
    y = to_mx_then_grouped_mm(a, b, group_list, cfg, cfg)

    # Reference: each expert slice
    y_ref = torch.zeros(m, n, device=device, dtype=torch.bfloat16)
    start = 0
    for i in range(e):
        end = group_list[i].item()
        y_ref[start:end] = a[start:end] @ b[i]
        start = end

    assert y.shape == (m, n), f"Shape mismatch: {y.shape}"
    assert y.dtype == a.dtype

    sqnr = compute_error(y, y_ref).item()
    assert sqnr > sqnr_threshold, f"SQNR {sqnr:.1f} dB below {sqnr_threshold} dB for {elem_dtype}"


@pytest.mark.parametrize("device", ["npu"])
@pytest.mark.parametrize(
    "elem_dtype, sqnr_threshold",
    [
        (torch.float8_e4m3fn, 28),
        (torch.float8_e5m2, 23),
    ],
)
def test_to_mx_then_grouped_mm_backward(device, elem_dtype, sqnr_threshold):
    """to_mx_then_grouped_mm backward produces meaningful gradients."""
    from torchao_npu.ops.mx_ops import to_mx_then_grouped_mm

    torch.manual_seed(1)
    m, k, n, e = 128, 256, 64, 4
    a = torch.randn(m, k, device=device, dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(e, k, n, device=device, dtype=torch.bfloat16, requires_grad=True)
    group_list = _make_group_list(m, e, device)

    a_ref = a.clone().detach().requires_grad_(True)
    b_ref = b.clone().detach().requires_grad_(True)

    cfg = MXQuantizeConfig(elem_dtype=elem_dtype)
    y = to_mx_then_grouped_mm(a, b, group_list, cfg, cfg)

    # Reference
    y_ref = torch.zeros(m, n, device=device, dtype=torch.bfloat16)
    start = 0
    for i in range(e):
        end = group_list[i].item()
        y_ref[start:end] = a_ref[start:end] @ b_ref[i]
        start = end

    loss = y.sum()
    loss.backward()
    loss_ref = y_ref.sum()
    loss_ref.backward()

    assert a.grad is not None and b.grad is not None
    assert a_ref.grad is not None and b_ref.grad is not None

    da_sqnr = compute_error(a.grad, a_ref.grad).item()
    db_sqnr = compute_error(b.grad, b_ref.grad).item()
    assert da_sqnr > sqnr_threshold, f"dA SQNR {da_sqnr:.1f} dB below {sqnr_threshold} dB for {elem_dtype}"
    assert db_sqnr > sqnr_threshold, f"dB SQNR {db_sqnr:.1f} dB below {sqnr_threshold} dB for {elem_dtype}"


# =========================================================================
# Tests for to_mx_then_bmm (real MX quantized batched matmul)
# =========================================================================


@pytest.mark.parametrize("device", ["npu"])
@pytest.mark.parametrize(
    "elem_dtype, b, m, k, n, sqnr_threshold",
    [
        (torch.float8_e4m3fn, 4, 2048, 4096, 2048, 27.5),
        (torch.float8_e5m2, 4, 2048, 4096, 2048, 21.5),
    ],
)
def test_to_mx_then_bmm_forward(device, elem_dtype, b, m, k, n, sqnr_threshold):
    """to_mx_then_bmm forward produces reasonable SQNR vs bf16 baseline."""
    from torchao_npu.ops.mx_ops import to_mx_then_bmm

    torch.manual_seed(0)
    act = torch.randn(b, m, k, device=device, dtype=torch.bfloat16)
    weight = torch.randn(b, k, n, device=device, dtype=torch.bfloat16)

    cfg = MXQuantizeConfig(elem_dtype=elem_dtype)
    y = to_mx_then_bmm(act, weight, cfg, cfg)
    y_ref = torch.bmm(act, weight)

    assert y.shape == (b, m, n), f"Shape mismatch: {y.shape}"
    assert y.dtype == act.dtype

    sqnr = compute_error(y, y_ref).item()
    assert sqnr > sqnr_threshold, f"SQNR {sqnr:.1f} dB below {sqnr_threshold} dB for {elem_dtype}"


@pytest.mark.parametrize("device", ["npu"])
@pytest.mark.parametrize(
    "elem_dtype, b, m, k, n, sqnr_threshold",
    [
        (torch.float8_e4m3fn, 4, 2048, 4096, 2048, 30.5),
        (torch.float8_e5m2, 4, 2048, 4096, 2048, 24.5),
    ],
)
def test_to_mx_then_bmm_backward(device, elem_dtype, b, m, k, n, sqnr_threshold):
    """to_mx_then_bmm backward produces meaningful batched gradients."""
    from torchao_npu.ops.mx_ops import to_mx_then_bmm

    torch.manual_seed(1)
    act = torch.randn(b, m, k, device=device, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(b, k, n, device=device, dtype=torch.bfloat16, requires_grad=True)

    act_ref = act.clone().detach().requires_grad_(True)
    weight_ref = weight.clone().detach().requires_grad_(True)

    cfg = MXQuantizeConfig(elem_dtype=elem_dtype)
    y = to_mx_then_bmm(act, weight, cfg, cfg)
    y_ref = torch.bmm(act_ref, weight_ref)

    loss = y.sum()
    loss.backward()
    loss_ref = y_ref.sum()
    loss_ref.backward()

    assert act.grad is not None and weight.grad is not None
    assert act_ref.grad is not None and weight_ref.grad is not None

    dA_sqnr = compute_error(act.grad, act_ref.grad).item()
    dB_sqnr = compute_error(weight.grad, weight_ref.grad).item()
    assert dA_sqnr > sqnr_threshold, f"dA SQNR {dA_sqnr:.1f} dB below {sqnr_threshold} dB for {elem_dtype}"
    assert dB_sqnr > sqnr_threshold, f"dB SQNR {dB_sqnr:.1f} dB below {sqnr_threshold} dB for {elem_dtype}"


# =========================================================================
# Pre-quantized MXTensor operands
# =========================================================================


def _mx_inputs(op, *, transpose_weight=False):
    groups = ()
    if op is mx_ops.to_mx_then_mm:
        a_shape, b_shape = (128, 256), (256, 64)
    elif op is mx_ops.to_mx_then_bmm:
        a_shape, b_shape = (2, 64, 128), (2, 128, 64)
    else:
        a_shape, b_shape = (128, 64), (4, 64, 128)
        groups = (_make_group_list(128, 4, "npu"),)
    generator = torch.Generator(device="npu").manual_seed(0)
    a = torch.randn(a_shape, device="npu", dtype=torch.bfloat16, generator=generator)
    if transpose_weight:
        b_shape = (*b_shape[:-2], b_shape[-1], b_shape[-2])
    b = torch.randn(b_shape, device="npu", dtype=torch.bfloat16, generator=generator)
    return a, b.transpose(-1, -2) if transpose_weight else b, groups


def _mx_config_mismatch_cases():
    return [
        pytest.param(MXQuantizeConfig(block_size=64), MXQuantizeConfig(), id="block_size"),
        pytest.param(MXQuantizeConfig(scale_alg=0), MXQuantizeConfig(), id="scale_alg"),
        pytest.param(
            MXQuantizeConfig(elem_dtype=torch.float4_e2m1fn_x2, round_mode="floor"),
            MXQuantizeConfig(elem_dtype=torch.float4_e2m1fn_x2, round_mode="rint"),
            id="round_mode",
        ),
    ]


@pytest.mark.parametrize(
    "op, operand",
    [
        pytest.param(mx_ops.to_mx_then_mm, "activation", id="mm-activation"),
        pytest.param(mx_ops.to_mx_then_mm, "weight", id="mm-weight"),
        pytest.param(mx_ops.to_mx_then_mm, "dual_weight", id="mm-dual-weight"),
        pytest.param(mx_ops.to_mx_then_bmm, "activation", id="bmm-activation"),
        pytest.param(mx_ops.to_mx_then_bmm, "dual_activation", id="bmm-dual-activation"),
        pytest.param(mx_ops.to_mx_then_bmm, "weight", id="bmm-weight"),
        pytest.param(mx_ops.to_mx_then_grouped_mm, "activation", id="grouped_mm-activation"),
        pytest.param(mx_ops.to_mx_then_grouped_mm, "weight", id="grouped_mm-weight"),
    ],
)
def test_accepts_pre_quantized_operand(op, operand):
    cfg = MXQuantizeConfig()
    a, b, groups = _mx_inputs(op, transpose_weight=operand in ("weight", "dual_weight"))
    a_ref = a.clone().requires_grad_(True)
    b_ref = b.clone().requires_grad_(True)
    out_ref = op(a_ref, b_ref, *groups, cfg, cfg)
    out_ref.sum().backward()

    mx_a, mx_b = a, b
    if operand in ("weight", "dual_weight"):
        mx_b = DualAxisMXTensor.from_hp(b, cfg)
        if operand == "weight":
            mx_b = mx_b.to_mx_tensor(quant_axis=-2)
    elif op is mx_ops.to_mx_then_grouped_mm:
        mx_a = MXTensor.from_hp(a, cfg, axis=-1)
    else:
        mx_a = DualAxisMXTensor.from_hp(a, cfg)
        if operand == "activation":
            mx_a = mx_a.to_mx_tensor(quant_axis=-1)
    mx_a.requires_grad_(True)
    mx_b.requires_grad_(True)
    out = op(mx_a, mx_b, *groups, cfg, cfg)
    out.sum().backward()

    # Only a gradient that needs a reconstructed quantization axis may differ.
    assert torch.equal(out, out_ref)
    if operand == "weight":
        dgrad_sqnr = compute_error(mx_a.grad, a_ref.grad).item()
        assert dgrad_sqnr > 20.0, f"dgrad SQNR {dgrad_sqnr:.2f} dB"
    else:
        assert torch.equal(mx_a.grad, a_ref.grad)
    if operand == "activation":
        wgrad_sqnr = compute_error(mx_b.grad, b_ref.grad).item()
        assert wgrad_sqnr > 20.0, f"wgrad SQNR {wgrad_sqnr:.2f} dB"
    else:
        assert torch.equal(mx_b.grad, b_ref.grad)


@pytest.mark.parametrize(
    "op, from_dual, grad_operand",
    [
        pytest.param(mx_ops.to_mx_then_mm, False, "activation", id="mm-single-axis"),
        pytest.param(mx_ops.to_mx_then_bmm, True, "weight", id="bmm-dual-axis-slice"),
        pytest.param(mx_ops.to_mx_then_grouped_mm, False, "weight", id="grouped_mm-single-axis"),
    ],
)
def test_rejects_mx_weight_with_strided_quant_axis_before_backward(op, from_dual, grad_operand):
    cfg = MXQuantizeConfig()
    a, b, groups = _mx_inputs(op)
    if from_dual:
        mx_b = DualAxisMXTensor.from_hp(b, cfg).to_mx_tensor(quant_axis=-2)
    else:
        mx_b = MXTensor.from_hp(b, cfg, axis=-2)
    a.requires_grad_(grad_operand == "activation")
    mx_b.requires_grad_(grad_operand == "weight")
    assert mx_b.qdata.stride(-2) != 1

    with pytest.raises(ValueError, match="unit stride"):
        op(a, mx_b, *groups, cfg, cfg)


@pytest.mark.parametrize("grad_enabled", [False, True], ids=["no_grad", "frozen_inputs"])
def test_mm_allows_strided_mx_weight_without_backward(grad_enabled):
    cfg = MXQuantizeConfig()
    a = torch.ones(128, 64, device="npu", dtype=torch.bfloat16)
    b = torch.ones(64, 128, device="npu", dtype=torch.bfloat16)
    mx_b = MXTensor.from_hp(b, cfg, axis=-2).requires_grad_(not grad_enabled)

    with torch.set_grad_enabled(grad_enabled):
        out = mx_ops.to_mx_then_mm(a, mx_b, cfg, cfg)

    assert not out.requires_grad
    assert torch.equal(out, a @ b)


@pytest.mark.parametrize("op", [mx_ops.to_mx_then_mm, mx_ops.to_mx_then_grouped_mm])
@pytest.mark.parametrize(
    "pre_config, call_config",
    _mx_config_mismatch_cases(),
)
def test_rejects_mx_activation_with_a_different_config(op, pre_config, call_config):
    a, b, groups = _mx_inputs(op)
    mx_a = MXTensor.from_hp(a, pre_config, axis=-1)
    with pytest.raises(ValueError, match="not consistent with ``config_A``"):
        op(mx_a, b, *groups, call_config, MXQuantizeConfig())


@pytest.mark.parametrize("op", [mx_ops.to_mx_then_bmm, mx_ops.to_mx_then_grouped_mm])
def test_rejects_mx_activation_quantized_along_the_wrong_axis(op):
    a, b, groups = _mx_inputs(op)
    mx_a = MXTensor.from_hp(a, MXQuantizeConfig(), axis=-2)
    with pytest.raises(ValueError, match="must be quantized along its last dim"):
        op(mx_a, b, *groups, MXQuantizeConfig(), MXQuantizeConfig())


def test_mm_rejects_mx_weight_quantized_along_the_wrong_axis():
    a, b, _ = _mx_inputs(mx_ops.to_mx_then_mm)
    mx_b = MXTensor.from_hp(b, MXQuantizeConfig(), axis=-1)
    with pytest.raises(ValueError, match="must be quantized along its second-to-last dim"):
        mx_ops.to_mx_then_mm(a, mx_b, MXQuantizeConfig(), MXQuantizeConfig())


@pytest.mark.parametrize("pre_config, call_config", _mx_config_mismatch_cases()[:2])
def test_mm_rejects_mx_weight_with_a_different_config(pre_config, call_config):
    a, b, _ = _mx_inputs(mx_ops.to_mx_then_mm)
    mx_b = MXTensor.from_hp(b, pre_config, axis=-2)
    with pytest.raises(ValueError, match="not consistent with ``config_B``"):
        mx_ops.to_mx_then_mm(a, mx_b, call_config, call_config)


def test_mm_rejects_pre_quantized_weight_of_another_class():
    a, b, _ = _mx_inputs(mx_ops.to_mx_then_mm)
    mx_b = BlockMXTensor.from_hp(b, BlockMXQuantizeConfig())
    with pytest.raises(TypeError, match="B must be a high precision tensor, an ``MXTensor`` or a ``DualAxisMXTensor``"):
        mx_ops.to_mx_then_mm(a, mx_b, MXQuantizeConfig(), MXQuantizeConfig())


def test_bmm_rejects_pre_quantized_activation_of_another_class():
    a, b, _ = _mx_inputs(mx_ops.to_mx_then_bmm)
    mx_a = BlockMXTensor.from_hp(a, BlockMXQuantizeConfig())
    with pytest.raises(TypeError, match="A must be a high precision tensor, an ``MXTensor`` or a ``DualAxisMXTensor``"):
        mx_ops.to_mx_then_bmm(mx_a, b, MXQuantizeConfig(), MXQuantizeConfig())


def test_grouped_mm_rejects_pre_quantized_activation_of_another_class():
    """A ``DualAxisMXTensor`` cannot provide the group-aware wgrad form."""
    a, b, groups = _mx_inputs(mx_ops.to_mx_then_grouped_mm)
    mx_a = DualAxisMXTensor.from_hp(a, MXQuantizeConfig())
    with pytest.raises(TypeError, match="A must be a high precision tensor or an MXTensor"):
        mx_ops.to_mx_then_grouped_mm(mx_a, b, *groups, MXQuantizeConfig(), MXQuantizeConfig())
