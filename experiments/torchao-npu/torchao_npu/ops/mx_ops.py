# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch_npu

from torchao_npu.quantization.quant_configs import MXQuantizeConfig, _same_mx_quant_config
from torchao_npu.quantization.quant_primitives.mx import mxfp4_dequantize
from torchao_npu.quantized_tensors import DualAxisMXTensor, GroupedMXTensor, MXTensor
from torchao_npu.quantized_tensors.base_quantized_tensor import BaseQuantizedTensor

__all__ = [
    "mxfp4_fake_quantize",
    "mxfp8_dequantize",
    "to_mx_then_bmm",
    "to_mx_then_grouped_mm",
    "to_mx_then_mm",
]


class MXFP4FakeQuantize(torch.autograd.Function):
    """MX FP4 fake quantize via autograd.Function.

    Forward:  quantize to FP4 via ``npu_dynamic_mx_quant``,
              then dequantize back via ``mxfp4_dequantize``.
    Backward: straight-through estimator (gradient passes through unchanged).

    Takes an ``MXQuantizeConfig`` as a single extra argument.
    """

    @staticmethod
    def forward(ctx, hp: torch.Tensor, config: MXQuantizeConfig, axis: int = -1):  # pyrefly: ignore [bad-override]
        weight_mx, w_scale = torch_npu.npu_dynamic_mx_quant(
            hp,
            dst_type=config.npu_elem_dtype,
            axis=axis,
            block_size=config.block_size,
            round_mode=config.round_mode,
            scale_alg=config.scale_alg,
            dst_type_max=config.dst_type_max,
        )
        return mxfp4_dequantize(
            weight_mx,
            w_scale,
            axis=axis,
            block_size=config.block_size,
            output_shape=hp.shape,
            output_dtype=hp.dtype,
        )

    @staticmethod
    def backward(ctx, grad_output):  # pyrefly: ignore [bad-override]
        return grad_output, None, None


def mxfp4_fake_quantize(
    hp: torch.Tensor,
    config: MXQuantizeConfig,
    axis: int = -1,
) -> torch.Tensor:
    """Thin wrapper around ``MXFP4FakeQuantize.apply``."""
    assert config.elem_dtype is torch.float4_e2m1fn_x2, (
        f"mxfp4_fake_quantize only supports elem_dtype=torch.float4_e2m1fn_x2, got {config.elem_dtype}"
    )
    return MXFP4FakeQuantize.apply(hp, config, axis)


def mxfp8_dequantize(
    data: torch.Tensor,
    scale: torch.Tensor,
    axis: int,
    block_size: int,
    output_shape: torch.Size,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize MXFP8 data from ``torch_npu.npu_dynamic_mx_quant`` output.

    Unlike ``mxfp4_dequantize``, FP8 uses 1 byte per value so no LUT-based
    nibble unpacking is needed. The scale format (E8M0, paired) is the same.

    Args:
        data: FP8 tensor (output y from npu_dynamic_mx_quant).
              Shape matches the original input shape.
        scale: uint8 E8M0 tensor (output mxscale_out).
               ndim = data.ndim + 1, with a trailing 2 dim packing scale pairs.
        axis: Quantization axis used in npu_dynamic_mx_quant.
        block_size: Block size used in npu_dynamic_mx_quant.
        output_dtype: Target dtype for the dequantized output.
    """
    assert output_shape[axis] % block_size == 0, f"quant dim must be divisible by block_size ({block_size})"

    orig_shape = output_shape
    pos_axis = axis if axis >= 0 else axis + data.ndim
    qdim = orig_shape[pos_axis]
    num_blocks = qdim // block_size

    # Convert FP8 → output dtype (no nibble unpacking needed)
    values = data.to(output_dtype)

    # Unpack scale (same paired E8M0 format as mxfp4_dequantize)
    s = scale.to(torch.uint8)
    s = s.movedim(-1, pos_axis + 1)
    s = s.flatten(pos_axis, pos_axis + 1)  # [..., packed_blocks*2, ...]
    s = s.narrow(pos_axis, 0, num_blocks)  # trim padding when num_blocks is odd

    # E8M0 uint8 → bf16 scale: 2^(e - 127)
    s = torch.exp2(s.to(torch.bfloat16) - 127.0)

    # Block-wise broadcast multiply
    values = values.unflatten(pos_axis, (num_blocks, block_size))
    s = s.unsqueeze(pos_axis + 1)

    result = values * s  # broadcasts over block_size
    result = result.reshape(orig_shape)

    return result.to(output_dtype)


# =========================================================================
# Real MX quantized matmul ops
# =========================================================================


def _maybe_quantize_activation_operand(
    a: torch.Tensor,
    config_a: MXQuantizeConfig,
) -> tuple[MXTensor, MXTensor]:
    """Return the activation operand ``A`` as its forward / backward forms.

    The forward form is quantized along ``dim=-1`` (the contracting dim), the
    backward form along ``dim=-2`` (the wgrad's contracting dim).

    - a pre-quantized ``MXTensor`` must hold the forward form and is reused; its
      ``dim=-2`` form is rebuilt by
      :func:`_retrieve_backward_operands_and_maybe_requantize`;
    - a pre-quantized ``DualAxisMXTensor`` provides both forms through
      ``to_mx_tensor``;
    - a high-precision ``A`` is dual-axis quantized with
      ``DualAxisMXTensor.from_hp``.

    Returns:
        ``A``'s ``dim=-1`` and ``dim=-2`` forms.

    Raises:
        ValueError: If a pre-quantized ``A`` carries a different
            ``quant_config``, or an ``MXTensor`` ``A`` is not quantized along
            its last dim.
        TypeError: If ``A`` is pre-quantized but neither an ``MXTensor`` nor a
            ``DualAxisMXTensor``.
    """
    if isinstance(a, (MXTensor, DualAxisMXTensor)) and not _same_mx_quant_config(a.quant_config, config_a):
        raise ValueError(
            "The quantization configuration of the pre-quantized ``A`` is not consistent with ``config_A``, "
            f"``A.quant_config`` is {a.quant_config}, "
            f"``config_A`` is {config_a}."
        )

    if isinstance(a, MXTensor):
        if a.quant_axis != a.ndim - 1:
            raise ValueError(
                "The pre-quantized ``MXTensor`` ``A`` must be quantized along its last dim, "
                f"got quant_axis={a.quant_axis} for a {a.ndim}D tensor."
            )
        forward_a = a
        backward_a = a

    elif isinstance(a, DualAxisMXTensor):
        forward_a = a.to_mx_tensor(quant_axis=-1)
        backward_a = a.to_mx_tensor(quant_axis=-2)

    elif isinstance(a, BaseQuantizedTensor):
        raise TypeError(
            f"A must be a high precision tensor, an ``MXTensor`` or a ``DualAxisMXTensor``, got {type(a).__name__}."
        )

    else:
        dual_axis_mx_a = DualAxisMXTensor.from_hp(a, config_a)
        forward_a = dual_axis_mx_a.to_mx_tensor(quant_axis=-1)
        backward_a = dual_axis_mx_a.to_mx_tensor(quant_axis=-2)

    return forward_a, backward_a


def _validate_mx_weight_layout(a: torch.Tensor, b: torch.Tensor) -> None:
    """Check grad mode before Function.apply, since forward itself runs with gradients disabled."""
    if not isinstance(b, MXTensor) or b.quant_axis != b.ndim - 2:
        return
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad) and b.qdata.stride(-2) != 1:
        raise ValueError(
            "Backward dequantization of an ``MXTensor`` weight requires unit stride along dim=-2, "
            f"got B.qdata.stride(-2)={b.qdata.stride(-2)}. "
            "Quantize a transposed [..., N, K] weight or pass a DualAxisMXTensor."
        )


def _maybe_quantize_weight_operand(
    b: torch.Tensor,
    config_b: MXQuantizeConfig,
) -> tuple[MXTensor, MXTensor]:
    """Return the weight operand ``B`` as its forward / backward forms.

    The forward form is quantized along ``dim=-2`` (the contracting dim), the
    backward form along ``dim=-1`` (the dgrad's contracting dim).

    - a pre-quantized ``MXTensor`` must hold the forward form and is reused; its
      ``dim=-1`` form is rebuilt in the backward by
      :func:`_retrieve_backward_operands_and_maybe_requantize` (``mm`` / ``bmm``) or
      :func:`_retrieve_gmm_backward_operands_and_maybe_requantize` (``grouped_mm``);
    - a pre-quantized ``DualAxisMXTensor`` provides both forms through
      ``to_mx_tensor``;
    - a high-precision ``B`` is dual-axis quantized with
      ``DualAxisMXTensor.from_hp``.

    Returns:
        ``B``'s ``dim=-2`` and ``dim=-1`` forms.

    Raises:
        ValueError: If a pre-quantized ``B`` carries a different
            ``quant_config``, or an ``MXTensor`` ``B`` is not quantized along
            ``dim=-2``.
        TypeError: If ``B`` is pre-quantized but neither an ``MXTensor`` nor a
            ``DualAxisMXTensor``.
    """
    if isinstance(b, (MXTensor, DualAxisMXTensor)) and not _same_mx_quant_config(b.quant_config, config_b):
        raise ValueError(
            "The quantization configuration of the pre-quantized ``B`` is not consistent with ``config_B``, "
            f"``B.quant_config`` is {b.quant_config}, "
            f"``config_B`` is {config_b}."
        )

    if isinstance(b, MXTensor):
        if b.quant_axis != b.ndim - 2:
            raise ValueError(
                "The pre-quantized ``MXTensor`` ``B`` must be quantized along its second-to-last dim, "
                f"got quant_axis={b.quant_axis} for a {b.ndim}D tensor."
            )
        forward_b = b
        backward_b = b

    elif isinstance(b, DualAxisMXTensor):
        forward_b = b.to_mx_tensor(quant_axis=-2)
        backward_b = b.to_mx_tensor(quant_axis=-1)

    elif isinstance(b, BaseQuantizedTensor):
        raise TypeError(
            f"B must be a high precision tensor, an ``MXTensor`` or a ``DualAxisMXTensor``, got {type(b).__name__}."
        )

    else:
        dual_axis_mx_b = DualAxisMXTensor.from_hp(b, config_b)
        forward_b = dual_axis_mx_b.to_mx_tensor(quant_axis=-2)
        backward_b = dual_axis_mx_b.to_mx_tensor(quant_axis=-1)

    return forward_b, backward_b


def _maybe_quantize_operands_then_save_for_backward(
    ctx,
    a: torch.Tensor,
    b: torch.Tensor,
    config_a: MXQuantizeConfig,
    config_b: MXQuantizeConfig,
) -> tuple[MXTensor, MXTensor]:
    """Quantize the operands unless already quantized, return the forward forms
    and save the backward forms.

    ``A`` goes through :func:`_maybe_quantize_activation_operand` and ``B`` through
    :func:`_maybe_quantize_weight_operand`. The unbatched ``mm`` flattens ``A`` to
    2D before this call, so its row blocks run across every leading dim.

    Saves ``A``'s ``dim=-2`` form and ``B``'s ``dim=-1`` form, both as
    :class:`~torchao_npu.quantized_tensors.mx_tensor.MXTensor`, for the backward.

    Returns:
        ``A``'s ``dim=-1`` and ``B``'s ``dim=-2`` form.

    Raises:
        ValueError: If a pre-quantized operand carries a different
            ``quant_config``, or an ``MXTensor`` operand is not quantized along
            the dim the forward needs.
        TypeError: If an operand is pre-quantized but neither an ``MXTensor`` nor
            a ``DualAxisMXTensor``.
    """
    forward_a, backward_a = _maybe_quantize_activation_operand(a, config_a)
    forward_b, backward_b = _maybe_quantize_weight_operand(b, config_b)

    ctx.save_for_backward(backward_a, backward_b)

    return forward_a, forward_b


def _retrieve_backward_operands_and_maybe_requantize(ctx) -> tuple[MXTensor, MXTensor]:
    """Return the saved ``A``/``B`` in the forms the backward GEMMs need.

    The saved ``A`` must be quantized along ``dim=-2`` and the saved ``B`` along
    ``dim=-1``; the ``DualAxisMXTensor`` and high-precision paths save exactly those
    forms. A saved ``dim=-1`` ``A`` (or ``dim=-2`` ``B``) means the operand arrived
    pre-quantized as an ``MXTensor`` holding only its forward form: the backward form
    does not exist, so it is rebuilt by dequantizing along the stored axis and
    requantizing along the other one.
    """
    backward_a, backward_b = ctx.saved_tensors

    assert isinstance(backward_a, MXTensor), (
        f"Expected the saved ``A`` to be an ``MXTensor``, got {type(backward_a).__name__}."
    )
    assert isinstance(backward_b, MXTensor), (
        f"Expected the saved ``B`` to be an ``MXTensor``, got {type(backward_b).__name__}."
    )

    if backward_a.quant_axis == backward_a.ndim - 1:
        backward_a = MXTensor.from_hp(backward_a.dequantize(), quant_config=backward_a.quant_config, axis=-2)

    if backward_b.quant_axis == backward_b.ndim - 2:
        backward_b = MXTensor.from_hp(backward_b.dequantize(), quant_config=backward_b.quant_config, axis=-1)

    return backward_a, backward_b


class _MXQuantMM(torch.autograd.Function):
    """Per-axis MX matrix multiply: ``A[M,K] @ B[K,N] = Y[M,N]``.

    - A can be a high precision tensor or an MXTensor quantized along its last dim
      (it is flattened to 2D first, so it can be n-dimensional)
    - B can be a high precision tensor, a DualAxisMXTensor, or an MXTensor quantized
      along dim=-2

    If either operand is in high precision, it is quantized first, then multiplied.

    Forward:
        - Low-precision matmul contracting over K.
        - The quantized operands are saved in ctx for the backward.


    Backward (``dY = grad_output``):
        - dY is dual-axis quantized using A's config.
        - dgrad ``dA = dY @ B^T`` (contract over N)
        - wgrad ``dB = A^T @ dY`` (contract over M)
        - All multiplications are done in low precision.
    """

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx,
        A: torch.Tensor,
        B: torch.Tensor,
        config_A: MXQuantizeConfig,
        config_B: MXQuantizeConfig,
    ):
        assert A.ndim >= 2, f"A must be >=2D, got {A.ndim}D"
        assert B.ndim == 2, f"B must be 2D, got {B.ndim}D"
        assert A.shape[-1] == B.shape[-2], f"contracting dim mismatch: A[-1]={A.shape[-1]} != B[-2]={B.shape[-2]}"

        forward_a, forward_b = _maybe_quantize_operands_then_save_for_backward(
            ctx, A.reshape(-1, A.shape[-1]), B, config_A, config_B
        )

        # Low-precision matmul, contracting over K. The operand classes own the
        # kernel call and its per-config dtypes.
        y = torch.mm(forward_a, forward_b)

        if A.ndim != 2:
            y = y.reshape(*A.shape[:-1], *y.shape[1:])

        return y

    @staticmethod
    def backward(ctx, dY: torch.Tensor):  # pyrefly: ignore [bad-override]
        mx_a, mx_b = _retrieve_backward_operands_and_maybe_requantize(ctx)

        # dY is quantized along both axes with A's config, providing both GEMMs'
        # dY operands below.
        dual_axis_mx_y = DualAxisMXTensor.from_hp(
            dY.reshape(-1, dY.shape[-1]), mx_a.quant_config, act_quant_config=mx_a.quant_config
        )
        mx_dy_1 = dual_axis_mx_y.to_mx_tensor(quant_axis=-1)
        mx_dy_2 = dual_axis_mx_y.to_mx_tensor(quant_axis=-2)

        # dgrad: dA = dY @ B^T (contract over N) -- dY's -1 form against the saved
        # B form transposed.
        da = torch.mm(mx_dy_1, mx_b.transpose(-1, -2))

        # wgrad: dB = A^T @ dY (contract over M) -- the saved A form transposed
        # against dY's -2 form.
        db = torch.mm(mx_a.transpose(-1, -2), mx_dy_2)

        if dY.ndim != 2:
            da = da.reshape(*dY.shape[:-1], *da.shape[1:])

        return da, db, None, None


def to_mx_then_mm(
    A: torch.Tensor,
    B: torch.Tensor,
    config_A: MXQuantizeConfig,
    config_B: MXQuantizeConfig,
) -> torch.Tensor:
    """Per-axis MX quantized matrix multiply: ``A @ B``.

    ``A`` can be n-dimensional (n >= 2); leading dimensions are flattened
    before quantization and restored in the output.  ``B`` must be 2D.

    ``A`` may be high precision or an ``MXTensor`` quantized along its last dim;
    ``B`` may be high precision, a ``DualAxisMXTensor``, or an ``MXTensor``
    quantized along ``dim=-2``. A pre-quantized operand that lacks the other
    backward form is dequantized and re-quantized once in the backward.

    Quantization configs are drawn from ``config_A`` (for A and dY) and
    ``config_B`` (for B).

    When gradients are enabled and either input requires grad, a single-axis
    ``MXTensor`` weight must have ``B.qdata.stride(-2) == 1`` for dequantization.

    Args:
        A: Shape ``(..., M, K)`` (n >= 2).
        B: Shape ``(K, N)``.
        config_A: Config for A's quantization.
        config_B: Config for B's quantization.

    Returns:
        Output tensor, shape ``(..., M, N)``, dtype matching ``A``.
    """
    _validate_mx_weight_layout(A, B)
    return _MXQuantMM.apply(A, B, config_A, config_B)


def _grouped_mx_rows(tensor: torch.Tensor, config: MXQuantizeConfig, *, name: str) -> MXTensor:
    """Reuse a matching row-wise activation or gradient received from the dispatcher."""
    if isinstance(tensor, MXTensor):
        if not _same_mx_quant_config(tensor.quant_config, config):
            raise ValueError(
                f"The quantization configuration of the pre-quantized ``{name}`` is not consistent with ``config_A``, "
                f"``{name}.quant_config`` is {tensor.quant_config}, ``config_A`` is {config}."
            )
        if tensor.quant_axis != tensor.ndim - 1:
            raise ValueError(
                f"The pre-quantized ``MXTensor`` ``{name}`` must be quantized along its last dim, "
                f"got quant_axis={tensor.quant_axis} for a {tensor.ndim}D tensor."
            )
        return tensor
    if isinstance(tensor, BaseQuantizedTensor):
        raise TypeError(f"{name} must be a high precision tensor or an MXTensor, got {type(tensor).__name__}.")
    return MXTensor.from_hp(tensor, config, axis=-1)


def _maybe_quantize_gmm_operands_then_save_for_backward(
    ctx,
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    config_a: MXQuantizeConfig,
    config_b: MXQuantizeConfig,
) -> tuple[MXTensor, MXTensor]:
    """Quantize the grouped matmul's operands, return the forward forms and save the
    backward forms.

    ``A`` is either high precision or a pre-quantized ``MXTensor`` quantized along
    its last dim. A high-precision ``A`` is quantized along ``dim=-1`` (the
    contracting dim) for the forward, and along ``dim=-2`` with a group-aware quant
    op for the wgrad. A pre-quantized ``A`` provides its ``dim=-1`` form only; its
    group-aware ``dim=-2`` form is rebuilt in
    :func:`_retrieve_gmm_backward_operands_and_maybe_requantize`.

    ``B`` goes through :func:`_maybe_quantize_weight_operand`.

    Saves ``A``'s ``dim=-2`` form -- a group-aware
    :class:`~torchao_npu.quantized_tensors.grouped_mx_tensor.GroupedMXTensor` for a
    high-precision ``A``, or the ``MXTensor`` itself -- and ``B``'s ``dim=-1`` form
    (a pre-quantized ``MXTensor`` ``B`` is saved as its ``dim=-2`` forward form
    instead and rebuilt in the backward), plus the group offsets, for the backward.

    Returns:
        ``A``'s ``dim=-1`` and ``B``'s ``dim=-2`` form, for the forward grouped matmul.

    Raises:
        ValueError: If a pre-quantized ``A`` carries a different
            ``quant_config``, or an ``MXTensor`` ``A`` is not quantized along
            its last dim.
        TypeError: If ``A`` is pre-quantized but not an ``MXTensor`` -- notably a
            ``DualAxisMXTensor``, whose stored forms cannot provide the group-aware
            wgrad form.
    """
    forward_a = _grouped_mx_rows(a, config_a, name="A")
    # Defer the group-aware M-dim quantization of received rows until wgrad.
    backward_a = a if isinstance(a, MXTensor) else GroupedMXTensor.from_hp(a, offs, config_a)

    forward_b, backward_b = _maybe_quantize_weight_operand(b, config_b)

    ctx.save_for_backward(backward_a, backward_b, offs)

    return forward_a, forward_b


def _retrieve_gmm_backward_operands_and_maybe_requantize(ctx) -> tuple[GroupedMXTensor, MXTensor, torch.Tensor]:
    """Return the saved ``A``/``B``/offsets in the forms the grouped backward needs.

    A saved ``GroupedMXTensor`` (the high-precision path) is reused as is. A saved
    ``MXTensor`` means ``A`` arrived pre-quantized along its last dim: its group-aware
    ``dim=-2`` form is rebuilt from its dequantized values.

    The dgrad needs ``B`` quantized along ``dim=-1`` (that dim becomes the contracting
    one after the transpose); the high-precision and ``DualAxisMXTensor`` paths save
    exactly that form, while a pre-quantized ``MXTensor`` ``B`` holds its ``dim=-2``
    forward form and is rebuilt the same way as ``A``.
    """
    backward_a, mx_b, offs = ctx.saved_tensors

    if isinstance(backward_a, GroupedMXTensor):
        grouped_mx_a = backward_a

    elif isinstance(backward_a, MXTensor):
        grouped_mx_a = GroupedMXTensor.from_hp(backward_a.dequantize(), offs, quant_config=backward_a.quant_config)

    else:
        raise TypeError(
            f"Expected the saved ``A`` to be an ``MXTensor`` or a ``GroupedMXTensor``, got {type(backward_a).__name__}."
        )

    assert isinstance(mx_b, MXTensor), f"Expected the saved ``B`` to be an ``MXTensor``, got {type(mx_b).__name__}."

    if mx_b.quant_axis == mx_b.ndim - 2:
        mx_b = MXTensor.from_hp(mx_b.dequantize(), quant_config=mx_b.quant_config, axis=-1)

    return grouped_mx_a, mx_b, offs


class _MXQuantGroupedMM(torch.autograd.Function):
    """Per-axis MX quantized grouped matmul: ``A[M,K] @ B[E,K,N] = Y[M,N]``.

    Rows of ``A`` are partitioned into ``E`` groups via ``group_list``
    (cumsum offsets, length ``E``). Each slice ``A[group_list[i-1]:group_list[i]]``
    is multiplied by ``B[i]``.

    - A must be a high precision tensor or an MXTensor quantized along its last dim
    - B can be a high precision tensor, a DualAxisMXTensor, or an MXTensor quantized
      along dim=-2

    If either operand is in high precision, it is quantized first, then multiplied.

    Quantization:
    - A's K-dim (contraction):  ``npu_dynamic_mx_quant(axis=-1)`` (params from
                                ``config_A``); skipped when ``A`` is already an
                                ``MXTensor``
    - A's M-dim (for wgrad):    ``npu_grouped_dynamic_mx_quant`` (zero-boundary padded;
                                params from ``config_A``)
    - B:                        ``npu_dynamic_mx_quant_with_dual_axis`` (params from
                                ``config_B``)

    Forward:
        - Low-precision grouped matmul contracting over K.
        - Quantized version of A and B are saved in ctx for backward.
        - A's M-dim form is quantized by a group-aware op, so it is a
          :class:`~torchao_npu.quantized_tensors.grouped_mx_tensor.GroupedMXTensor`.


    Backward (``dY = grad_output``):
        - A matching last-axis MXTensor dY is reused for dgrad. Only wgrad
          needs a new group-aware quantization of its dequantized values.
        - dgrad ``dA = dY @ B^T`` (contract over N)
        - wgrad ``dB = A^T @ dY`` (contract over M, ``group_type=2``).
        - All multiplications are done in low precision.
    """

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx,
        A: torch.Tensor,
        B: torch.Tensor,
        group_list: torch.Tensor,
        config_A: MXQuantizeConfig,
        config_B: MXQuantizeConfig,
    ):
        assert A.ndim == 2, f"A must be 2D, got {A.ndim}D"
        assert B.ndim == 3, f"B must be 3D, got {B.ndim}D"
        assert A.shape[-1] == B.shape[-2], f"contracting dim mismatch: A[-1]={A.shape[-1]} != B[-2]={B.shape[-2]}"

        forward_a, forward_b = _maybe_quantize_gmm_operands_then_save_for_backward(
            ctx, A, B, group_list, config_A, config_B
        )

        # Grouped low-precision matmul, group_type=0 (contract over K). The operand
        # classes own the kernel call and its per-config dtypes.
        y = torch.nn.functional.grouped_mm(forward_a, forward_b, offs=group_list)

        return y

    @staticmethod
    def backward(ctx, dY: torch.Tensor):  # pyrefly: ignore [bad-override]
        assert dY.ndim == 2, f"dY must be 2D, got {dY.ndim}D"

        grouped_mx_a, mx_b, offs = _retrieve_gmm_backward_operands_and_maybe_requantize(ctx)

        # Inverse combine can supply the N-dim form directly. Only the M-dim
        # form depends on the expert boundaries.
        mx_dy = _grouped_mx_rows(dY, grouped_mx_a.quant_config, name="dY")
        logical_dy = dY.dequantize() if isinstance(dY, MXTensor) else dY
        grouped_mx_dy = GroupedMXTensor.from_hp(logical_dy, offs, grouped_mx_a.quant_config)

        # dgrad: dA = dY @ B^T (group_type=0, contract over N)
        # - dY's N-dim form against the saved B form transposed.
        da = torch.nn.functional.grouped_mm(mx_dy, mx_b.transpose(-1, -2), offs=offs)

        # wgrad: dB = A^T @ dY (group_type=2, contract over each group's M dim)
        # - A's group-aware M-dim form transposed against dY's group-aware form.
        db = torch.nn.functional.grouped_mm(grouped_mx_a.t(), grouped_mx_dy, offs=offs)

        return da, db, None, None, None


def to_mx_then_grouped_mm(
    A: torch.Tensor,
    B: torch.Tensor,
    group_list: torch.Tensor,
    config_A: MXQuantizeConfig,
    config_B: MXQuantizeConfig,
) -> torch.Tensor:
    """Per-axis MX quantized grouped matmul: ``A[M,K] @ B[E,K,N] = Y[M,N]``.

    Rows of ``A`` are partitioned into ``E`` groups via ``group_list``
    (cumsum offsets, length ``E``). Each slice ``A[group_list[i-1]:group_list[i]]``
    is multiplied by ``B[i]``.

    ``A`` must be high precision or an ``MXTensor`` quantized along its last dim;
    ``B`` may be high precision, a ``DualAxisMXTensor``, or an ``MXTensor``
    quantized along ``dim=-2``. The wgrad always needs A's group-aware form, so a
    pre-quantized activation is dequantized and re-quantized there.

    When gradients are enabled and either input requires grad, a single-axis
    ``MXTensor`` weight must have ``B.qdata.stride(-2) == 1`` for dequantization.

    Args:
        A: Shape ``(M, K)``.
        B: Shape ``(E, K, N)``.
        group_list: Cumulative row offsets per group, shape ``(E,)``.
        config_A: Config for A's quantization.
        config_B: Config for B's quantization.

    Returns:
        Output tensor, shape ``(M, N)``, dtype matching ``A``.
    """
    _validate_mx_weight_layout(A, B)
    return _MXQuantGroupedMM.apply(A, B, group_list, config_A, config_B)


class _MXQuantBMM(torch.autograd.Function):
    """Per-axis MX quantized batched matmul: ``A[B,M,K] @ B[B,K,N] = Y[B,M,N]``.

    Both operands are 3D and share the leading batch dimension.

    - A can be a high precision tensor, a DualAxisMXTensor, or an MXTensor quantized
      along its last dim
    - B can be a high precision tensor, a DualAxisMXTensor, or an MXTensor quantized
      along dim=-2

    If either operand is in high precision, it is quantized first, then multiplied.

    Forward:
        - Low-precision batched matmul contracting over K.
        - The quantized operands are saved in ctx for the backward.


    Backward (``dY = grad_output``):
        - dY is dual-axis quantized using A's config.
        - dgrad ``dA = dY @ B^T`` (contract over N)
        - wgrad ``dB = A^T @ dY`` (contract over M)
        - All multiplications are done in low precision.
    """

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx,
        A: torch.Tensor,
        B: torch.Tensor,
        config_A: MXQuantizeConfig,
        config_B: MXQuantizeConfig,
    ):
        assert A.ndim == 3, f"A must be 3D, got {A.ndim}D"
        assert B.ndim == 3, f"B must be 3D, got {B.ndim}D"
        assert A.shape[0] == B.shape[0], f"batch dim mismatch: A[0]={A.shape[0]} != B[0]={B.shape[0]}"
        assert A.shape[-1] == B.shape[-2], f"contracting dim mismatch: A[-1]={A.shape[-1]} != B[-2]={B.shape[-2]}"

        forward_a, forward_b = _maybe_quantize_operands_then_save_for_backward(ctx, A, B, config_A, config_B)

        # Low-precision batched matmul, contracting over K. The operand classes own
        # the kernel call and its per-config dtypes.
        y = torch.bmm(forward_a, forward_b)

        return y

    @staticmethod
    def backward(ctx, dY: torch.Tensor):  # pyrefly: ignore [bad-override]
        mx_a, mx_b = _retrieve_backward_operands_and_maybe_requantize(ctx)

        # dY is quantized along both axes with A's config, providing both GEMMs'
        # dY operands below.
        dual_axis_mx_y = DualAxisMXTensor.from_hp(dY, mx_a.quant_config, act_quant_config=mx_a.quant_config)
        mx_dy_1 = dual_axis_mx_y.to_mx_tensor(quant_axis=-1)
        mx_dy_2 = dual_axis_mx_y.to_mx_tensor(quant_axis=-2)

        # dgrad: dA = dY @ B^T (contract over N)
        # - dY's -1 form against the saved B form transposed.
        da = torch.bmm(mx_dy_1, mx_b.transpose(-1, -2))

        # wgrad: dB = A^T @ dY (contract over M)
        # - the saved A form transposed against dY's -2 form.
        db = torch.bmm(mx_a.transpose(-1, -2), mx_dy_2)

        return da, db, None, None


def to_mx_then_bmm(
    A: torch.Tensor,
    B: torch.Tensor,
    config_A: MXQuantizeConfig,
    config_B: MXQuantizeConfig,
) -> torch.Tensor:
    """Per-axis MX quantized batched matmul: ``A[B,M,K] @ B[B,K,N] = Y[B,M,N]``.

    Both operands are 3D and must share the leading batch dimension.
    ``A`` may be high precision, a ``DualAxisMXTensor``, or an ``MXTensor``
    quantized along its last dim; ``B`` may be high precision, a
    ``DualAxisMXTensor``, or an ``MXTensor`` quantized along ``dim=-2``.
    Quantization configs are drawn from ``config_A`` (for A and dY) and
    ``config_B`` (for B).

    When gradients are enabled and either input requires grad, a single-axis
    ``MXTensor`` weight must have ``B.qdata.stride(-2) == 1`` for dequantization.

    Args:
        A: Shape ``(B, M, K)``.
        B: Shape ``(B, K, N)``.
        config_A: Config for A's quantization.
        config_B: Config for B's quantization.

    Returns:
        Output tensor, shape ``(B, M, N)``, dtype matching ``A``.
    """
    _validate_mx_weight_layout(A, B)
    return _MXQuantBMM.apply(A, B, config_A, config_B)
