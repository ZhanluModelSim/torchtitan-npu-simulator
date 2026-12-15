# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Functional partial RoPE backed by the CANN in-place kernels."""

from __future__ import annotations

import cann_ops_transformer.ops.inplace_partial_rotary_mul  # noqa: F401  (registers the torch.ops below)
import torch

__all__ = ["inplace_partial_rotary_mul"]


def _partial_rotary_mul_inplace(
    x: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
    rotary_mode: str,
    partial_slice: list[int],
) -> torch.Tensor:
    torch.ops.cann_ops_transformer.inplace_partial_rotary_mul(
        x,
        r1,
        r2,
        rotary_mode=rotary_mode,
        partial_slice=partial_slice,
    )
    return x


def _partial_rotary_mul_impl(
    x: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
    rotary_mode: str,
    partial_slice: list[int],
) -> torch.Tensor:
    output = x.clone(memory_format=torch.contiguous_format)
    return _partial_rotary_mul_inplace(output, r1, r2, rotary_mode, partial_slice)


# Expose the rotated value as a functional output in FX so activation
# checkpointing can replay both the clone and the write to its private storage.
_partial_rotary_mul_op = torch.library.custom_op(
    "torchtitan_npu::ascendc_partial_rotary_mul",
    _partial_rotary_mul_impl,
    mutates_args=(),
)


@_partial_rotary_mul_op.register_fake
def _partial_rotary_mul_fake(x, r1, r2, rotary_mode, partial_slice):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _setup_context(ctx, inputs, output):
    _, r1, r2, rotary_mode, partial_slice = inputs
    ctx.save_for_backward(r1, r2)
    ctx.rotary_mode = rotary_mode
    ctx.partial_slice = partial_slice


def _backward(ctx, grad_output):
    if grad_output is None:
        return None, None, None, None, None
    r1, r2 = ctx.saved_tensors
    grad_input = grad_output.clone(memory_format=torch.contiguous_format)
    torch.ops.cann_ops_transformer.inplace_partial_rotary_mul_backward(
        grad_input,
        r1,
        r2,
        rotary_mode=ctx.rotary_mode,
        partial_slice=ctx.partial_slice,
    )
    return grad_input, None, None, None, None


_partial_rotary_mul_op.register_autograd(_backward, setup_context=_setup_context)


def _register_inductor_reinplace() -> None:
    inplace_tag = getattr(torch.Tag, "inplace", None)
    if inplace_tag is None:
        return
    try:
        from torch._inductor.fx_passes.reinplace import InplaceableOp, inplaceable_ops
        from torch._inductor.fx_utils import get_node_storage
        from torch.fx.experimental.symbolic_shapes import statically_known_true
    except ImportError:
        return

    def can_reuse_input(node: torch.fx.Node) -> bool:
        # Inductor handles graph inputs, alias liveness and internal overlap.
        # Keep the contiguous output contract and avoid mutating a rotation table.
        x, r1, r2 = node.args[:3]
        if not (isinstance(x, torch.fx.Node) and isinstance(r1, torch.fx.Node) and isinstance(r2, torch.fx.Node)):
            return False
        value = x.meta.get("val")
        result = node.meta.get("val")
        if not isinstance(value, torch.Tensor) or not isinstance(result, torch.Tensor):
            return False
        if not value.is_contiguous() or not statically_known_true(value.storage_offset() == 0):
            return False
        if not all(statically_known_true(a == b) for a, b in zip(value.stride(), result.stride(), strict=True)):
            return False
        storage = get_node_storage(x)
        return storage is not None and all(
            (table_storage := get_node_storage(table)) is not None and table_storage != storage for table in (r1, r2)
        )

    torch.library.custom_op(
        "torchtitan_npu::ascendc_partial_rotary_mul_",
        _partial_rotary_mul_inplace,
        mutates_args={"x"},
        tags=inplace_tag,
    )
    inplaceable_ops[torch.ops.torchtitan_npu.ascendc_partial_rotary_mul.default] = InplaceableOp(
        torch.ops.torchtitan_npu.ascendc_partial_rotary_mul_.default,
        0,
        extra_check=can_reuse_input,
    )


_register_inductor_reinplace()


def inplace_partial_rotary_mul(
    x: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
    *,
    rotary_mode: str = "interleave",
    partial_slice: list[int] | None = None,
) -> torch.Tensor:
    """Return a partially-rotated clone of ``x`` (CANN inplace kernel)."""
    partial_slice = [0, 0] if partial_slice is None else partial_slice
    # The CANN kernel expects [batch, tokens, heads, dim], while TorchTitan
    # folds batch into tokens and supplies [tokens, heads, dim].
    folded = x.ndim == 3
    if folded:
        x, r1, r2 = x.unsqueeze(0), r1.unsqueeze(0), r2.unsqueeze(0)
    result = _partial_rotary_mul_op(x, r1, r2, rotary_mode, partial_slice)
    return result.squeeze(0) if folded else result
