# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared clamped-SwiGLU virtual boundary (``virt.swiglu_clamp``).

One neutral capture boundary serves every model whose activation folds the
``silu``-gated multiply with the reference clamp placement: gate clamped from
above before ``silu``, the multiplied operand clamped on both sides, product
unclamped (sys2mot ``SwiGLU.Config.limit``; ``limit=0``/``None`` disables
clamping, matching the reference ``if self.limit:`` gate). system3's training
boundary documents the product clamped on both sides after the multiply; with
the reference limits the two placements price identically (three comparison
units per element), so the fused activations share one family, one schema and
one cost contract. The gate/up projections and grouped GEMMs stay native
dispatch.

Real-device calls fail explicitly: the boundary exists for Meta capture only.
"""

import torch

from torchtitan_simulator.capture.tensor_semantics import (
    OperatorTensorSemantics,
    TensorMeaning,
    register_tensor_semantics,
)

_SWIGLU_AXES = ("feature",)
_SWIGLU_INPUTS = (
    ("x", TensorMeaning("x", _SWIGLU_AXES, unknown_leading_axes=True)),
    ("gate", TensorMeaning("gate", _SWIGLU_AXES, unknown_leading_axes=True)),
)
_SWIGLU_OUTPUT = TensorMeaning("activated_output", _SWIGLU_AXES, unknown_leading_axes=True)


@torch.library.custom_op("virt::swiglu_clamp", mutates_args=())
def swiglu_clamp(x: torch.Tensor, gate: torch.Tensor, clamp_val: float | None) -> torch.Tensor:
    raise RuntimeError("the virtual swiglu_clamp boundary is available only for Meta simulation")


@swiglu_clamp.register_fake
def _swiglu_clamp_meta(x, gate, clamp_val):
    return torch.empty_like(x)


@torch.library.custom_op("virt::swiglu_clamp_backward", mutates_args=())
def swiglu_clamp_backward(
    x: torch.Tensor, gate: torch.Tensor, dy: torch.Tensor, clamp_val: float | None
) -> list[torch.Tensor]:
    raise RuntimeError("the virtual swiglu_clamp backward boundary is available only for Meta simulation")


@swiglu_clamp_backward.register_fake
def _swiglu_clamp_backward_meta(x, gate, dy, clamp_val):
    return [torch.empty_like(x), torch.empty_like(gate)]


def _swiglu_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:2])
    ctx.clamp_val = inputs[2]


def _swiglu_backward(ctx, dy):
    return (*swiglu_clamp_backward(*ctx.saved_tensors, dy, ctx.clamp_val), None)


swiglu_clamp.register_autograd(_swiglu_backward, setup_context=_swiglu_setup)


def _register_swiglu_semantics() -> None:
    register_tensor_semantics(str(swiglu_clamp._opoverload), OperatorTensorSemantics(_SWIGLU_INPUTS, (_SWIGLU_OUTPUT,)))
    output_gradient = TensorMeaning("output_gradient", _SWIGLU_OUTPUT.axes, _SWIGLU_OUTPUT.unknown_leading_axes)
    gradients = tuple(
        TensorMeaning(f"{meaning.role}_gradient", meaning.axes, meaning.unknown_leading_axes)
        for _, meaning in _SWIGLU_INPUTS
    )
    register_tensor_semantics(
        str(swiglu_clamp_backward._opoverload),
        OperatorTensorSemantics((*_SWIGLU_INPUTS, ("dy", output_gradient)), gradients),
    )


_register_swiglu_semantics()

__all__ = ["swiglu_clamp", "swiglu_clamp_backward"]
