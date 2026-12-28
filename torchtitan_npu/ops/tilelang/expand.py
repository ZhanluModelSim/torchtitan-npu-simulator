# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""V4.1 mHC expansion for contiguous BF16 NPU inputs with four branches and 128-aligned hidden size.

The HcPre override handles fallback before dispatching this custom op.
"""

from functools import lru_cache
from typing import Any

import torch


@lru_cache(maxsize=1)
def _load_expand():
    from .mhc_pre_v41 import _load_tile_kernels_symbol

    module = "tile_kernels.mhc.expand_kernel"
    return (
        _load_tile_kernels_symbol(module, "expand_to_mhc_fwd"),
        _load_tile_kernels_symbol(module, "expand_to_mhc_bwd"),
    )


def _expand_output(x: torch.Tensor, hc_mult: int) -> torch.Tensor:
    if x.ndim != 3 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("TileLang mHC expand expects a contiguous BF16 [B, S, D] input")
    if hc_mult != 4 or x.shape[-1] % 128:
        raise ValueError("TileLang V4.1 mHC expand requires hc_mult=4 and hidden divisible by 128")
    return x.new_empty((*x.shape[:2], hc_mult, x.shape[-1]))


def _expand_fwd(x: torch.Tensor, hc_mult: int) -> torch.Tensor:
    out = _expand_output(x, hc_mult)
    forward, _ = _load_expand()
    forward(x=x.flatten(0, 1), o=out.flatten(0, 1))
    return out


def _expand_grad_output(grad_output: torch.Tensor) -> torch.Tensor:
    if grad_output.ndim != 4 or grad_output.dtype != torch.bfloat16 or grad_output.shape[2] != 4:
        raise ValueError("TileLang mHC expand backward expects a BF16 [B, S, 4, D] gradient")
    return grad_output.new_empty((*grad_output.shape[:2], grad_output.shape[-1]))


def _expand_bwd(grad_output: torch.Tensor) -> torch.Tensor:
    grad_input = _expand_grad_output(grad_output)
    _, backward = _load_expand()
    # A reduction upstream can supply a zero-stride gradient across all branches.
    backward(o_grad=grad_output.contiguous().flatten(0, 1), x_grad=grad_input.flatten(0, 1))
    return grad_input


tilelang_expand_to_mhc = torch.library.custom_op(
    "torchtitan_npu::tilelang_expand_to_mhc_fwd", _expand_fwd, mutates_args=(), device_types="npu"
)
tilelang_expand_to_mhc.register_fake(_expand_output)

_tilelang_expand_to_mhc_bwd = torch.library.custom_op(
    "torchtitan_npu::tilelang_expand_to_mhc_bwd", _expand_bwd, mutates_args=(), device_types="npu"
)
_tilelang_expand_to_mhc_bwd.register_fake(_expand_grad_output)


def _expand_backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
    # The derivative only sums the branch gradients, so no activations need saving.
    return _tilelang_expand_to_mhc_bwd(grad_output), None


tilelang_expand_to_mhc.register_autograd(_expand_backward)
