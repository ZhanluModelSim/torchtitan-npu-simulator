# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MXFP8 activation wire primitives shared by the all-to-all payload paths.

The quantization custom ops use tensor and scalar arguments. Payload adapters
handle the wire layout and reconstruction of the received tensor. Every custom
op is NPU-only and exposes a fake kernel, so a compiled graph keeps the wire
layout symbolic and an empty sender never reaches the NPU kernel.
"""

__all__ = ["_mxfp8_dequantize_or_empty", "_mxfp8_quantize_or_empty"]

from collections.abc import Sequence

import torch

from torchao_npu.quantization.quant_configs import MXQuantizeConfig
from torchao_npu.quantization.quant_primitives.mx import mx_dequantize, mx_quantize


def _contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    """Row-major strides of a freshly allocated tensor with ``shape``.

    An empty dimension contributes one unit, matching ``torch.empty``: a ``(4, 0, 64)``
    tensor is still ``(64, 64, 1)`` rather than collapsing the outer strides to zero.
    """
    strides = [0] * len(shape)
    running = 1
    for dim in reversed(range(len(shape))):
        strides[dim] = running
        running *= max(shape[dim], 1)
    return tuple(strides)


def _mx_quantize_output_strides(tensor: torch.Tensor, block_size: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the ``(qdata, scale)`` strides ``mx_quantize`` produces for ``tensor``.

    ``mx_quantize`` keeps two layouts. A strided quant axis goes straight to
    ``npu_dynamic_mx_quant``, which copies and hands back row-major outputs. A
    unit-stride quant axis is permuted into descending-stride order, quantized
    densely and permuted back, so both outputs inherit that permuted layout.
    Reporting anything else from a fake kernel makes ``torch.compile`` reject the
    operator with a stride assertion.
    """
    axis = tensor.ndim - 1
    num_blocks = (tensor.shape[axis] + block_size - 1) // block_size
    scale_tail = ((num_blocks + 1) // 2, 2)
    qdata_shape = list(tensor.shape)
    scale_shape = [*tensor.shape[:axis], *scale_tail]

    if tensor.stride(axis) != 1:
        return _contiguous_strides(qdata_shape), _contiguous_strides(scale_shape)

    order = sorted(
        (dim for dim in range(tensor.ndim) if dim != axis),
        key=lambda dim: tensor.stride(dim),
        reverse=True,
    )
    order.append(axis)
    position_of_dim = [0] * tensor.ndim
    for position, dim in enumerate(order):
        position_of_dim[dim] = position
    qdata_permuted_strides = _contiguous_strides([qdata_shape[dim] for dim in order])
    scale_permuted_strides = _contiguous_strides([*(qdata_shape[dim] for dim in order[:-1]), *scale_tail])
    qdata_strides = [qdata_permuted_strides[position_of_dim[dim]] for dim in range(tensor.ndim)]
    # The quant axis occupies the block slot of ``scale``, so only the leading dims
    # map through the permutation; the trailing block and pack dims stay where they are.
    scale_strides = [
        *[scale_permuted_strides[position_of_dim[dim]] for dim in range(tensor.ndim - 1)],
        *scale_permuted_strides[-2:],
    ]
    return tuple(qdata_strides), tuple(scale_strides)


def _empty_mx_outputs(tensor: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate a zero-row ``(qdata, scale)`` pair in the quantizer's layout.

    Empty senders must stay off the NPU kernel, but a compiled graph still checks
    the metadata against the fake kernel, so both follow the dense layout rule.
    """
    num_blocks = (tensor.shape[-1] + block_size - 1) // block_size
    qdata_strides, scale_strides = _mx_quantize_output_strides(tensor, block_size)
    qdata = torch.empty_strided(tensor.shape, qdata_strides, dtype=torch.float8_e4m3fn, device=tensor.device)
    scale = torch.empty_strided(
        (*tensor.shape[:-1], (num_blocks + 1) // 2, 2),
        scale_strides,
        dtype=torch.uint8,
        device=tensor.device,
    )
    return qdata, scale


@torch.library.custom_op(  # pyrefly: ignore [missing-attribute]
    "torchao_npu::mxfp8_quantize_or_empty", mutates_args=(), device_types="npu"
)
def _mxfp8_quantize_or_empty(
    tensor: torch.Tensor, block_size: int, round_mode: str, scale_alg: int, dst_type_max: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the empty-row branch opaque when compiling dynamic MoE token counts.

    The scale shape follows ``npu_dynamic_mx_quant`` for any rank:
    ``(*tensor.shape[:-1], ceil(ceil(K / block_size) / 2), 2)``. The wire paths
    themselves only feed 2D activations, which is where ``[rows, blocks]`` packing
    applies. The fake kernel infers metadata without testing an unbacked row count.
    Nonempty inputs go through ``mx_quantize``. The empty branch allocates the
    same ``(qdata, scale)`` layout, so fake and eager metadata agree. The
    enclosing all-to-all ``autograd.Function`` defines the VJP; this internal op
    has no standalone autograd formula.
    """
    config = MXQuantizeConfig(
        block_size=block_size,
        elem_dtype=torch.float8_e4m3fn,
        round_mode=round_mode,
        scale_alg=scale_alg,
        dst_type_max=dst_type_max,
    )
    if tensor.shape[0] != 0:
        return mx_quantize(tensor, axis=-1, config=config)
    return _empty_mx_outputs(tensor, block_size)


@_mxfp8_quantize_or_empty.register_fake
def _mxfp8_quantize_or_empty_fake(
    tensor: torch.Tensor, block_size: int, round_mode: str, scale_alg: int, dst_type_max: float
) -> tuple[torch.Tensor, torch.Tensor]:
    del round_mode, scale_alg, dst_type_max
    return _empty_mx_outputs(tensor, block_size)


@torch.library.custom_op(  # pyrefly: ignore [missing-attribute]
    "torchao_npu::mxfp8_dequantize_or_empty", mutates_args=(), device_types="npu"
)
def _mxfp8_dequantize_or_empty(
    qdata: torch.Tensor, scale: torch.Tensor, block_size: int, output_dtype: torch.dtype
) -> torch.Tensor:
    """Decode wire payloads behind the same empty-row compilation boundary.

    Nonempty inputs use ``mx_dequantize``; empty inputs bypass the NPU kernel.
    The fake kernel preserves symbolic row counts without tracing this branch.
    Like the quantizer, this helper has no standalone autograd formula.
    """
    if qdata.shape[0] == 0:
        return torch.empty_like(qdata, dtype=output_dtype)
    return mx_dequantize(
        qdata,
        scale,
        axis=-1,
        block_size=block_size,
        src_dtype=torch.float8_e4m3fn,
        output_dtype=output_dtype,
    )


@_mxfp8_dequantize_or_empty.register_fake
def _mxfp8_dequantize_or_empty_fake(
    qdata: torch.Tensor, scale: torch.Tensor, block_size: int, output_dtype: torch.dtype
) -> torch.Tensor:
    del scale, block_size
    return torch.empty_like(qdata, dtype=output_dtype)
