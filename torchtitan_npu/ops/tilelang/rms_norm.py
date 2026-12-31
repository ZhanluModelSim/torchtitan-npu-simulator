# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compile-safe custom-op boundary for the optional TileKernels RMSNorm ops.

Adapts two ``tile_kernels.quant`` primitives:

- ``norm_forward``
- ``norm_backward``

``tile_kernels`` and ``torch_npu`` are imported lazily inside runtime helpers so
CPU tests, lint, and FakeTensor tracing stay self-contained.
"""

__all__ = [
    "can_use_tilelang_rms_norm",
    "tilelang_rms_norm",
]

import importlib
from typing import Any

import torch
from torch.distributed.tensor import DTensor

_MAX_TILELANG_NORM_HIDDEN = 7168
_TILELANG_NORM_HIDDEN_ALIGN = 128
_ACL_FORMAT_ND = 2

_tile_kernels_load_error: str | None = None
_cached_tilelang_norm: tuple[Any, Any] | None = None


def _reset_tilelang_norm_cache() -> None:
    """Reset the lazy-import cache for unit tests."""
    global _tile_kernels_load_error, _cached_tilelang_norm
    _tile_kernels_load_error = None
    _cached_tilelang_norm = None


def _load_tilelang_norm() -> tuple[Any, Any] | None:
    """Lazily import TileKernels norm ops and cache the result."""
    global _tile_kernels_load_error, _cached_tilelang_norm
    if _cached_tilelang_norm is not None:
        return _cached_tilelang_norm
    if _tile_kernels_load_error is not None:
        return None
    try:
        fwd_mod = importlib.import_module("tile_kernels.quant.norm_forward_kernel")
        bwd_mod = importlib.import_module("tile_kernels.quant.norm_backward_kernel")
        norm_forward = fwd_mod.norm_forward
        norm_backward = bwd_mod.norm_backward
        # The wrappers defer these imports until execution. Check both before selecting the forward path.
        fwd_asc = importlib.import_module("tile_kernels.quant.norm_forward_asc")
        bwd_asc = importlib.import_module("tile_kernels.quant.norm_backward_asc")
        if not callable(fwd_asc.get_norm_forward_kernel_asc) or not callable(bwd_asc.get_norm_backward_kernel_asc):
            raise ImportError("TileKernels Ascend RMSNorm kernel factories must be callable")
    except (ImportError, OSError, AttributeError) as error:
        _tile_kernels_load_error = f"{type(error).__name__}: {error}"
        return None
    _cached_tilelang_norm = (norm_forward, norm_backward)
    return _cached_tilelang_norm


@torch.compiler.assume_constant_result
def _tilelang_norm_runtime_error() -> str | None:
    # Keep optional imports out of the compiled graph.
    if _load_tilelang_norm() is None:
        return f"TileKernels RMSNorm unavailable ({_tile_kernels_load_error})"
    return None


def _require_tilelang_norm() -> tuple[Any, Any]:
    loaded = _load_tilelang_norm()
    if loaded is None:
        raise RuntimeError(
            "TileLang RMSNorm requires the installed tile_kernels package and a loaded CANN environment: "
            f"{_tile_kernels_load_error}"
        )
    return loaded


def _is_nd_format(x: torch.Tensor) -> bool:
    if torch.compiler.is_compiling() or x.device.type != "npu":
        return True
    try:
        torch_npu = importlib.import_module("torch_npu")
    except (ImportError, OSError):
        return True
    get_npu_format = getattr(torch_npu, "get_npu_format", None)
    if get_npu_format is None:
        return True
    return get_npu_format(x) == _ACL_FORMAT_ND


def tilelang_rms_norm_unavailable_reason(x: torch.Tensor) -> str | None:
    """Return the first unmet constraint, probing the runtime only for eligible inputs."""
    if isinstance(x, DTensor):
        return "expected a local tensor, got DTensor"
    if x.device.type != "npu":
        return f"expected an NPU tensor, got device={x.device.type}"
    if x.ndim not in (2, 3):
        return f"expected a 2D or 3D tensor, got rank={x.ndim}"
    if x.numel() == 0:
        return "empty input"
    if x.dtype not in (torch.bfloat16, torch.float32):
        return f"expected bfloat16 or float32, got dtype={x.dtype}"
    hidden = x.shape[-1]
    if hidden <= 0 or hidden > _MAX_TILELANG_NORM_HIDDEN:
        return f"hidden={hidden} is outside (0, {_MAX_TILELANG_NORM_HIDDEN}]"
    if hidden % _TILELANG_NORM_HIDDEN_ALIGN != 0:
        return f"hidden={hidden} is not a multiple of {_TILELANG_NORM_HIDDEN_ALIGN}"
    if not _is_nd_format(x):
        return "non-ND format"
    return _tilelang_norm_runtime_error()


def can_use_tilelang_rms_norm(x: torch.Tensor) -> bool:
    """Check input and runtime support without choosing a fallback."""
    return tilelang_rms_norm_unavailable_reason(x) is None


def _run_norm_forward(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    norm_forward, _ = _require_tilelang_norm()
    x_in = x if x.stride(-1) == 1 else x.contiguous()
    w_in = weight.contiguous() if weight is not None else None
    out, rstd, _ = norm_forward(x_in, w_in, float(eps), with_rstd=True)
    return out, rstd


def _run_norm_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, norm_backward = _require_tilelang_norm()
    orig_shape = x.shape
    hidden = orig_shape[-1]
    x_2d = x.reshape(-1, hidden)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    grad_2d = grad_output.to(dtype=x.dtype).reshape(-1, hidden)
    if grad_2d.stride(-1) != 1:
        grad_2d = grad_2d.contiguous()
    rstd_1d = rstd.to(dtype=torch.float32).reshape(-1).contiguous()
    # TileKernels 2.2 allocates the weight gradient in the supplied weight's dtype.
    w_in = weight.contiguous() if weight is not None else None
    x_grad_2d, w_grad = norm_backward(grad_2d, x_2d, w_in, rstd_1d)
    if weight is None:
        w_grad = x.new_empty(0)
    return x_grad_2d.reshape(orig_shape), w_grad


def _tilelang_rms_norm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_norm_forward(x, weight, eps)


def _tilelang_rms_norm_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    del weight, eps
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty(x.numel() // x.shape[-1], dtype=torch.float32, device=x.device),
    )


tilelang_rms_norm_fwd_op = torch.library.custom_op(
    "torchtitan_npu::tilelang_rms_norm_fwd",
    _tilelang_rms_norm_fwd,
    mutates_args=(),
    device_types="npu",
)
tilelang_rms_norm_fwd_op.register_fake(_tilelang_rms_norm_fwd_fake)


def _tilelang_rms_norm_bwd(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_norm_backward(grad_output, x, weight, rstd)


def _tilelang_rms_norm_bwd_fake(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del grad_output, rstd
    w_grad = torch.empty_like(weight) if weight is not None else x.new_empty(0)
    return torch.empty_like(x, memory_format=torch.contiguous_format), w_grad


tilelang_rms_norm_bwd_op = torch.library.custom_op(
    "torchtitan_npu::tilelang_rms_norm_bwd",
    _tilelang_rms_norm_bwd,
    mutates_args=(),
    device_types="npu",
)
tilelang_rms_norm_bwd_op.register_fake(_tilelang_rms_norm_bwd_fake)


def _tilelang_rms_norm_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    x, weight, _ = inputs
    _, rstd = output
    ctx.has_weight = weight is not None
    if weight is None:
        ctx.save_for_backward(x, rstd)
    else:
        ctx.save_for_backward(x, weight, rstd)
    ctx.mark_non_differentiable(rstd)


def _tilelang_rms_norm_backward(
    ctx: Any,
    grad_out: torch.Tensor | None,
    grad_rstd: torch.Tensor | None,
) -> tuple[Any, Any, None]:
    del grad_rstd
    if grad_out is None:
        return None, None, None
    if ctx.has_weight:
        x, weight, rstd = ctx.saved_tensors
    else:
        x, rstd = ctx.saved_tensors
        weight = None
    grad_x, grad_w = tilelang_rms_norm_bwd_op(grad_out, x, weight, rstd)
    return grad_x, (grad_w if ctx.has_weight else None), None


tilelang_rms_norm_fwd_op.register_autograd(
    _tilelang_rms_norm_backward,
    setup_context=_tilelang_rms_norm_setup_context,
)


def tilelang_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """Compute RMSNorm with independent BF16/FP32 input and weight dtypes (TileKernels 2.2)."""
    if weight is not None and weight.dtype not in (torch.bfloat16, torch.float32):
        weight = weight.to(dtype=x.dtype)
    return tilelang_rms_norm_fwd_op(x, weight, float(eps))[0]
