# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compile-safe custom-op boundary for the TileKernels fused MoE TopK gate.

The external ``tile_kernels.moe.moe_topk_gate_forward`` /
``tile_kernels.moe.moe_topk_gate_backward`` entry points (Ascend CCE kernels
``moe_topk_gate_forward_kernel_asc_kernel`` /
``moe_topk_gate_backward_kernel_asc_kernel``) are intentionally loaded only by
the runtime custom-op implementations.  During ``torch.compile``/AOT eager
tracing, the registered fake implementations provide output metadata and
prevent the optional package from being executed while tracing.

The forward consumes raw router logits [T, E] fp32 and computes the
sqrt(softplus(logits)) scores, the biased top-k selection (with the vision
bias on image tokens) and the top-sum-normalised, scaled gate weights in one
launch; the pre-allocated scores output carries the score values the
backward needs.  The backward fuses the routed-weight gradient with the
sqrt(softplus) derivative back into ``grad_logits``; the choice biases only
steer the discrete selection, so they take no gradient (the reference router
gradients them nowhere either).

The fused path does not compute score gradients: only ``grad_topk_weights``
reaches ``grad_logits``.  ``scores`` stays a differentiable output so that a
downstream score-dependent loss cannot silently bypass the custom op; when it
does not contribute to the loss its grad is undefined (materialization is
disabled), and when it does, the backward rejects the non-``None``
``grad_scores`` explicitly instead of silently dropping it.  A recipe that
needs score-based auxiliary gradients must either extend the backward or stay
on the reference router path, which keeps its ordinary differentiable
``scores`` output.
"""

from typing import Any

import torch

# The TileKernels selection walks one warp per token, bounding the top-k width.
MAX_MOE_TOPK = 32


def _validate_logits(logits: torch.Tensor) -> tuple[int, int]:
    """Validate the router logits and return ``(num_tokens, num_experts)``."""
    if logits.device.type != "npu":
        raise ValueError(f"TileLang MoE TopK gate requires NPU logits, got {logits.device}")
    if logits.ndim != 2:
        raise ValueError(f"TileLang MoE TopK gate requires 2-D [tokens, experts] logits, got {tuple(logits.shape)}")
    if logits.dtype != torch.float32:
        raise ValueError(f"TileLang MoE TopK gate requires float32 logits, got {logits.dtype}")
    if not logits.is_contiguous():
        raise ValueError("TileLang MoE TopK gate requires contiguous logits")
    return logits.shape[0], logits.shape[1]


def _validate_top_k(num_topk: int, num_experts: int) -> None:
    if not 0 < num_topk <= num_experts:
        raise ValueError(f"TileLang MoE TopK gate requires 0 < num_topk <= {num_experts}, got {num_topk}")
    if num_topk > MAX_MOE_TOPK:
        raise ValueError(f"TileLang MoE TopK gate requires num_topk <= {MAX_MOE_TOPK}, got {num_topk}")


def _validate_choice_bias(
    bias: torch.Tensor | None,
    num_experts: int,
    name: str,
    device: torch.device,
) -> None:
    """Validate an optional ``[E]`` fp32 selection bias."""
    if bias is None:
        return
    if bias.device.type != "npu":
        raise ValueError(f"TileLang MoE TopK gate {name} must be an NPU tensor, got {bias.device}")
    if bias.device != device:
        raise ValueError(
            f"TileLang MoE TopK gate {name} must be on the same device as logits ({device}), got {bias.device}"
        )
    if bias.ndim != 1 or bias.shape[0] != num_experts:
        raise ValueError(f"TileLang MoE TopK gate {name} must have shape ({num_experts},), got {tuple(bias.shape)}")
    if bias.dtype != torch.float32:
        raise ValueError(f"TileLang MoE TopK gate {name} must be float32, got {bias.dtype}")
    if not bias.is_contiguous():
        raise ValueError(f"TileLang MoE TopK gate {name} must be contiguous")


def _validate_image_choice(
    image_bias: torch.Tensor | None,
    image_token_mask: torch.Tensor | None,
    num_tokens: int,
    num_experts: int,
    device: torch.device,
) -> None:
    """Validate the optional vision bias and its token mask."""
    if (image_bias is None) != (image_token_mask is None):
        raise ValueError("TileLang MoE TopK gate requires image_bias and image_token_mask together")
    _validate_choice_bias(image_bias, num_experts, "image_bias", device)
    if image_token_mask is None:
        return
    if image_token_mask.device.type != "npu":
        raise ValueError(
            f"TileLang MoE TopK gate image_token_mask must be an NPU tensor, got {image_token_mask.device}"
        )
    if image_token_mask.device != device:
        raise ValueError(
            f"TileLang MoE TopK gate image_token_mask must be on the same device as logits ({device}), "
            f"got {image_token_mask.device}"
        )
    if image_token_mask.ndim != 1 or image_token_mask.shape[0] != num_tokens:
        raise ValueError(
            f"TileLang MoE TopK gate image_token_mask must have shape ({num_tokens},), "
            f"got {tuple(image_token_mask.shape)}"
        )
    if image_token_mask.dtype != torch.bool:
        raise ValueError(f"TileLang MoE TopK gate image_token_mask must be bool, got {image_token_mask.dtype}")
    if not image_token_mask.is_contiguous():
        raise ValueError("TileLang MoE TopK gate image_token_mask must be contiguous")


def _validate_forward_args(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    image_bias: torch.Tensor | None,
    image_token_mask: torch.Tensor | None,
    num_topk: int,
) -> tuple[int, int]:
    num_tokens, num_experts = _validate_logits(logits)
    _validate_top_k(num_topk, num_experts)
    _validate_choice_bias(bias, num_experts, "bias", logits.device)
    _validate_image_choice(image_bias, image_token_mask, num_tokens, num_experts, logits.device)
    return num_tokens, num_experts


@torch.library.custom_op(
    "torchtitan_npu::tilelang_moe_topk_gate",
    mutates_args=(),
    device_types="npu",
)
def tilelang_moe_topk_gate_op(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    image_bias: torch.Tensor | None,
    image_token_mask: torch.Tensor | None,
    num_topk: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the fused TileKernels MoE TopK gate on an NPU tensor.

    Args:
        logits: Raw router logits of shape [T, E], fp32 and contiguous.
        bias: Optional expert choice bias [E], fp32; affects selection only.
        image_bias: Optional vision choice bias [E], fp32; must be provided
            together with ``image_token_mask``.
        image_token_mask: Optional bool mask [T]; True marks image tokens
            whose selection uses ``image_bias`` instead of ``bias``.
        num_topk: Number of routed experts to select per token.
        routed_scaling_factor: Scaling applied to the normalised weights.

    Returns:
        (topk_idx, topk_weights, scores): selected expert indices
        [T, K] int64 in descending score order, gate weights [T, K]
        fp32, and the full score matrix [T, E] fp32.
    """

    try:
        from tile_kernels.moe import moe_topk_gate_forward  # pyrefly: ignore [missing-import]
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "TileKernels moe_topk_gate is unavailable; install the validated "
            "tile_kernels package and load the matching CANN environment."
        ) from error

    scores = torch.empty_like(logits)
    topk_idx, topk_weights = moe_topk_gate_forward(
        logits=logits,
        num_topk=num_topk,
        use_shared_as_routed=False,
        num_shared_experts=0,
        routed_scaling_factor=float(routed_scaling_factor),
        ep_rank=0,
        bias=bias,
        image_bias=image_bias,
        image_token_mask=image_token_mask,
        scores=scores,
    )
    return topk_idx, topk_weights, scores


@tilelang_moe_topk_gate_op.register_fake
def _tilelang_moe_topk_gate_fake(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    image_bias: torch.Tensor | None,
    image_token_mask: torch.Tensor | None,
    num_topk: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return shape/dtype metadata without loading or executing TileKernels."""

    num_tokens = logits.shape[0]
    return (
        torch.empty((num_tokens, num_topk), dtype=torch.int64, device=logits.device),
        torch.empty((num_tokens, num_topk), dtype=torch.float32, device=logits.device),
        torch.empty_like(logits),
    )


@torch.library.custom_op(
    "torchtitan_npu::tilelang_moe_topk_gate_bwd",
    mutates_args=(),
    device_types="npu",
)
def tilelang_moe_topk_gate_bwd_op(
    scores: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    grad_topk_weights: torch.Tensor,
    routed_scaling_factor: float,
) -> torch.Tensor:
    """Run the TileKernels MoE TopK gate backward on NPU tensors.

    ``scores`` are the forward's score output (sqrt(softplus(logits)));
    the kernel recovers the sqrt(softplus) derivative from them and returns
    the gradient w.r.t. the raw logits.
    """

    try:
        from tile_kernels.moe import moe_topk_gate_backward  # pyrefly: ignore [missing-import]
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "TileKernels moe_topk_gate_backward is unavailable; install the "
            "validated tile_kernels package and load the matching CANN environment."
        ) from error

    return moe_topk_gate_backward(
        scores=scores,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        grad_topk_weights=grad_topk_weights.contiguous(),
        routed_scaling_factor=float(routed_scaling_factor),
    )


@tilelang_moe_topk_gate_bwd_op.register_fake
def _tilelang_moe_topk_gate_bwd_fake(
    scores: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    grad_topk_weights: torch.Tensor,
    routed_scaling_factor: float,
) -> torch.Tensor:
    """Return shape/dtype metadata without loading or executing TileKernels."""

    return torch.empty_like(scores)


def _tilelang_moe_topk_gate_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    _logits, _bias, _image_bias, _image_token_mask, _num_topk, routed_scaling_factor = inputs
    topk_idx, topk_weights, scores = output
    ctx.save_for_backward(scores, topk_idx, topk_weights)
    ctx.routed_scaling_factor = routed_scaling_factor
    # Keep scores differentiable so grad_scores reaches the backward and fails
    # fast; disable zero materialization so an unused scores output passes None.
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(topk_idx)


def _tilelang_moe_topk_gate_backward(
    ctx: Any,
    grad_topk_idx: torch.Tensor | None,
    grad_topk_weights: torch.Tensor | None,
    grad_scores: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    scores, topk_idx, topk_weights = ctx.saved_tensors
    if grad_scores is not None:
        raise NotImplementedError(
            "TileLang MoE TopK gate backward does not support grad_scores; "
            "the fused path does not compute score gradients"
        )
    if grad_topk_weights is None:
        return torch.zeros_like(scores), None, None, None, None, None
    grad_logits = tilelang_moe_topk_gate_bwd_op(
        scores,
        topk_idx,
        topk_weights,
        grad_topk_weights,
        ctx.routed_scaling_factor,
    )
    # The indices and the score matrix take no gradient here, and the choice
    # biases only steer the discrete selection, so none of them takes a
    # gradient.  A non-None grad_scores was rejected above.
    return grad_logits, None, None, None, None, None


tilelang_moe_topk_gate_op.register_autograd(
    _tilelang_moe_topk_gate_backward,
    setup_context=_tilelang_moe_topk_gate_setup_context,
)


def tilelang_moe_topk_gate(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    image_bias: torch.Tensor | None,
    image_token_mask: torch.Tensor | None,
    num_topk: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Public wrapper used by the DeepSeek-V4/V4.1 router override.

    This wrapper is the input-validation boundary; the registered custom ops
    trust the validated tensors and only report a missing runtime dependency.
    """

    _validate_forward_args(logits, bias, image_bias, image_token_mask, num_topk)
    return tilelang_moe_topk_gate_op(logits, bias, image_bias, image_token_mask, num_topk, routed_scaling_factor)
