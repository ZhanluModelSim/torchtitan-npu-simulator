# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dispatcher-visible fusion boundaries for Block Diffusion attention.

The three boundaries collapse the eager decomposition of the Block
Diffusion training attention family into single capture ops:

- ``block_diffusion_sim::gated_retrieval_tiles``: no-pruning training
  retrieval (positive linear features with per-block sigmoid gates).
- ``block_diffusion_sim::linear_attention_scan``: chunked normalized
  positive-feature scan with sequential KV state accumulation.
- ``block_diffusion_sim::block_attention``: the full-attention layers'
  masked SDPA, which Meta decomposes into fp32 [1, 64, 16384, 16384]
  score materializations; a fused NPU attention kernel (CANN
  ``npu_fusion_attention`` / FlashAttention boundary, already modeled in
  OPM) never materializes the score grid.

Fusion basis (recorded per the 2026-12-14 fusion rule): OPM already models
this op family (``roofline/mix/sla2_linear_attention``, ``roofline/cube/
gdn2`` chunked scans, ``roofline/mix/flash_attention`` fused boundary);
kernel granularity follows chunked linear attention (Katharopoulos et al.
2020; Yang et al. 2023 gated linear attention) and the FlashAttention
tiled-score boundary (Dao et al. 2022) with QKV/o projections kept
outside, mirroring the CANN ``npu_fusion_attention`` boundary. Forward
kernels execute the reference math so CPU forward validation stays exact;
backwards are virtual Meta-only boundaries like the system3 fusions —
numerical equivalence is carried by the unchanged seam math (fusion off).
"""

import torch

from torchtitan_simulator.capture.tensor_semantics import (
    OperatorTensorSemantics,
    TensorMeaning,
    register_tensor_semantics,
)

# Only the final axis is defined at each boundary; leading ranks do not
# identify roles on their own.
_B = ("batch", "kv_head", "query_group", "query", "feature")
_KF = ("batch", "kv_head", "key", "feature")
_V = ("batch", "kv_head", "key", "value")
_IDX = ("batch", "query", "index_feature")
_BLK = ("batch", "block", "index_feature")
_OUT = ("batch", "query", "head_value")

_TILE_INPUTS = (
    ("qf", TensorMeaning("query_features", _B, unknown_leading_axes=True)),
    ("clean_kf", TensorMeaning("clean_key_features", _KF, unknown_leading_axes=True)),
    ("clean_v", TensorMeaning("clean_value", _V, unknown_leading_axes=True)),
    ("noisy_kf", TensorMeaning("noisy_key_features", _KF, unknown_leading_axes=True)),
    ("noisy_v", TensorMeaning("noisy_value", _V, unknown_leading_axes=True)),
    ("iq", TensorMeaning("index_query", _IDX, unknown_leading_axes=True)),
    ("block_index", TensorMeaning("block_index", _BLK, unknown_leading_axes=True)),
)
_TILE_OUTPUT = TensorMeaning("attention_output", _OUT, unknown_leading_axes=True)

_SCAN_INPUTS = (
    ("q", TensorMeaning("query_features", _B, unknown_leading_axes=True)),
    ("k", TensorMeaning("key_features", _KF, unknown_leading_axes=True)),
    ("v", TensorMeaning("value", _V, unknown_leading_axes=True)),
    ("state", TensorMeaning("state", ("batch", "kv_head", "feature", "value"), unknown_leading_axes=True)),
    ("normalizer", TensorMeaning("normalizer", ("batch", "kv_head", "feature"), unknown_leading_axes=True)),
)
_SCAN_OUTPUTS = (
    TensorMeaning("attention_output", _OUT, unknown_leading_axes=True),
    TensorMeaning("state", ("batch", "kv_head", "feature", "value"), unknown_leading_axes=True),
    TensorMeaning("normalizer", ("batch", "kv_head", "feature"), unknown_leading_axes=True),
)


def _tiles_math(qf, clean_kf, clean_v, noisy_kf, noisy_v, iq, block_index, block_size, window, out_dtype):
    from torchtitan_npu.models.block_diffusion.retrieval_attention import run_gated_retrieval_tiles

    return run_gated_retrieval_tiles(
        qf, clean_kf, clean_v, noisy_kf, noisy_v, iq, block_index, block_size, window, out_dtype
    )


def _scan_math(q, k, v, state, normalizer, block_size, clean_start, include_noisy):
    from torchtitan_npu.models.block_diffusion.linear_attention import run_linear_attention_scan

    return run_linear_attention_scan(q, k, v, state, normalizer, block_size, clean_start, include_noisy)


def _block_attention_math(q, k, v, mask, scale, enable_gqa):
    return torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, scale=scale, enable_gqa=enable_gqa
    )


@torch.library.custom_op("block_diffusion_sim::gated_retrieval_tiles", mutates_args=())
def gated_retrieval_tiles(
    qf: torch.Tensor,
    clean_kf: torch.Tensor,
    clean_v: torch.Tensor,
    noisy_kf: torch.Tensor,
    noisy_v: torch.Tensor,
    iq: torch.Tensor,
    block_index: torch.Tensor,
    block_size: int,
    window: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _tiles_math(qf, clean_kf, clean_v, noisy_kf, noisy_v, iq, block_index, block_size, window, out_dtype)


@gated_retrieval_tiles.register_fake
def _gated_retrieval_tiles_fake(qf, clean_kf, clean_v, noisy_kf, noisy_v, iq, block_index, block_size, window, out_dtype):
    b, hkv, groups, total_q, _ = qf.shape
    head_dim = clean_v.shape[-1]
    return qf.new_empty((b, total_q, hkv * groups * head_dim), dtype=out_dtype)


@torch.library.custom_op("block_diffusion_sim::gated_retrieval_tiles_grad", mutates_args=())
def gated_retrieval_tiles_grad(
    qf: torch.Tensor,
    clean_kf: torch.Tensor,
    clean_v: torch.Tensor,
    noisy_kf: torch.Tensor,
    noisy_v: torch.Tensor,
    iq: torch.Tensor,
    block_index: torch.Tensor,
    block_size: int,
    window: int,
    out_dtype: torch.dtype,
    dy: torch.Tensor,
) -> list[torch.Tensor]:
    raise RuntimeError("block_diffusion virtual gated_retrieval_tiles_grad is available only for Meta simulation")


@gated_retrieval_tiles_grad.register_fake
def _gated_retrieval_tiles_grad_fake(qf, clean_kf, clean_v, noisy_kf, noisy_v, iq, block_index, block_size, window, out_dtype, dy):
    return [torch.empty_like(t) for t in (qf, clean_kf, clean_v, noisy_kf, noisy_v, iq, block_index)]


def _tiles_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:7])
    ctx.block_size = inputs[7]
    ctx.window = inputs[8]
    ctx.out_dtype = inputs[9]


def _tiles_backward(ctx, dy):
    qf, clean_kf, clean_v, noisy_kf, noisy_v, iq, block_index = ctx.saved_tensors
    return (
        *gated_retrieval_tiles_grad(
            qf, clean_kf, clean_v, noisy_kf, noisy_v, iq, block_index, ctx.block_size, ctx.window, ctx.out_dtype, dy
        ),
        None,
        None,
        None,
    )


gated_retrieval_tiles.register_autograd(_tiles_backward, setup_context=_tiles_setup)


@torch.library.custom_op("block_diffusion_sim::linear_attention_scan", mutates_args=())
def linear_attention_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    normalizer: torch.Tensor,
    block_size: int,
    clean_start: int,
    include_noisy: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _scan_math(q, k, v, state, normalizer, block_size, clean_start, include_noisy)


@linear_attention_scan.register_fake
def _linear_attention_scan_fake(q, k, v, state, normalizer, block_size, clean_start, include_noisy):
    b, hkv, groups, n, _ = q.shape
    head_dim = v.shape[-1]
    attended = q.new_empty((b, hkv, groups, n, head_dim))
    return attended, torch.empty_like(state), torch.empty_like(normalizer)


@torch.library.custom_op("block_diffusion_sim::linear_attention_scan_grad", mutates_args=())
def linear_attention_scan_grad(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    normalizer: torch.Tensor,
    block_size: int,
    clean_start: int,
    include_noisy: bool,
    dy: torch.Tensor,
    d_state: torch.Tensor,
    d_normalizer: torch.Tensor,
) -> list[torch.Tensor]:
    raise RuntimeError("block_diffusion virtual linear_attention_scan_grad is available only for Meta simulation")


@linear_attention_scan_grad.register_fake
def _linear_attention_scan_grad_fake(q, k, v, state, normalizer, block_size, clean_start, include_noisy, dy, d_state, d_normalizer):
    return [torch.empty_like(t) for t in (q, k, v, state, normalizer)]


def _scan_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:5])
    ctx.block_size = inputs[5]
    ctx.clean_start = inputs[6]
    ctx.include_noisy = inputs[7]


def _scan_backward(ctx, dy, d_state, d_normalizer):
    q, k, v, state, normalizer = ctx.saved_tensors
    return (
        *linear_attention_scan_grad(
            q, k, v, state, normalizer, ctx.block_size, ctx.clean_start, ctx.include_noisy, dy, d_state, d_normalizer
        ),
        None,
        None,
        None,
    )


linear_attention_scan.register_autograd(_scan_backward, setup_context=_scan_setup)


@torch.library.custom_op("block_diffusion_sim::block_attention", mutates_args=())
def block_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
    enable_gqa: bool,
    block_size: int,
) -> torch.Tensor:
    return _block_attention_math(q, k, v, mask, scale, enable_gqa)


@block_attention.register_fake
def _block_attention_fake(q, k, v, mask, scale, enable_gqa, block_size):
    return q.new_empty(q.shape)


@torch.library.custom_op("block_diffusion_sim::block_attention_grad", mutates_args=())
def block_attention_grad(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    enable_gqa: bool,
    block_size: int,
    dy: torch.Tensor,
) -> list[torch.Tensor]:
    raise RuntimeError("block_diffusion virtual block_attention_grad is available only for Meta simulation")


@block_attention_grad.register_fake
def _block_attention_grad_fake(q, k, v, scale, enable_gqa, block_size, dy):
    return [torch.empty_like(t) for t in (q, k, v)]


def _block_attention_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1], inputs[2])
    ctx.scale = inputs[4]
    ctx.enable_gqa = inputs[5]
    ctx.block_size = inputs[6]


def _block_attention_backward(ctx, dy):
    q, k, v = ctx.saved_tensors
    return (
        *block_attention_grad(q, k, v, ctx.scale, ctx.enable_gqa, ctx.block_size, dy),
        None,  # the visibility mask is not differentiable
        None,
        None,
        None,
    )


block_attention.register_autograd(_block_attention_backward, setup_context=_block_attention_setup)


def _register_fusion_semantics(forward, backward, inputs, outputs, output_is_list):
    register_tensor_semantics(str(forward._opoverload), OperatorTensorSemantics(inputs, outputs))
    if output_is_list:
        first = outputs[0]
        output_gradient = TensorMeaning("output_gradient", first.axes, first.unknown_leading_axes)
    else:
        output_gradient = TensorMeaning(
            "output_gradient", outputs[0].axes, outputs[0].unknown_leading_axes
        )
    gradients = tuple(
        TensorMeaning(f"{meaning.role}_gradient", meaning.axes, meaning.unknown_leading_axes) for _, meaning in inputs
    )
    if not output_is_list:
        register_tensor_semantics(
            str(backward._opoverload), OperatorTensorSemantics((*inputs, ("dy", output_gradient)), gradients)
        )


_register_fusion_semantics(gated_retrieval_tiles, gated_retrieval_tiles_grad, _TILE_INPUTS, (_TILE_OUTPUT,), False)
# Multi-output semantics: the gradient op carries one gradient per input tensor.
_scan_input_gradients = tuple(
    TensorMeaning(f"{meaning.role}_gradient", meaning.axes, meaning.unknown_leading_axes) for _, meaning in _SCAN_INPUTS
)
register_tensor_semantics(
    str(linear_attention_scan_grad._opoverload),
    OperatorTensorSemantics(
        (
            *_SCAN_INPUTS,
            ("dy", TensorMeaning("output_gradient", _SCAN_OUTPUTS[0].axes, True)),
            ("d_state", TensorMeaning("state_gradient", _SCAN_OUTPUTS[1].axes, True)),
            ("d_normalizer", TensorMeaning("normalizer_gradient", _SCAN_OUTPUTS[2].axes, True)),
        ),
        _scan_input_gradients,
    ),
)

_Q4 = ("batch", "query_head", "query", "feature")
_KV4 = ("batch", "kv_head", "key", "feature")
_MASK = ("query", "key")
_BLOCK_INPUTS = (
    ("q", TensorMeaning("query", _Q4, unknown_leading_axes=True)),
    ("k", TensorMeaning("key", _KV4, unknown_leading_axes=True)),
    ("v", TensorMeaning("value", _KV4, unknown_leading_axes=True)),
    ("mask", TensorMeaning("visibility_mask", _MASK, unknown_leading_axes=True)),
)
_BLOCK_OUTPUT = TensorMeaning("attention_output", _Q4, unknown_leading_axes=True)
register_tensor_semantics(str(block_attention._opoverload), OperatorTensorSemantics(_BLOCK_INPUTS, (_BLOCK_OUTPUT,)))
register_tensor_semantics(
    str(block_attention_grad._opoverload),
    OperatorTensorSemantics(
        (
            *_BLOCK_INPUTS[:3],
            ("dy", TensorMeaning("output_gradient", _Q4, True)),
        ),
        (
            TensorMeaning("query_gradient", _Q4, True),
            TensorMeaning("key_gradient", _KV4, True),
            TensorMeaning("value_gradient", _KV4, True),
        ),
    ),
)


def install_block_diffusion_fusion(scope):
    """Replace the eager seam functions with the fused boundary bridges."""
    from torchtitan_npu.models.block_diffusion import linear_attention as linear_owner
    from torchtitan_npu.models.block_diffusion import reference as reference_owner
    from torchtitan_npu.models.block_diffusion import retrieval_attention as retrieval_owner

    def _tiles_bridge(qf, clean_kf, clean_v, noisy_kf, noisy_v, iq, block_index, block_size, window, out_dtype):
        return gated_retrieval_tiles(
            qf, clean_kf, clean_v, noisy_kf, noisy_v, iq, block_index, block_size, window, out_dtype
        )

    def _scan_bridge(q, k, v, state, normalizer, block_size, clean_start, include_noisy):
        return linear_attention_scan(q, k, v, state, normalizer, block_size, clean_start, include_noisy)

    def _block_attention_bridge(q, k, v, mask, scale, enable_gqa, block_size):
        if mask is None:
            # The inference prefix path can be maskless; keep the eager SDPA there.
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=None, scale=scale, enable_gqa=enable_gqa
            )
        return block_attention(q, k, v, mask, scale, enable_gqa, block_size)

    scope.replace(retrieval_owner, "run_gated_retrieval_tiles", _tiles_bridge)
    scope.replace(linear_owner, "run_linear_attention_scan", _scan_bridge)
    scope.replace(reference_owner, "run_block_attention", _block_attention_bridge)


__all__ = [
    "block_attention",
    "block_attention_grad",
    "gated_retrieval_tiles",
    "gated_retrieval_tiles_grad",
    "install_block_diffusion_fusion",
    "linear_attention_scan",
    "linear_attention_scan_grad",
]
