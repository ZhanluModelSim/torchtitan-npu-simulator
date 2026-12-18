# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pin the fused MoE TopK gate fake, autograd and input-validation conventions."""

from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from torchtitan_npu.ops.tilelang.moe_topk_gate import (
    MAX_MOE_TOPK,
    _tilelang_moe_topk_gate_backward,
    _tilelang_moe_topk_gate_fake,
    _tilelang_moe_topk_gate_setup_context,
    tilelang_moe_topk_gate,
)


def test_fake_returns_kernel_metadata():
    with FakeTensorMode():
        logits = torch.empty((7, 16), dtype=torch.float32, device="npu")
        topk_idx, topk_weights, scores = _tilelang_moe_topk_gate_fake(logits, None, None, None, 4, 1.5)

    assert topk_idx.shape == (7, 4)
    assert topk_idx.dtype == torch.int64
    assert topk_weights.shape == (7, 4)
    assert topk_weights.dtype == torch.float32
    assert scores.shape == (7, 16)
    assert scores.dtype == torch.float32


def test_setup_context_saves_forward_outputs():
    class _Context:
        def save_for_backward(self, *tensors):
            self.saved_tensors = tensors

        def mark_non_differentiable(self, *tensors):
            self.non_differentiable = tensors

        def set_materialize_grads(self, value):
            self.materialize_grads = value

    with FakeTensorMode():
        ctx = _Context()
        logits = torch.empty((7, 16), dtype=torch.float32, device="npu")
        topk_idx = torch.empty((7, 4), dtype=torch.int64, device="npu")
        topk_weights = torch.empty((7, 4), dtype=torch.float32, device="npu")
        scores = torch.empty((7, 16), dtype=torch.float32, device="npu")
        inputs = (logits, None, None, None, 4, 1.5)
        output = (topk_idx, topk_weights, scores)

        _tilelang_moe_topk_gate_setup_context(ctx, inputs, output)

    assert len(ctx.saved_tensors) == 3
    assert ctx.saved_tensors[0] is scores
    assert ctx.saved_tensors[1] is topk_idx
    assert ctx.saved_tensors[2] is topk_weights
    assert ctx.non_differentiable == (topk_idx,)
    assert ctx.materialize_grads is False
    assert ctx.routed_scaling_factor == 1.5


def test_backward_rejects_score_gradient():
    scores = torch.empty((7, 16), dtype=torch.float32)
    topk_idx = torch.empty((7, 4), dtype=torch.int64)
    topk_weights = torch.empty((7, 4), dtype=torch.float32)
    ctx = SimpleNamespace(
        saved_tensors=(scores, topk_idx, topk_weights),
        routed_scaling_factor=1.5,
    )

    with pytest.raises(NotImplementedError, match="grad_scores"):
        _tilelang_moe_topk_gate_backward(ctx, None, None, torch.ones_like(scores))


def test_forward_rejects_non_npu_logits():
    logits = torch.empty((4, 8), dtype=torch.float32)

    with pytest.raises(ValueError, match="requires NPU logits"):
        tilelang_moe_topk_gate(logits, None, None, None, 2, 1.0)


def test_forward_rejects_meta_logits():
    logits = torch.empty((4, 8), dtype=torch.float32, device="meta")

    with pytest.raises(ValueError, match="requires NPU logits"):
        tilelang_moe_topk_gate(logits, None, None, None, 2, 1.0)


@pytest.mark.parametrize(
    ("shape", "dtype", "transpose", "match"),
    [
        ((4, 8, 2), torch.float32, False, "requires 2-D"),
        ((4, 8), torch.float16, False, "requires float32"),
        ((8, 4), torch.float32, True, "requires contiguous"),
    ],
    ids=["non-2d", "non-fp32", "non-contiguous"],
)
def test_forward_rejects_invalid_logits_layout(shape, dtype, transpose, match):
    with FakeTensorMode():
        logits = torch.empty(shape, dtype=dtype, device="npu")
        if transpose:
            logits = logits.t()
        with pytest.raises(ValueError, match=match):
            tilelang_moe_topk_gate(logits, None, None, None, 2, 1.0)


@pytest.mark.parametrize("num_topk", [0, 9], ids=["zero", "too-large"])
def test_forward_rejects_topk_outside_expert_count(num_topk):
    with FakeTensorMode():
        logits = torch.empty((4, 8), device="npu")
        with pytest.raises(ValueError, match="0 < num_topk <= 8"):
            tilelang_moe_topk_gate(logits, None, None, None, num_topk, 1.0)


def test_forward_rejects_topk_above_kernel_limit():
    with FakeTensorMode():
        logits = torch.empty((4, MAX_MOE_TOPK + 1), device="npu")
        with pytest.raises(ValueError, match=f"num_topk <= {MAX_MOE_TOPK}"):
            tilelang_moe_topk_gate(logits, None, None, None, MAX_MOE_TOPK + 1, 1.0)


@pytest.mark.parametrize("which", ["bias", "image_bias", "image_token_mask"])
def test_forward_rejects_arguments_on_another_device(which):
    with FakeTensorMode():
        logits = torch.empty((4, 8), device="npu:0")
        bias = torch.empty((8,), device="npu:0")
        image_bias = torch.empty((8,), device="npu:0")
        image_token_mask = torch.empty((4,), dtype=torch.bool, device="npu:0")
        if which == "bias":
            bias = torch.empty((8,), device="npu:1")
        elif which == "image_bias":
            bias = None
            image_bias = torch.empty((8,), device="npu:1")
        else:
            bias = None
            image_token_mask = torch.empty((4,), dtype=torch.bool, device="npu:1")
        with pytest.raises(ValueError, match="same device"):
            tilelang_moe_topk_gate(logits, bias, image_bias, image_token_mask, 2, 1.0)


def test_forward_rejects_invalid_bias():
    with FakeTensorMode():
        logits = torch.empty((4, 8), device="npu")
        bias = torch.empty((7,), device="npu")
        with pytest.raises(ValueError, match="bias must have shape"):
            tilelang_moe_topk_gate(logits, bias, None, None, 2, 1.0)


@pytest.mark.parametrize(
    "missing",
    ["image_token_mask", "image_bias"],
)
def test_forward_requires_image_bias_and_mask_together(missing):
    with FakeTensorMode():
        logits = torch.empty((4, 8), device="npu")
        image_bias = torch.empty((8,), device="npu") if missing == "image_token_mask" else None
        image_token_mask = torch.empty((4,), dtype=torch.bool, device="npu") if missing == "image_bias" else None
        with pytest.raises(ValueError, match="image_bias and image_token_mask together"):
            tilelang_moe_topk_gate(logits, None, image_bias, image_token_mask, 2, 1.0)


def test_forward_rejects_invalid_image_mask():
    with FakeTensorMode():
        logits = torch.empty((4, 8), device="npu")
        image_bias = torch.empty((8,), device="npu")
        image_token_mask = torch.empty((4,), dtype=torch.float32, device="npu")
        with pytest.raises(ValueError, match="image_token_mask must be bool"):
            tilelang_moe_topk_gate(logits, None, image_bias, image_token_mask, 2, 1.0)
