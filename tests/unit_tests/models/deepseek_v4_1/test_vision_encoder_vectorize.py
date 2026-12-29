# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Forward/backward coverage for the canonical DeepSeek-V4.1 vision tower."""

from __future__ import annotations

import pytest
import torch

from torchtitan_npu.models.deepseek_v4_1.vision.vision_encoder import image_patch_indices
from torchtitan_npu.models.deepseek_v4_1.vision.vision_flavors import (
    vision_aligner_config,
    vision_encoder_config,
)

pytestmark = pytest.mark.cpu


def _tiny_encoder():
    return vision_encoder_config(
        dim=16,
        num_layers=2,
        num_heads=2,
        intermediate_size=24,
        patch_size=2,
    ).build()


def test_vision_encoder_packed_forward_and_backward():
    torch.manual_seed(0)
    encoder = _tiny_encoder()
    grid_thw = torch.tensor([[1, 4, 4], [1, 2, 2]], dtype=torch.long)
    pixel_values = torch.randn(int(grid_thw.prod(-1).sum()), 3 * 2 * 2)

    hidden_states = encoder(pixel_values, grid_thw=grid_thw)
    assert hidden_states.shape == (20, 16)

    hidden_states.square().mean().backward()
    for name, parameter in encoder.named_parameters():
        assert parameter.grad is not None, f"{name} has no gradient"
        assert torch.isfinite(parameter.grad).all(), f"{name} gradient is not finite"


def test_vision_encoder_masks_cross_image_attention():
    torch.manual_seed(0)
    encoder = _tiny_encoder().eval()
    grid_thw = torch.tensor([[1, 4, 4], [1, 2, 2]], dtype=torch.long)
    pixel_values = torch.randn(int(grid_thw.prod(-1).sum()), 3 * 2 * 2)

    combined = encoder(pixel_values, grid_thw=grid_thw)[:16]
    first_only = encoder(pixel_values[:16], grid_thw=grid_thw[:1])
    torch.testing.assert_close(combined, first_only, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("height,width", [(3, 6), (5, 7)])
def test_single_image_graph_matches_packed_vision_forward_and_backward(height, width):
    encoder = _tiny_encoder()
    aligner = vision_aligner_config(vision_dim=16, text_dim=6, downsample_ratio=3).build()
    pixels = torch.randn(height * width, 12, requires_grad=True)
    grid = torch.tensor([[1, height, width]])
    inputs = (pixels, *encoder.parameters(), *aligner.parameters())
    reference = aligner(encoder(pixels, grid_thw=grid), grid_thw=grid)
    grad = torch.randn_like(reference)
    expected_grads = torch.autograd.grad(reference, inputs, grad)

    positions = encoder.build_positions(grid.tolist(), pixels.device)
    indices = image_patch_indices(height, width, aligner.downsample_ratio, pixels.device)
    hidden = encoder(pixels, grid_thw=grid, positions=positions)
    output = aligner(hidden, grid_thw=grid, patch_indices=indices)
    torch.testing.assert_close(output, reference, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(torch.autograd.grad(output, inputs, grad), expected_grads, rtol=1e-4, atol=1e-5)


def test_vision_encoder_accepts_float32_pixels_with_bfloat16_weights():
    torch.manual_seed(0)
    encoder = _tiny_encoder().to(torch.bfloat16)
    grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long)
    pixel_values = torch.randn(int(grid_thw.prod(-1).sum()), 3 * 2 * 2, dtype=torch.float32)

    hidden_states = encoder(pixel_values, grid_thw=grid_thw)
    assert hidden_states.dtype == torch.bfloat16


def test_vision_aligner_downsample_forward_and_backward():
    torch.manual_seed(0)
    aligner = vision_aligner_config(
        vision_dim=8,
        text_dim=6,
        downsample_ratio=3,
    ).build()
    grid_thw = torch.tensor([[1, 5, 7]], dtype=torch.long)
    hidden_states = torch.randn(5 * 7, 8)

    image_tokens = aligner(hidden_states, grid_thw=grid_thw)
    assert image_tokens.shape == (2 * 3, 6)

    image_tokens.mean().backward()
    for name, parameter in aligner.named_parameters():
        assert parameter.grad is not None, f"{name} has no gradient"
        assert torch.isfinite(parameter.grad).all(), f"{name} gradient is not finite"


def test_vision_encoder_passes_spmd_typechecking():
    from unittest.mock import patch

    import spmd_types as spmd
    from spmd_types._testing import fake_pg
    from torchtitan.distributed import parallelism_context
    from torchtitan.distributed.parallelism_context import ParallelismContext
    from torchtitan.distributed.spmd_types import spmd_local_context

    config = vision_encoder_config(dim=16, num_layers=1, num_heads=2, intermediate_size=24, patch_size=2)
    with fake_pg(world_size=4):
        context = ParallelismContext(
            dp_replicate=1, dp_shard=2, cp=2, tp=1, pp=1, ep=1, world_size=4, enable_sequence_parallel=False
        )
        with patch.object(parallelism_context, "device_type", "cpu"):
            context.build_mesh()
        encoder = config.build()
        with context.activate_spmd():
            encoder._parallelize(context)
        with context.activate_spmd(typechecking=True), spmd_local_context("dp"):
            pixel_values = torch.randn(20, 12)
            spmd.assert_type(pixel_values, spmd.SpmdType({"dp": spmd.V, "cp": spmd.I, "tp": spmd.I}))
            out = encoder(pixel_values, grid_thw=torch.tensor([[1, 4, 4], [1, 2, 2]]))
    assert out.shape == (20, 16)


def test_vision_flash_attn_override_metadata_contract(monkeypatch):
    from torchtitan_npu.override.deepseek_v4_1.vision import AscVisionInnerAttention

    metadata_calls = []
    monkeypatch.setattr(
        torch.ops.cann_ops_transformer,
        "flash_attn_metadata",
        lambda **kw: metadata_calls.append(kw) or torch.zeros(4, dtype=torch.int32),
        raising=False,
    )
    calls = []
    monkeypatch.setattr(
        torch.ops.cann_ops_transformer,
        "flash_attn",
        lambda q, k, v, **kw: calls.append(kw) or (q, torch.empty(0)),
        raising=False,
    )
    config = AscVisionInnerAttention.Config(num_heads=2, head_dim=8)
    metadata = config.build_vision_attention_metadata(torch.tensor([16, 4]), max_segment_length=16)
    assert metadata.cu_seqlens.tolist() == [0, 16, 20]
    assert metadata_calls[0]["num_heads_q"] == metadata_calls[0]["num_heads_kv"] == 2
    assert metadata_calls[0]["head_dim"] == 8
    assert metadata_calls[0]["batch_size"] == 2
    assert metadata_calls[0]["max_seqlen_q"] == metadata_calls[0]["max_seqlen_kv"] == 16
    attention = config.build()
    q = torch.randn(20, 2, 8)
    assert attention(q, q, q, attention_metadata=metadata) is q
    assert calls[0]["cu_seqlens_q"].tolist() == calls[0]["cu_seqlens_kv"].tolist() == [0, 16, 20]
    assert calls[0]["metadata"] is metadata.flash_attn_metadata
    wrong = torch.randn(20, 4, 8)
    with pytest.raises(ValueError, match="num_heads"):
        attention(wrong, wrong, wrong, attention_metadata=metadata)
    with pytest.raises(ValueError, match="divisible by 4"):
        from torchtitan_npu.models.deepseek_v4_1.vision.rope import VisionRoPE

        VisionRoPE.Config(dim=6, max_context_length=5, theta=10000.0)
