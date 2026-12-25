# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Forward/backward coverage for the canonical DeepSeek-V4.1 vision tower."""

from __future__ import annotations

import pytest
import torch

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
