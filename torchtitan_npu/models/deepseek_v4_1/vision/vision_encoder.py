# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4.1-Flash vision encoder and pixel-unshuffle aligner.

The vision encoder uses bidirectional attention and 2D RoPE over packed image
patches. The aligner applies the 3x3 pixel-unshuffle and a two-layer MLP.
"""

from dataclasses import dataclass, field

import spmd_types as spmd
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask
from torchtitan.models.base.module import Module, ModuleDict, ModuleList
from torchtitan.models.common import Linear
from torchtitan.models.common.nn_modules import GELU, RMSNorm

from .vision_block import DeepSeekVisionTransformerBlock

# Keep the single block within the 16 Mi-element dense SDPA mask budget.
MAX_SINGLE_IMAGE_PATCHES = 4096


class _SingleImageMask(BlockMask):
    dense_sdpa_mask: torch.Tensor

    @classmethod
    def build(cls, patches: torch.Tensor) -> "_SingleImageMask":
        tokens, device = patches.shape[0], patches.device
        mask = cls.from_kv_blocks(
            kv_num_blocks=torch.ones((1, 1, 1), dtype=torch.int32, device=device),
            kv_indices=torch.zeros((1, 1, 1, 1), dtype=torch.int32, device=device),
            BLOCK_SIZE=MAX_SINGLE_IMAGE_PATCHES,
            seq_lengths=(tokens, tokens),
            compute_q_blocks=False,
        )
        mask.dense_sdpa_mask = torch.ones((1, 1, tokens, tokens), dtype=torch.bool, device=device)
        return mask


def image_patch_indices(height: int, width: int, ratio: int, device: torch.device) -> torch.Tensor:
    """Map each aligner cell to a row-major patch window, reserving row zero for padding."""
    patches = torch.arange(1, height * width + 1, device=device).view(height, width)
    padded = F.pad(patches, (0, -width % ratio, 0, -height % ratio))
    return padded.unfold(0, ratio, ratio).unfold(1, ratio, ratio).reshape(-1, ratio * ratio)


class DeepSeekVisionEncoder(Module):
    """DeepSeek-ViT: bidirectional attention over raw image patches."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int = 1024
        num_layers: int = 32
        num_heads: int = 16
        intermediate_size: int = 2816
        patch_size: int = 14
        in_channels: int = 3
        patch_embed: Linear.Config
        block: DeepSeekVisionTransformerBlock.Config
        norm: RMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        if config.dim % config.num_heads != 0:
            raise ValueError(f"vision dim ({config.dim}) must be divisible by num_heads ({config.num_heads})")
        head_dim = config.dim // config.num_heads
        if head_dim % 2 != 0:
            raise ValueError(f"vision head_dim ({head_dim}) must be even")

        self.config = config
        self.patch_embed = config.patch_embed.build()
        self.layers = ModuleDict({str(i): config.block.build() for i in range(config.num_layers)})
        self.norm = config.norm.build()
        # Host-side bound of the per-layer VisionRoPE tables (no device assert:
        # torch._assert_async on the replayed placeholder positions segfaults on NPU).
        self.max_hw = getattr(getattr(config.block.attn, "rope", None), "max_context_length", None)

    def forward(
        self,
        pixel_values: torch.Tensor,
        *,
        grid_thw: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if positions is None:
            positions, attention_mask = self._packed_metadata(grid_thw, pixel_values)
        else:
            torch._check(positions.shape[0] == pixel_values.shape[0])
            attention_mask = _SingleImageMask.build(pixel_values)
        x_TD = self.patch_embed(pixel_values.to(dtype=self.patch_embed.weight.dtype))
        for layer in self.layers.values():
            x_TD = layer(x_TD, positions=positions, attention_mask=attention_mask)
        return self.norm(x_TD)

    def build_positions(self, grids: list[list[int]], device: torch.device) -> torch.Tensor:
        max_hw = max(max(h, w) for _, h, w in grids)
        if self.max_hw is not None and max_hw > self.max_hw:
            raise ValueError(f"vision patch grid side {max_hw} exceeds VisionRoPE max_context_length {self.max_hw}")
        return _build_vision_positions(grids, device)

    def _packed_metadata(self, grid_thw, pixel_values):
        grids = grid_thw.tolist()
        expected_tokens = sum(t * h * w for t, h, w in grids)
        total_tokens = pixel_values.shape[0]
        if total_tokens != expected_tokens:
            raise ValueError(f"pixel_values contains {total_tokens} patches but grid_thw describes {expected_tokens}.")
        if any(t != 1 for t, _, _ in grids):
            raise ValueError("DeepSeek-V4.1-Flash supports single-frame images only")

        positions = self.build_positions(grids, pixel_values.device)
        segment_lengths = grid_thw[:, 1] * grid_thw[:, 2]
        inner_attention_config = self.config.block.attn.inner_attention
        attention_mask = inner_attention_config.build_vision_attention_metadata(  # pyrefly: ignore [missing-attribute]
            segment_lengths,
            max_segment_length=max(h * w for _, h, w in grids),
        )
        return positions, attention_mask


def _build_vision_positions(grids: list[list[int]], device: torch.device) -> torch.Tensor:
    """Build ``(num_tokens, 2)`` row/col patch indices for packed single-frame images."""
    rows, cols = [], []
    for t, h, w in grids:
        rows.append(torch.arange(h, device=device).repeat_interleave(w).repeat(t))
        cols.append(torch.arange(w, device=device).repeat(h).repeat(t))
    positions = torch.stack((torch.cat(rows), torch.cat(cols)), dim=-1)
    if spmd.is_type_checking():
        # torch.arange builds R tensors; the positions are DP-local and invariant
        # across CP/TP, as declared by vision_attention_positions_sharding_config.
        positions = spmd.mutate_type(positions, "tp", src=spmd.R, dst=spmd.I)
        positions = spmd.mutate_type(positions, "cp", src=spmd.R, dst=spmd.I)
        positions = spmd.mutate_type(positions, "dp", src=spmd.R, dst=spmd.V)
    return positions


class _DeepSeekVisionAlignerBlock(Module):
    """One block of the pixel-unshuffle aligner."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        downsample_ratio: int = 3
        w1: Linear.Config
        w2: Linear.Config
        act_fn: GELU.Config = field(default_factory=lambda: GELU.Config(approximate="none"))

    def __init__(self, config: Config):
        super().__init__()
        self.downsample_ratio = config.downsample_ratio
        self.w1 = config.w1.build()
        self.w2 = config.w2.build()
        self.act_fn = config.act_fn.build()

    def forward(
        self,
        hidden_states_TD: torch.Tensor,
        *,
        grid_thw: torch.Tensor,
        patch_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Downsample each image's patch grid into image tokens."""
        r = self.downsample_ratio
        if patch_indices is not None:
            # Match F.unfold channel order. Row zero represents padding.
            padded = torch.cat((hidden_states_TD.new_zeros((1, hidden_states_TD.shape[1])), hidden_states_TD))
            blocks = padded[patch_indices].transpose(1, 2).flatten(1)
            return self.w2(self.act_fn(self.w1(blocks)))
        grids = grid_thw.tolist()
        outputs: list[torch.Tensor] = []
        offset = 0
        for t, height, width in grids:
            if t != 1:
                raise ValueError("DeepSeek-V4.1-Flash supports single-frame images only")
            patch_count = height * width
            image = hidden_states_TD[offset : offset + patch_count]
            offset += patch_count
            image_DHW = image.view(height, width, -1).permute(2, 0, 1)
            image_DHW = F.pad(
                image_DHW,
                (0, (-width) % r, 0, (-height) % r),
            )
            blocks = F.unfold(image_DHW.unsqueeze(0), r, stride=r)
            blocks = blocks.squeeze(0).transpose(0, 1)
            outputs.append(self.w2(self.act_fn(self.w1(blocks))))
        if offset != hidden_states_TD.shape[0]:
            raise ValueError(f"aligner consumed {offset} patches from {hidden_states_TD.shape[0]} hidden states")
        return torch.cat(outputs, dim=0)


class DeepSeekVisionAligner(Module):
    """3x3 pixel-unshuffle aligner followed by a two-layer MLP.

    The aligner exposes the same ``layers`` block stack as the vision tower for
    naming and sharding, but ``DeepSeekV41MultimodalModel.parallelize`` keeps
    this two-layer block out of activation remat (it has no reusable region
    name shared with the tower).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        downsample_ratio: int = 3
        w1: Linear.Config
        w2: Linear.Config
        act_fn: GELU.Config = field(default_factory=lambda: GELU.Config(approximate="none"))

    def __init__(self, config: Config):
        super().__init__()
        self.downsample_ratio = config.downsample_ratio
        self.layers = ModuleList(
            [
                _DeepSeekVisionAlignerBlock.Config(
                    downsample_ratio=config.downsample_ratio,
                    w1=config.w1,
                    w2=config.w2,
                    act_fn=config.act_fn,
                ).build()
            ]
        )

    def forward(
        self,
        hidden_states_TD: torch.Tensor,
        *,
        grid_thw: torch.Tensor,
        patch_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.layers[0](hidden_states_TD, grid_thw=grid_thw, patch_indices=patch_indices)
