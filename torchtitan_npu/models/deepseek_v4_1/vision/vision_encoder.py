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
from torchtitan.models.base.module import Module, ModuleDict, ModuleList
from torchtitan.models.common import Linear
from torchtitan.models.common.nn_modules import GELU, RMSNorm
from torchtitan.models.common.rope import CosSinRoPE
from torchtitan.models.common.vision_encoder import (
    VisionTransformerBlock,
    create_block_diagonal_mask,
)

# Qwen3.5 already implements the vision frequency table and the 2D grid
# cache. With spatial_merge_size=1 this is exactly DeepSeek's row-major
# image RoPE layout.
from torchtitan.models.qwen3_5.vision_encoder import (
    VisionRotaryEmbedding,
    _compute_2d_rope_cache,
)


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
        rotary_dim: int = 32

        patch_embed: Linear.Config
        block: VisionTransformerBlock.Config
        rotary_pos_emb: VisionRotaryEmbedding.Config
        norm: RMSNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        if config.dim % config.num_heads != 0:
            raise ValueError(f"vision dim ({config.dim}) must be divisible by num_heads ({config.num_heads})")
        head_dim = config.dim // config.num_heads
        if head_dim % 2 != 0:
            raise ValueError(f"vision head_dim ({head_dim}) must be even")
        if config.rotary_dim != head_dim // 2:
            raise ValueError(f"rotary_dim ({config.rotary_dim}) must equal head_dim // 2 ({head_dim // 2})")
        if config.rotary_pos_emb.dim != config.rotary_dim:
            raise ValueError(
                f"rotary_pos_emb.dim ({config.rotary_pos_emb.dim}) must equal rotary_dim ({config.rotary_dim})"
            )

        self.config = config
        self.patch_embed = config.patch_embed.build()
        self.layers = ModuleDict({str(i): config.block.build() for i in range(config.num_layers)})
        self.rotary_pos_emb = config.rotary_pos_emb.build()
        self.norm = config.norm.build()
        self._cached_freq_table: torch.Tensor | None = None

    def compute_rotation_cache(self, grids: list[list[int]]) -> torch.Tensor:
        head_dim = self.config.dim // self.config.num_heads
        max_hw = max(max(h, w) for _, h, w in grids)
        if self._cached_freq_table is None or self._cached_freq_table.shape[0] < max_hw:
            self._cached_freq_table = self.rotary_pos_emb(max_hw)
        return _compute_2d_rope_cache(
            self._cached_freq_table,
            grids,
            1,
            head_dim,
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        *,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Encode packed image patches into packed raw patch features."""
        grids = grid_thw.tolist()
        expected_tokens = sum(t * h * w for t, h, w in grids)
        total_tokens = pixel_values.shape[0]
        if total_tokens != expected_tokens:
            raise ValueError(f"pixel_values contains {total_tokens} patches but grid_thw describes {expected_tokens}.")
        if any(t != 1 for t, _, _ in grids):
            raise ValueError("DeepSeek-V4.1-Flash supports single-frame images only")

        # The processor and dummy-input builder hand over float32 pixels. Under
        # FSDP2 mixed precision the patch embedding is bf16/fp16, so align the
        # activations to the parameter dtype (no-op when both are float32).
        x_TD = self.patch_embed(pixel_values.to(dtype=self.patch_embed.weight.dtype))
        rope_cache = self.compute_rotation_cache(grids)
        segment_lengths = grid_thw[:, 1] * grid_thw[:, 2]
        first_block = next(iter(self.layers.values()), None)
        inner_attention = first_block.attn.flex_attention if first_block is not None else None
        prepare_metadata = getattr(inner_attention, "prepare_vision_attention_metadata", None)
        if prepare_metadata is not None:
            attention_mask = prepare_metadata(
                segment_lengths,
                total_tokens=total_tokens,
                device=x_TD.device,
                max_seqlen=max(h * w for _, h, w in grids),
            )
        else:
            with spmd.no_typecheck():
                attention_mask = create_block_diagonal_mask(
                    segment_lengths,
                    total_tokens,
                    x_TD.device,
                )
        for layer in self.layers.values():
            x_TD = layer(
                x_TD,
                rope_cache=rope_cache,
                rope_apply=CosSinRoPE.apply_rotary_emb,
                attention_mask=attention_mask,
            )
        return self.norm(x_TD)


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
    ) -> torch.Tensor:
        """Downsample each image's patch grid into image tokens."""
        r = self.downsample_ratio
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
    ) -> torch.Tensor:
        return self.layers[0](hidden_states_TD, grid_thw=grid_thw)
