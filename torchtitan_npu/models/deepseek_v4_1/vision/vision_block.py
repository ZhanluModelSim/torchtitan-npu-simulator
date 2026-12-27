# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Vision attention/block that own a RoPE module (text-model ``Attention`` style)."""

from dataclasses import dataclass

import torch
import torch_remat as remat
from torchtitan.models.common.vision_encoder import VisionAttention, VisionTransformerBlock

from .rope import VisionRoPE


class DeepSeekVisionAttention(VisionAttention):
    """``VisionAttention`` whose RoPE module owns the 2D cache and the rotate."""

    @dataclass(kw_only=True, slots=True)
    class Config(VisionAttention.Config):
        rope: VisionRoPE.Config

    def __init__(self, config: Config):
        super().__init__(config)
        self.rope = config.rope.build()

    def forward(  # pyrefly: ignore [bad-override]
        self,
        x: torch.Tensor,
        *,
        positions: torch.Tensor,
        attention_mask,
    ) -> torch.Tensor:
        # ``RoPE.forward(query, key, positions)`` builds the cache and applies it,
        # exactly like the text ``Attention`` path.
        return super().forward(x, rope_cache=positions, rope_apply=self.rope, attention_mask=attention_mask)


class DeepSeekVisionTransformerBlock(VisionTransformerBlock):
    """``VisionTransformerBlock`` that passes 2D ``positions`` to its attention."""

    @dataclass(kw_only=True, slots=True)
    class Config(VisionTransformerBlock.Config):
        pass

    def forward(  # pyrefly: ignore [bad-override]
        self,
        x: torch.Tensor,
        *,
        positions: torch.Tensor,
        attention_mask,
    ) -> torch.Tensor:
        attn_out = self.attn(self.norm1(x), positions=positions, attention_mask=attention_mask)
        remat.recompute_needs_tensor(attn_out)
        x = x + attn_out
        mlp_out = self.mlp(self.norm2(x))
        return remat.region(torch.add, self.remat_region_name("ffn_residual"), recompute=False)(x, mlp_out)
