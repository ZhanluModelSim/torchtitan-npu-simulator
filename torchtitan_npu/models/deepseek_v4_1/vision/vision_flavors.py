# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4.1-Flash canonical vision encoder/aligner config builders."""

import spmd_types as spmd
from torchtitan.models.common import Linear
from torchtitan.models.common.activation import SwiGLU
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.decoder_sharding import rope_cache_sharding_config
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.vision_encoder import InvariantRowParallelLinear, VisionMLP
from torchtitan.models.common.vision_encoder_sharding import (
    invariant_norm_sharding_config,
    vision_colwise_sharding_config,
    vision_inner_attention_sharding_config,
    vision_invariant_linear_sharding_config,
    vision_rowwise_sharding_config,
)

from .rope import VisionRoPE
from .vision_block import DeepSeekVisionAttention, DeepSeekVisionTransformerBlock
from .vision_encoder import DeepSeekVisionAligner, DeepSeekVisionEncoder
from .vision_sharding import (
    vision_aligner_sharding_config,
    vision_attention_positions_sharding_config,
    vision_encoder_sharding_config,
    vision_fused_colwise_sharding_config,
)


def vision_encoder_config(
    *,
    dim: int,
    num_layers: int,
    num_heads: int,
    intermediate_size: int,
    patch_size: int,
    in_channels: int = 3,
    rope_theta: float = 10000.0,
    max_hw: int = 4096,
) -> DeepSeekVisionEncoder.Config:
    head_dim = dim // num_heads
    return DeepSeekVisionEncoder.Config(
        dim=dim,
        num_layers=num_layers,
        num_heads=num_heads,
        intermediate_size=intermediate_size,
        patch_size=patch_size,
        in_channels=in_channels,
        patch_embed=Linear.Config(
            in_features=in_channels * patch_size * patch_size,
            out_features=dim,
            bias=True,
            sharding_config=vision_invariant_linear_sharding_config(),
        ),
        block=DeepSeekVisionTransformerBlock.Config(
            norm1=RMSNorm.Config(
                normalized_shape=dim,
                eps=1e-6,
                sharding_config=invariant_norm_sharding_config(),
            ),
            norm2=RMSNorm.Config(
                normalized_shape=dim,
                eps=1e-6,
                sharding_config=invariant_norm_sharding_config(),
            ),
            attn=DeepSeekVisionAttention.Config(
                dim=dim,
                num_heads=num_heads,
                rope=VisionRoPE.Config(
                    dim=head_dim,
                    max_context_length=max_hw,
                    theta=rope_theta,
                    sharding_config=rope_cache_sharding_config(),
                ),
                wq=Linear.Config(
                    in_features=dim,
                    out_features=dim,
                    bias=True,
                    sharding_config=vision_colwise_sharding_config(input_tp=spmd.R),
                ),
                wk=Linear.Config(
                    in_features=dim,
                    out_features=dim,
                    bias=True,
                    sharding_config=vision_colwise_sharding_config(input_tp=spmd.R),
                ),
                wv=Linear.Config(
                    in_features=dim,
                    out_features=dim,
                    bias=True,
                    sharding_config=vision_colwise_sharding_config(input_tp=spmd.R),
                ),
                proj=InvariantRowParallelLinear.Config(
                    in_features=dim,
                    out_features=dim,
                    bias=True,
                    sharding_config=vision_rowwise_sharding_config(),
                ),
                inner_attention=FlexInnerAttention.Config(sharding_config=vision_inner_attention_sharding_config()),
                sharding_config=vision_attention_positions_sharding_config(),
            ),
            mlp=VisionMLP.Config(
                fc1=Linear.Config(
                    in_features=dim,
                    out_features=intermediate_size,
                    num_linears=2,
                    bias=False,
                    sharding_config=vision_fused_colwise_sharding_config(),
                ),
                fc2=InvariantRowParallelLinear.Config(
                    in_features=intermediate_size,
                    out_features=dim,
                    bias=False,
                    sharding_config=vision_rowwise_sharding_config(),
                ),
                act_fn=SwiGLU.Config(),  # pyrefly: ignore [bad-argument-type]
            ),
        ),
        norm=RMSNorm.Config(
            normalized_shape=dim,
            eps=1e-6,
            sharding_config=invariant_norm_sharding_config(),
        ),
        sharding_config=vision_encoder_sharding_config(),
    )


def vision_aligner_config(*, vision_dim: int, text_dim: int, downsample_ratio: int) -> DeepSeekVisionAligner.Config:
    return DeepSeekVisionAligner.Config(
        downsample_ratio=downsample_ratio,
        w1=Linear.Config(
            in_features=vision_dim * downsample_ratio**2,
            out_features=text_dim,
            bias=True,
            sharding_config=vision_colwise_sharding_config(),
        ),
        w2=InvariantRowParallelLinear.Config(
            in_features=text_dim,
            out_features=text_dim,
            bias=True,
            sharding_config=vision_rowwise_sharding_config(),
        ),
        sharding_config=vision_aligner_sharding_config(),
    )
