# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""AscendC kernels for the canonical DeepSeek-V4.1 vision encoder.

``asc_attn`` replaces the block-diagonal ``FlexInnerAttention`` call with
``cann_ops_transformer.flash_attn`` in TND layout: the canonical per-image
segment lengths become the int32 ``cu_seqlens``, and the vendor
``flash_attn_metadata`` schedule is precomputed once per forward in
``build_vision_attention_metadata``.  ``asc_rope`` replaces the vision RoPE
module's ``apply_rotary_emb`` with ``npu_rotary_mul``, mirroring the text-tower
``common.rope`` overrides.
"""

from dataclasses import dataclass
from typing import Any

import cann_ops_transformer  # noqa: F401  (registers the fused operators)
import spmd_types as spmd
import torch
from torchtitan.config import derive, override
from torchtitan.models.common.attention import FlexInnerAttention

from torchtitan_npu.models.deepseek_v4_1.vision.rope import VisionRoPE
from torchtitan_npu.override.common.rope import _npu_rotary_mul_shared_axis


@dataclass(frozen=True, slots=True)
class AscVisionFlashAttnMetadata:
    """TND varlen metadata for ``cann_ops_transformer.flash_attn``.

    Built once per forward by ``AscVisionInnerAttention.Config.build_vision_attention_metadata``:
    the int32 ``cu_seqlens`` shared by q and kv, the longest segment, the vendor
    ``flash_attn_metadata`` schedule tensor, and the ``num_heads``/``head_dim``
    geometry the schedule was built for (checked against q/k/v in ``forward``).
    """

    cu_seqlens: torch.Tensor
    max_seqlen: int
    flash_attn_metadata: torch.Tensor
    num_heads: int
    head_dim: int


class AscVisionInnerAttention(FlexInnerAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(FlexInnerAttention.Config):
        num_heads: int
        head_dim: int

        def __post_init__(self) -> None:
            if self.num_heads <= 0 or self.head_dim <= 0:
                raise ValueError(f"num_heads ({self.num_heads}) and head_dim ({self.head_dim}) must be positive.")

        def build_vision_attention_metadata(self, segment_lengths, *, max_segment_length):
            cu_seqlens = torch.nn.functional.pad(torch.cumsum(segment_lengths, 0, dtype=torch.int32), (1, 0))
            metadata = torch.ops.cann_ops_transformer.flash_attn_metadata(
                num_heads_q=self.num_heads,
                num_heads_kv=self.num_heads,
                head_dim=self.head_dim,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_kv=cu_seqlens,
                batch_size=segment_lengths.shape[0],
                max_seqlen_q=max_segment_length,
                max_seqlen_kv=max_segment_length,
                mask_mode=0,
                win_left=-1,
                win_right=-1,
                layout_q="TND",
                layout_kv="TND",
                layout_out="TND",
                is_grad_enabled=torch.is_grad_enabled(),
            )
            return AscVisionFlashAttnMetadata(
                cu_seqlens=cu_seqlens,
                max_seqlen=max_segment_length,
                flash_attn_metadata=metadata,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
            )

    def forward(  # pyrefly: ignore [bad-override]
        self,
        q_THK,
        k_THK,
        v_THV,
        *,
        attention_metadata: Any,
        **kwargs,
    ):
        scale = kwargs.pop("scale", None)
        if kwargs:
            raise NotImplementedError(f"AscVisionInnerAttention does not support {sorted(kwargs)}")
        if not isinstance(attention_metadata, AscVisionFlashAttnMetadata):
            raise TypeError("AscVisionInnerAttention requires build_vision_attention_metadata")
        if q_THK.ndim != 3 or q_THK.shape != k_THK.shape or q_THK.shape != v_THV.shape:
            raise ValueError(
                "AscVisionInnerAttention expects equal 3-D q/k/v (TND, no GQA), got "
                f"{tuple(q_THK.shape)}, {tuple(k_THK.shape)}, {tuple(v_THV.shape)}"
            )
        if (q_THK.shape[1], q_THK.shape[2]) != (attention_metadata.num_heads, attention_metadata.head_dim):
            raise ValueError(
                f"attention_metadata was built for num_heads={attention_metadata.num_heads}, "
                f"head_dim={attention_metadata.head_dim}, but q has num_heads={q_THK.shape[1]}, "
                f"head_dim={q_THK.shape[2]}; pass the same num_heads/head_dim to asc_attn."
            )
        with spmd.no_typecheck():
            out, _ = torch.ops.cann_ops_transformer.flash_attn(
                q_THK.contiguous(),
                k_THK.contiguous(),
                v_THV.contiguous(),
                cu_seqlens_q=attention_metadata.cu_seqlens,
                cu_seqlens_kv=attention_metadata.cu_seqlens,
                metadata=attention_metadata.flash_attn_metadata,
                softmax_scale=q_THK.shape[-1] ** -0.5 if scale is None else scale,
                mask_mode=0,
                win_left=-1,
                win_right=-1,
                max_seqlen_q=attention_metadata.max_seqlen,
                max_seqlen_kv=attention_metadata.max_seqlen,
                layout_q="TND",
                layout_kv="TND",
                layout_out="TND",
                return_softmax_lse=False,
            )
            return out


@override(
    target=FlexInnerAttention.Config,
    fqns=["model.vision_encoder.block.attn.inner_attention"],
    description="Use cann_ops_transformer.flash_attn TND for the packed DeepSeek-V4.1 vision attention",
)
def asc_attn(
    cfg: FlexInnerAttention.Config,
    *,
    num_heads: int = 16,
    head_dim: int = 64,
) -> AscVisionInnerAttention.Config:
    """Select the attention kernel. Pass the vision geometry (defaults: DeepSeek-V4.1-Flash)."""
    return derive(cfg, AscVisionInnerAttention.Config, num_heads=num_heads, head_dim=head_dim)


class AscVisionRoPE(VisionRoPE):
    @dataclass(kw_only=True, slots=True)
    class Config(VisionRoPE.Config):
        pass

    @staticmethod
    def apply_rotary_emb(
        query: torch.Tensor,
        key: torch.Tensor | None,
        rope_cache: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inverse:
            raise NotImplementedError("CosSinRoPE does not support inverse rotation.")
        head_dim = query.shape[-1]
        # npu_rotary_mul computes in fp32; keep the cache's fp32 cos/sin instead of
        # casting them to the bf16 query dtype, matching CosSinRoPE's fp32 rotation.
        cos = rope_cache[..., :head_dim]
        sin = rope_cache[..., head_dim:]
        xq_out = _npu_rotary_mul_shared_axis(query, cos, sin, "half").type_as(query)
        if key is None:
            return xq_out
        xk_out = _npu_rotary_mul_shared_axis(key, cos, sin, "half").type_as(key)
        return xq_out, xk_out


@override(
    target=VisionRoPE.Config,
    fqns=["model.vision_encoder.block.attn.rope"],
    description="AscendC fused 2D vision RoPE via torch_npu.npu_rotary_mul (half mode)",
)
def asc_rope(cfg: VisionRoPE.Config) -> AscVisionRoPE.Config:
    return derive(cfg, AscVisionRoPE.Config)
