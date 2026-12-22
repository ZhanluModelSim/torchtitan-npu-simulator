# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

__all__ = ["DeepSeekV41VisionEncoder"]

from dataclasses import dataclass, field, replace

import torch
import torch.nn.functional as F
from torchtitan.models.base.module import Module, ModuleList
from torchtitan.models.common import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.vision_encoder_sharding import (
    invariant_norm_sharding_config,
    vision_invariant_linear_sharding_config,
)

from torchtitan_npu.models.common.rope import HalfRotation


class UnmaskedVisionSDPA(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        pass

    def __init__(self, config: Config):
        super().__init__()

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return F.scaled_dot_product_attention(q, k, v)


class ImageMarkerEmbeddings(Module):
    """Learned embeddings for the three non-feature image protocol tokens."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int

    def __init__(self, config: Config):
        super().__init__()
        self.image_start = torch.nn.Parameter(torch.empty(config.dim))
        self.image_newline = torch.nn.Parameter(torch.empty(config.dim))
        self.image_end = torch.nn.Parameter(torch.empty(config.dim))

    def forward(self, hidden: torch.Tensor, token_types: torch.Tensor) -> torch.Tensor:
        markers = torch.stack(
            (
                self.image_start.to(hidden.dtype),
                self.image_newline.to(hidden.dtype),
                self.image_end.to(hidden.dtype),
                hidden.new_zeros(self.image_start.shape),
            )
        )
        types = token_types.to(torch.long)
        is_marker = types.eq(0).logical_or(types.eq(2)).logical_or(types.eq(3))
        marker_indices = torch.where(is_marker, (types - 1).clamp_min(0), types.new_full((), 3))
        selected = F.embedding(marker_indices, markers, padding_idx=3)
        return torch.where(is_marker.unsqueeze(-1), selected, hidden)


def _vision_rope_from_positions(hpos, wpos, rope_dim: int, theta: float):
    device = hpos.device
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim))
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    return freqs.cos().view(1, -1, 1, rope_dim), freqs.sin().view(1, -1, 1, rope_dim)


def _vision_rope(n_h: int, n_w: int, rope_dim: int, theta: float, device):
    hpos = torch.arange(n_h, device=device).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w, device=device).unsqueeze(0).expand(n_h, n_w)
    return _vision_rope_from_positions(hpos, wpos, rope_dim, theta)


def _vision_rope_batch(
    grids: torch.Tensor,
    max_tokens: int,
    rope_dim: int,
    theta: float,
    device,
    *,
    valid: torch.Tensor | None = None,
):
    """Build one 2D RoPE table per image instead of sharing the largest grid."""
    batch = grids.shape[0]
    if batch == 0 or max_tokens == 0:
        return (
            torch.ones((batch, max_tokens, 1, rope_dim), device=device, dtype=torch.float32),
            torch.zeros((batch, max_tokens, 1, rope_dim), device=device, dtype=torch.float32),
        )
    grids_long = grids.to(device=device, dtype=torch.long)
    heights = grids_long[:, 0]
    widths = grids_long[:, 1]
    positions = torch.arange(max_tokens, device=device, dtype=torch.long)
    if valid is None:
        valid = positions[None, :] < (heights * widths)[:, None]
    safe_widths = widths.clamp_min(1)
    hpos = (positions[None, :] // safe_widths[:, None]).masked_fill(~valid, 0)
    wpos = (positions[None, :] % safe_widths[:, None]).masked_fill(~valid, 0)
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim))
    freqs = (torch.stack((hpos, wpos), dim=-1).unsqueeze(-1).float() * inv_freq).flatten(2)
    return freqs.cos().unsqueeze(2), freqs.sin().unsqueeze(2)


def _vision_attention_mask(valid: torch.Tensor) -> torch.Tensor:
    if valid.ndim == 4:
        return valid
    return valid[:, None, :, None] & valid[:, None, None, :]


class PatchEmbed(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        patch_size: int
        dim: int

    def __init__(self, config: Config):
        super().__init__()
        self.proj = Linear.Config(
            in_features=3 * config.patch_size * config.patch_size,
            out_features=config.dim,
            bias=True,
            sharding_config=vision_invariant_linear_sharding_config(),
        ).build()

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return self.proj(patches)


class VisionAttention(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        num_heads: int

        rotary: HalfRotation.Config = field(default_factory=HalfRotation.Config)

    def __init__(self, config: Config, *, unmasked_sdpa: UnmaskedVisionSDPA.Config | None = None):
        super().__init__()
        self.rotary = config.rotary.build()
        self.unmasked_sdpa = (unmasked_sdpa or UnmaskedVisionSDPA.Config()).build()
        if config.dim % config.num_heads != 0:
            raise ValueError("vision dim must be divisible by vision heads")
        self.num_heads = config.num_heads
        self.head_dim = config.dim // config.num_heads
        self.wqkv = Linear.Config(
            in_features=config.dim,
            out_features=3 * config.dim,
            bias=True,
            sharding_config=vision_invariant_linear_sharding_config(),
        ).build()
        self.wo = Linear.Config(
            in_features=config.dim,
            out_features=config.dim,
            bias=True,
            sharding_config=vision_invariant_linear_sharding_config(),
        ).build()

    def forward(self, x, cos, sin, valid):
        unbatched = x.ndim == 2
        if unbatched:
            p, dim = x.shape
            qkv = self.wqkv(x)
            width = qkv.shape[-1] // 3
            q, k, v = (qkv.narrow(-1, i * width, width) for i in range(3))
            q = q.view(p, self.num_heads, self.head_dim)
            k = k.view(p, self.num_heads, self.head_dim)
            v = v.view(p, self.num_heads, self.head_dim)
            q = self.rotary(q, cos, sin)
            k = self.rotary(k, cos, sin)
            # Keep the batch dimension so SDPA can select a fused attention backend.
            out = self.unmasked_sdpa(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
            )
            return self.wo(out.squeeze(0).transpose(0, 1).reshape(p, dim))

        n, p, dim = x.shape
        qkv = self.wqkv(x)
        width = qkv.shape[-1] // 3
        q, k, v = (qkv.narrow(-1, i * width, width) for i in range(3))
        q = q.view(n, p, self.num_heads, self.head_dim)
        k = k.view(n, p, self.num_heads, self.head_dim)
        v = v.view(n, p, self.num_heads, self.head_dim)
        q = self.rotary(q, cos, sin).transpose(1, 2)
        k = self.rotary(k, cos, sin).transpose(1, 2)
        v = v.transpose(1, 2)
        mask = _vision_attention_mask(valid)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        return self.wo(out.transpose(1, 2).reshape(n, p, dim))


class VisionMLP(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        inter_dim: int

    def __init__(self, config: Config):
        super().__init__()
        self.w1 = Linear.Config(
            in_features=config.dim,
            out_features=2 * config.inter_dim,
            bias=False,
            sharding_config=vision_invariant_linear_sharding_config(),
        ).build()
        self.w2 = Linear.Config(
            in_features=config.inter_dim,
            out_features=config.dim,
            bias=False,
            sharding_config=vision_invariant_linear_sharding_config(),
        ).build()

    def forward(self, x):
        hidden = self.w1(x)
        width = hidden.shape[-1] // 2
        gate, up = hidden.narrow(-1, 0, width), hidden.narrow(-1, width, width)
        return self.w2(F.silu(gate) * up)


class VisionBlock(Module):
    attention_type = VisionAttention

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        num_heads: int
        inter_dim: int
        norm_eps: float = 1e-6
        norm: RMSNorm.Config = field(default_factory=lambda: RMSNorm.Config(normalized_shape=1))

        rotary: HalfRotation.Config = field(default_factory=HalfRotation.Config)

    def __init__(self, config: Config, *, unmasked_sdpa: UnmaskedVisionSDPA.Config | None = None):
        super().__init__()
        self.norm1 = replace(
            config.norm,
            normalized_shape=config.dim,
            eps=config.norm_eps,
            sharding_config=invariant_norm_sharding_config(),
        ).build()
        self.attn = self.attention_type.Config(dim=config.dim, num_heads=config.num_heads, rotary=config.rotary).build(
            unmasked_sdpa=unmasked_sdpa
        )
        self.norm2 = replace(
            config.norm,
            normalized_shape=config.dim,
            eps=config.norm_eps,
            sharding_config=invariant_norm_sharding_config(),
        ).build()
        self.mlp = VisionMLP.Config(dim=config.dim, inter_dim=config.inter_dim).build()

    def forward(self, x, cos, sin, valid):
        x = x + self.attn(self.norm1(x), cos, sin, valid)
        return x + self.mlp(self.norm2(x))


class ImageAligner(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        text_dim: int
        downsample_ratio: int

    def __init__(self, config: Config):
        super().__init__()
        self.downsample_ratio = config.downsample_ratio
        in_dim = config.dim * self.downsample_ratio**2
        self.w1 = Linear.Config(
            in_features=in_dim,
            out_features=config.text_dim,
            bias=True,
            sharding_config=vision_invariant_linear_sharding_config(),
        ).build()
        self.w2 = Linear.Config(
            in_features=config.text_dim,
            out_features=config.text_dim,
            bias=True,
            sharding_config=vision_invariant_linear_sharding_config(),
        ).build()

    def _forward_uniform(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        ratio = self.downsample_ratio
        batch, _, dim = x.shape
        sample = x[:, : height * width].reshape(batch, height, width, dim)
        pad_h = (-height) % ratio
        pad_w = (-width) % ratio
        if pad_h or pad_w:
            sample = F.pad(sample, (0, 0, 0, pad_w, 0, pad_h))
        out_h, out_w = (height + pad_h) // ratio, (width + pad_w) // ratio
        features = sample.reshape(batch, out_h, ratio, out_w, ratio, dim).permute(0, 1, 3, 5, 2, 4)
        features = features.reshape(batch * out_h * out_w, dim * ratio * ratio)
        return self.w2(F.gelu(self.w1(features))).view(batch, out_h * out_w, self.w2.out_features)

    def forward(self, x, grids, *, patch_indices=None, grid_hw: tuple[int, int] | None = None):
        ratio = self.downsample_ratio
        if patch_indices is not None:
            # Match unfold's channel-major order and zero padding at grid edges.
            x_padded = torch.cat((x.new_zeros((1, x.shape[-1])), x), dim=0)
            gather_idx = torch.where(patch_indices >= 0, patch_indices.to(torch.long) + 1, 0)
            patches = F.embedding(gather_idx, x_padded, padding_idx=0)
            features = patches.transpose(1, 2).flatten(1)
            return self.w2(F.gelu(self.w1(features)))

        batch, max_patches, dim = x.shape
        in_dim = dim * ratio * ratio
        if batch == 0:
            empty = self.w2(F.gelu(self.w1(x.new_empty((0, in_dim)))))
            return empty.view(0, 0, self.w2.out_features) + x.sum().to(empty.dtype) * 0
        if batch == 1:
            height, width = grid_hw if grid_hw is not None else tuple(int(value) for value in grids[0].tolist())
            return self._forward_uniform(x, height, width)

        grids_long = grids.to(device=x.device, dtype=torch.long)
        heights = grids_long[:, 0]
        widths = grids_long[:, 1]
        out_h = (heights + ratio - 1) // ratio
        out_w = (widths + ratio - 1) // ratio
        out_counts = out_h * out_w
        min_h, max_h, min_w, max_w, max_tokens, total_tokens = torch.stack(
            (heights.min(), heights.max(), widths.min(), widths.max(), out_counts.max(), out_counts.sum())
        ).tolist()
        if total_tokens == 0:
            empty = self.w2(F.gelu(self.w1(x.new_empty((0, in_dim)))))
            return empty.new_zeros((batch, 0, self.w2.out_features)) + (x.sum().to(empty.dtype) * 0 + empty.sum() * 0)
        if min_h == max_h and min_w == max_w:
            return self._forward_uniform(x, min_h, min_w)

        x_padded = torch.cat((x.new_zeros((1, dim)), x.reshape(batch * max_patches, dim)), dim=0)
        offsets = torch.arange(ratio, device=x.device, dtype=torch.long)
        if total_tokens == batch * max_tokens:
            token_pos = torch.arange(max_tokens, device=x.device, dtype=torch.long)
            oh = token_pos[None, :] // out_w[:, None]
            ow = token_pos[None, :] % out_w[:, None]
            rows = oh[:, :, None, None] * ratio + offsets[None, None, :, None]
            cols = ow[:, :, None, None] * ratio + offsets[None, None, None, :]
            in_bounds = (rows < heights[:, None, None, None]) & (cols < widths[:, None, None, None])
            base = (torch.arange(batch, device=x.device, dtype=torch.long) * max_patches)[:, None, None, None]
            raw_idx = base + rows * widths[:, None, None, None] + cols + 1
            gather_idx = torch.where(in_bounds, raw_idx, 0).reshape(batch * max_tokens, ratio * ratio)
            patches = F.embedding(gather_idx, x_padded, padding_idx=0)
            features = patches.transpose(1, 2).flatten(1)
            return self.w2(F.gelu(self.w1(features))).view(batch, max_tokens, self.w2.out_features)

        ends = out_counts.cumsum(0)
        starts = ends - out_counts
        flat_t = torch.arange(total_tokens, device=x.device, dtype=torch.long)
        img_idx = torch.searchsorted(ends, flat_t, right=True)
        local_t = flat_t - starts.index_select(0, img_idx)
        img_h = heights.index_select(0, img_idx)
        img_w = widths.index_select(0, img_idx)
        img_out_w = out_w.index_select(0, img_idx)
        oh = local_t // img_out_w
        ow = local_t % img_out_w
        rows = oh[:, None, None] * ratio + offsets[None, :, None]
        cols = ow[:, None, None] * ratio + offsets[None, None, :]
        in_bounds = (rows < img_h[:, None, None]) & (cols < img_w[:, None, None])
        raw_idx = (img_idx * max_patches)[:, None, None] + rows * img_w[:, None, None] + cols + 1
        gather_idx = torch.where(in_bounds, raw_idx, 0).reshape(total_tokens, ratio * ratio)
        patches = F.embedding(gather_idx, x_padded, padding_idx=0)
        features = patches.transpose(1, 2).flatten(1)
        aligned = self.w2(F.gelu(self.w1(features)))
        dst_idx = img_idx * max_tokens + local_t
        return (
            aligned.new_zeros((batch * max_tokens, aligned.shape[-1]))
            .index_copy(0, dst_idx, aligned)
            .view(batch, max_tokens, aligned.shape[-1])
        )


class DeepSeekV41VisionEncoder(Module):
    block_type = VisionBlock

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int = 1024
        num_layers: int = 32
        num_heads: int = 16
        inter_dim: int = 2816
        patch_size: int = 14
        rope_theta: float = 10000.0
        text_dim: int = 4096
        downsample_ratio: int = 3
        norm_eps: float = 1e-6
        unmasked_sdpa: UnmaskedVisionSDPA.Config = field(default_factory=UnmaskedVisionSDPA.Config)
        norm: RMSNorm.Config = field(default_factory=lambda: RMSNorm.Config(normalized_shape=1))

        rotary: HalfRotation.Config = field(default_factory=HalfRotation.Config)

    def __init__(self, config: Config):
        super().__init__()
        self.dim = config.dim
        self.num_heads = config.num_heads
        self.rope_theta = config.rope_theta
        self.patch_embed = PatchEmbed.Config(patch_size=config.patch_size, dim=config.dim).build()
        self.blocks = ModuleList(
            [
                self.block_type.Config(
                    dim=config.dim,
                    num_heads=config.num_heads,
                    inter_dim=config.inter_dim,
                    norm_eps=config.norm_eps,
                    norm=config.norm,
                    rotary=config.rotary,
                ).build(unmasked_sdpa=config.unmasked_sdpa)
                for _ in range(config.num_layers)
            ]
        )
        self.norm = replace(
            config.norm,
            normalized_shape=config.dim,
            eps=config.norm_eps,
            sharding_config=invariant_norm_sharding_config(),
        ).build()
        self.aligner = ImageAligner.Config(
            dim=config.dim,
            text_dim=config.text_dim,
            downsample_ratio=config.downsample_ratio,
        ).build()

    def forward(
        self, patches: torch.Tensor, grids: torch.Tensor, *, patch_indices: torch.Tensor | None = None
    ) -> torch.Tensor:
        if patch_indices is not None:
            x = self.patch_embed(patches.squeeze(0))
            position = torch.arange(x.shape[0], device=x.device)
            width = grids[0, 1]
            rope_dim = self.dim // self.num_heads // 2
            cos, sin = _vision_rope_from_positions(position // width, position % width, rope_dim, self.rope_theta)
            cos, sin = cos.squeeze(0), sin.squeeze(0)
            valid = torch.ones_like(position, dtype=torch.bool)
            for block in self.blocks:
                x = block(x, cos, sin, valid)
            return self.aligner(self.norm(x), grids, patch_indices=patch_indices)

        if patches.shape[0] == 1:
            height, width = (int(value) for value in grids[0].tolist())
            patch_count = height * width
            x = self.patch_embed(patches[0, :patch_count])
            rope_dim = self.dim // self.num_heads // 2
            cos, sin = _vision_rope(height, width, rope_dim, self.rope_theta, x.device)
            cos, sin = cos.squeeze(0), sin.squeeze(0)
            valid = torch.ones(patch_count, dtype=torch.bool, device=x.device)
            for block in self.blocks:
                x = block(x, cos, sin, valid)
            x = self.norm(x)
            return self.aligner(x.unsqueeze(0), grids, grid_hw=(height, width))

        x = self.patch_embed(patches)
        grids_long = grids.to(device=x.device, dtype=torch.long)
        num_patches = grids_long[:, 0] * grids_long[:, 1]
        valid = torch.arange(x.shape[1], device=x.device, dtype=torch.long)[None, :] < num_patches[:, None]
        attn_mask = _vision_attention_mask(valid)
        rope_dim = self.dim // self.num_heads // 2
        cos, sin = _vision_rope_batch(grids_long, x.shape[1], rope_dim, self.rope_theta, x.device, valid=valid)
        for block in self.blocks:
            x = block(x, cos, sin, attn_mask)
        return self.aligner(self.norm(x), grids_long)
