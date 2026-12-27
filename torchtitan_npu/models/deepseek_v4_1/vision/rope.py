# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""2D RoPE module for the DeepSeek-V4.1 vision encoder."""

from dataclasses import dataclass

import torch
from torchtitan.models.common.rope import CosSinRoPE


class VisionRoPE(CosSinRoPE):
    """2D cos/sin RoPE for packed vision patches.

    Positions are ``(num_tokens, 2)`` ``(row, col)`` patch indices built by the
    encoder from ``grid_thw``. The inherited table is indexed by either index;
    the rotary layout puts row frequencies in the first half of each copy and
    column frequencies in the second (the inherited 1D table holds both copies).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(CosSinRoPE.Config):
        def __post_init__(self) -> None:
            if self.dim % 4 != 0:
                raise ValueError(f"VisionRoPE dim ({self.dim}) must be divisible by 4.")

    def _reshape_cache(
        self,
        query: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if positions is None or positions.ndim != 2 or positions.shape[-1] != 2:
            raise ValueError(
                f"VisionRoPE expects (num_tokens, 2) row/col positions, got "
                f"{None if positions is None else tuple(positions.shape)}."
            )
        dim = self.cache.shape[-1] // 2
        row, col = positions[:, 0].long(), positions[:, 1].long()
        # The table stores `theta = cat([freqs, freqs])` with `freqs` of width
        # `dim // 2`; the vision layout only uses its even frequency slots.
        cos = self.cache[:, :dim][:, 0 : dim // 2 : 2]
        sin = self.cache[:, dim:][:, 0 : dim // 2 : 2]
        cos_row, cos_col = cos[row], cos[col]
        sin_row, sin_col = sin[row], sin[col]
        cos_full = torch.cat([cos_row, cos_col, cos_row, cos_col], dim=-1)
        sin_full = torch.cat([sin_row, sin_col, sin_row, sin_col], dim=-1)
        return torch.cat([cos_full, sin_full], dim=-1).unsqueeze(1)
