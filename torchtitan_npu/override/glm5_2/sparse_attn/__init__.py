# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import torch
from torchtitan.config import derive, override

from torchtitan_npu.models.glm5_2.model import GlmSparseInnerAttention
from torchtitan_npu.override.deepseek_v3_2.sparse_attn.ascendc import (
    AscSparseIndexerLoss,
    AscSparseInnerAttention,
    AscVarlenMetadata,
)


class AscGlmSparseInnerAttention(AscSparseInnerAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(AscSparseInnerAttention.Config):
        @property
        def attention_metadata_key(self):
            return AscGlmSparseInnerAttention

    def forward(  # pyrefly: ignore [bad-override]
        self,
        q_nope_BLNH: torch.Tensor,
        k_nope_BL1H: torch.Tensor,
        q_rope_BLNH: torch.Tensor,
        k_rope_BL1H: torch.Tensor,
        idx_q_BLNH: torch.Tensor,
        idx_k_BL1H: torch.Tensor,
        idx_w_BLN: torch.Tensor,
        *,
        attention_masks: AscVarlenMetadata,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output, indices = self._forward_sparse(
            q_nope_BLNH,
            k_nope_BL1H,
            q_rope_BLNH,
            k_rope_BL1H,
            idx_q_BLNH,
            idx_k_BL1H,
            # npu_lightning_indexer takes BF16/FP16 weights; use its operand
            # in the KL backward too so both kernels score the same selection.
            idx_w_BLN.to(dtype=idx_q_BLNH.dtype),
            attention_masks=attention_masks,
            scale=scale,
        )
        # CP shards the sequence dimension. Keep B and L separate across the
        # local-map boundary while retaining the kernel's original storage.
        return output, indices.unflatten(0, q_nope_BLNH.shape[:2])


class AscGlmSharedSparseInnerAttention(AscSparseInnerAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(AscGlmSparseInnerAttention.Config):
        pass

    def forward(  # pyrefly: ignore [bad-override]
        self,
        q_nope_BLNH: torch.Tensor,
        k_nope_BL1H: torch.Tensor,
        q_rope_BLNH: torch.Tensor,
        k_rope_BL1H: torch.Tensor,
        sparse_indices: torch.Tensor,
        *,
        attention_masks: AscVarlenMetadata,
        scale: float,
    ) -> torch.Tensor:
        return self._forward_sparse(
            q_nope_BLNH,
            k_nope_BL1H,
            q_rope_BLNH,
            k_rope_BL1H,
            None,
            None,
            None,
            attention_masks=attention_masks,
            scale=scale,
            sparse_indices=sparse_indices.flatten(0, 1),
        )[0]


@override(
    target=GlmSparseInnerAttention.Config,
    description="AscendC sparse attention with explicit GLM-5.2 index reuse",
)
def asc(cfg: GlmSparseInnerAttention.Config) -> AscGlmSparseInnerAttention.Config:
    if cfg.indexer_loss is None:
        return derive(cfg, AscGlmSharedSparseInnerAttention.Config)
    return derive(
        cfg, AscGlmSparseInnerAttention.Config, indexer_loss=derive(cfg.indexer_loss, AscSparseIndexerLoss.Config)
    )
