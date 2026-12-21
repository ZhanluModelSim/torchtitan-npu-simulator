# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import spmd_types as spmd
import torch
import torch.nn.functional as F
from torchtitan.models.common import Linear
from torchtitan.models.common.decoder_sharding import dense_activation_placement
from torchtitan.models.deepseek_v3.model import DeepSeekV3TransformerBlock
from torchtitan.models.deepseek_v3.mtp import roll_mtp_sequence

from torchtitan_npu.models.deepseek_v3_2.model import (
    Attention,
    AttentionMetadata,
    DeepSeekV32Model,
    SparseInnerAttention,
)
from torchtitan_npu.patches.torch.distributed.fsdp import suppress_fsdp_forward_prefetch

if TYPE_CHECKING:
    from torchtitan.models.common import ComplexRoPE
    from torchtitan.models.common.attention import AttentionMasksType

    from torchtitan_npu.models.deepseek_v3_2.geometry import DsaBuildOptions, DsaGeometry
    from torchtitan_npu.models.deepseek_v3_2.mtp import DsaMTPBatch
    from torchtitan_npu.patches.torchtitan.models.common.attention_metadata import AttentionMetadataMap


class Float32Linear(Linear):
    """GLM computes expert logits and indexer weights in FP32."""

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=input.device.type, enabled=False):
            return F.linear(input.float(), self.weight.float())


class GlmSparseInnerAttention(SparseInnerAttention):
    """Attn-gym reference implementation of selection and reuse."""

    @dataclass(kw_only=True, slots=True)
    class Config(SparseInnerAttention.Config):
        @property
        def attention_metadata_key(self):
            return GlmSparseInnerAttention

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
        attention_masks: AttentionMetadata,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_sparse(
            q_nope_BLNH,
            k_nope_BL1H,
            q_rope_BLNH,
            k_rope_BL1H,
            idx_q_BLNH,
            idx_k_BL1H,
            idx_w_BLN,
            attention_masks=attention_masks,
            scale=scale,
        )


class GlmSharedSparseInnerAttention(SparseInnerAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(GlmSparseInnerAttention.Config):
        pass

    def forward(  # pyrefly: ignore [bad-override]
        self,
        q_nope_BLNH: torch.Tensor,
        k_nope_BL1H: torch.Tensor,
        q_rope_BLNH: torch.Tensor,
        k_rope_BL1H: torch.Tensor,
        sparse_indices: torch.Tensor,
        *,
        attention_masks: AttentionMetadata,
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
            sparse_indices=sparse_indices,
        )[0]


class GlmAttention(Attention):
    """Every layer owns its MLA projections; only selection layers own an indexer."""

    @dataclass(kw_only=True, slots=True)
    class Config(Attention.Config):
        pass

    def forward(
        self,
        x_BLD: torch.Tensor,
        attention_masks: AttentionMasksType,
        positions: torch.Tensor | None = None,
        sparse_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qr, query, kv, query_rope, key_rope = self._project_mla(x_BLD, positions)
        args = (query, kv, query_rope, key_rope)
        if self.indexer is not None:
            indexer_inputs = self._project_indexer(x_BLD, qr, positions)
            output, sparse_indices = self.inner_attention(
                *args,
                *indexer_inputs,
                attention_masks=attention_masks,
                scale=self.softmax_scale,
            )
        else:
            if sparse_indices is None:
                raise ValueError("GLM-5.2 shared attention requires preceding full-layer sparse indices.")
            output = self.inner_attention(
                *args,
                sparse_indices,
                attention_masks=attention_masks,
                scale=self.softmax_scale,
            )
        return self._finish_mla(output), sparse_indices


class GlmBlock(DeepSeekV3TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV3TransformerBlock.Config):
        pass

    def forward(  # pyrefly: ignore [bad-override]
        self,
        x: torch.Tensor,
        attention_masks: AttentionMasksType,
        positions: torch.Tensor | None = None,
        sparse_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attention, selection = self.attention(self.attention_norm(x), attention_masks, positions, sparse_indices)
        x = x + attention
        ffn = self.moe if self.moe_enabled else self.feed_forward
        return x + ffn(self.ffn_norm(x)), selection


class GlmMTPAttention(GlmAttention):
    """One standalone selection for the standard MTP transformer block."""

    @dataclass(kw_only=True, slots=True)
    class Config(GlmAttention.Config):
        pass

    def forward(  # pyrefly: ignore [bad-override]
        self,
        x_BLD: torch.Tensor,
        attention_masks: AttentionMasksType,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return super().forward(x_BLD, attention_masks, positions)[0]


class Glm52Model(DeepSeekV32Model):
    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV32Model.Config):
        @staticmethod
        def _build_with_geometry(
            geometry: DsaGeometry,
            *,
            options: DsaBuildOptions,
            rope: ComplexRoPE.Config,
            num_mtp_layers: int,
        ) -> Glm52Model.Config:
            from . import _build_model_from_geometry

            return _build_model_from_geometry(geometry, options=options, rope=rope, num_mtp_layers=num_mtp_layers)

        def update_from_config(self, *, config, **kwargs):
            if config.parallelism.pipeline_parallel_degree > 1:
                raise ValueError("GLM-5.2 requires a pipeline parallel degree of one.")
            super(Glm52Model.Config, self).update_from_config(config=config, **kwargs)
            selection_layout = dense_activation_placement(tp=spmd.R)
            for layer in (*self.layers, *self.mtp_layers):
                attention = layer.attention
                inner = attention.inner_attention.sharding_config
                assert inner is not None
                assert inner.in_src_shardings is not None and inner.in_dst_shardings is not None
                assert inner.out_src_shardings is not None
                if attention.indexer is not None:
                    inner.out_src_shardings = (inner.out_src_shardings, selection_layout)
                else:
                    for sharding in (inner.in_src_shardings, inner.in_dst_shardings):
                        del sharding["idx_q_BLNH"], sharding["idx_k_BL1H"], sharding["idx_w_BLN"]
                        sharding["sparse_indices"] = selection_layout

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_masks: AttentionMasksType | None = None,
        *,
        attention_metadata: AttentionMetadataMap | None = None,
        mtp_batch: DsaMTPBatch | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        hidden = self.tok_embeddings(tokens)
        selection = None
        for layer in self.layers.values():
            # Keep the actual per-forward tensor as an explicit block input so
            # checkpoint replay cannot read a later layer's selection.
            attention = cast("GlmAttention", layer.attention)
            masks = (
                attention_masks
                if attention_metadata is None
                else attention_metadata.get(attention.attention_metadata_key)  # pyrefly: ignore [missing-attribute]
            )
            if attention.indexer is not None:
                hidden, selection = layer(hidden, masks, positions)
            else:
                hidden, selection = layer(hidden, masks, positions, selection)

        if self.mtp_layers is None:
            main_hidden = self.norm(hidden)
            return main_hidden if self._skip_lm_head else self.lm_head(main_hidden)

        if self._skip_lm_head:
            raise ValueError("GLM-5.2 MTP requires the unchunked MTP loss.")
        mtp = self.mtp_layers[0]
        attention = cast("GlmMTPAttention", mtp.attention)
        masks = (
            attention_masks if attention_metadata is None else attention_metadata.get(attention.attention_metadata_key)  # pyrefly: ignore [missing-attribute]
        )
        if mtp_batch is not None:
            return self._forward_sharded_mtp(hidden, masks, positions, mtp_batch)
        main_hidden = self.norm(hidden)
        shifted, valid_mask = roll_mtp_sequence(
            tokens, shift=1, positions=positions, fill_value=0, return_valid_mask=True
        )
        with suppress_fsdp_forward_prefetch(self.tok_embeddings):
            shifted_embeddings = self.tok_embeddings(shifted)
        mtp_hidden = mtp(shifted_embeddings, hidden, valid_mask, masks, positions)
        return [self.lm_head(main_hidden), self.lm_head(mtp_hidden)]
