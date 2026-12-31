# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Parts of this file are adapted from torchtitan/models/deepseek_v4/model.py (v0.4.0).
# https://github.com/pytorch/torchtitan/tree/45e33cd413b64cb37a7840cfd3c9765d3c639ae1
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek V4.1 backbones: the text stack and its multimodal extension.

Shape legend for this file:
    T = folded tokens, D = model dimension, hc = ``hc_mult`` residual
    branches.

:class:`DeepSeekV41Model` is the text-only backbone — a plain
:class:`torchtitan.models.common.decoder.Decoder` with no MTP depths and no vision
tower.  :class:`DeepSeekV41MultimodalModel` subclasses it and adds the vision tower, the
image markers and the modality-routing bias; the only things that differ are the input
embedding construction and whether an ``image_mask`` reaches the block, so the text
stack carries no vision parameter, no vision branch and no vision import.

The block carries the residual stream as ``hc`` parallel branches and threads the
cross-layer attention state (compressed KV, index keys, selected entries, student
logits, candidate pool) explicitly: an attention source layer returns the tensors it
produced, every other layer returns what it was handed.  That keeps the reuse structure
visible in the forward signature instead of in mutable module state, at the cost of a
longer tuple.

Single-Pass mHC means each sublayer collapses its input with the mixing coefficients
predicted by the *previous* sublayer, so the block returns the coefficients its
successor needs.  The stack has no learned output head: the model collapses the
branches with the last block's coefficients and feeds the result straight to the output
norm.

Packed documents are described by :class:`DeepSeekV41Metadata`: one frame per addressed
tensor, whose packed boundaries are the only varlen metadata there is.  Both consumers read
those frames and nothing else -- the torch-native core and inner_indexer address the row with
them, and the fused ports grid the same ones -- so a document never needs a second
description.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast

import torch
import torch_remat as remat
from torch import nn
from torch.utils._pytree import register_dataclass
from torchtitan.distributed.local_compile import local_compile
from torchtitan.experiments.graph_trainer.model import GraphTrainerModel
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.decoder_sharding import decoder_input_sharding
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.multimodal import (
    MultimodalModel,
    add_zero_vision_dependency,
    build_dummy_vision_inputs,
    build_vision_bank_indices,
    gather_vision_embeds,
)
from torchtitan.models.common.vision_encoder_sharding import multimodal_input_sharding

from torchtitan_npu.config import ModelCompileConfig  # noqa: TC001 - Resolved by config introspection.
from torchtitan_npu.models.common.attention_metadata import GeometryAttentionMetadataMixin
from torchtitan_npu.models.common.compile_policy import compiles_under_cp
from torchtitan_npu.models.common.metadata import KernelFrame

from .engram import Engram, HostEngramTable
from .indexer import IndexerMode
from .mhc import HcPost, HcPre

if TYPE_CHECKING:
    from collections.abc import Callable

    from torchtitan.models.common import Embedding
    from torchtitan.models.common.moe import MoE

    from torchtitan_npu.models.common.attention_metadata import AttentionMetadataMap

    from .attention import Attention
    from .vision.vision_encoder import DeepSeekVisionAligner, DeepSeekVisionEncoder

logger = logging.getLogger(__name__)


@local_compile("deepseek_v41_final_collapse", batch_invariant=False)
def _final_collapse(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Compile only the decoder output. Per-layer mHC also calls HcPre.collapse."""
    return HcPre.collapse(x, pre_mix)


def _apply_encoder_activation_remat(encoder, activation_remat, *, prefix: str) -> None:
    """Checkpoint one encoder's layers with names unique to that encoder.

    ``activation_remat.apply`` names every block ``layers.N``. A multimodal
    model has decoder, vision and aligner block stacks in one forward, so use
    an encoder-qualified region name here instead of calling that helper twice.
    """
    layers = encoder.get_submodule("layers")
    transformer_blocks = list(layers.named_children())
    if not transformer_blocks:
        logger.info("%s found no transformer blocks in this model part", type(encoder).__name__)
        return
    for layer_id, transformer_block in transformer_blocks:
        transformer_block.configure_remat_regions(
            activation_remat.save_regions,
            activation_remat.recompute_regions,
        )
        region_name = f"{prefix}.layers.{layer_id}"
        transformer_block.forward = remat.checkpoint(
            region_name=region_name,
            determinism_check=activation_remat.determinism_check,
            preserve_rng_state=False,
        )(transformer_block.forward)


@dataclass(frozen=True, kw_only=True, slots=True)
class DeepSeekV41Metadata:
    """The packed row's frames, built by the attention backends' config.

    Upstream's pair of cumulative boundaries -- ``cu_seq_q`` for the queries and ``cu_seq_k`` for
    the keys this entry addresses -- plus one :class:`KernelFrame` per addressed tensor (the
    queries, the sliding-window keys and, for a geometry that pools, the compressed keys) and the
    key stream's own positions.  ``cu_seq_k`` is the **pool grid**: an entry belongs to one
    compression ratio (the metadata map key carries it), so the backend that builds the entry pools
    the row there and no consumer divides by its ratio at call time. Ratios 0 and 1 keep
    ``cu_seq_k == cu_seq_q``.

    A vendor backend extends this entry with the records its own kernels launch (the AscendC
    entry adds ``aicpu_metadata``); the frames belong here, because they describe the tensors
    rather than any kernel's operator outputs.  A kernel that cannot read a frame as stated --
    arch22's TND kernels ignore ``seqused`` and anchor their mask at the frame's end -- restates it
    at its own call site (``override/a3_workaround.py``) rather than here.
    """

    cu_seq_q: torch.Tensor
    """Packed document boundaries of the row (``int32``, ``n_documents + 1``): the offsets
    Attention Gym's ``gather_attn`` takes as ``cu_seqlens`` and the kernels as ``cu_seqlens_*``."""

    cu_seq_k: torch.Tensor
    """The key side's boundaries this entry addresses: the row's own for a layer that does not
    pool, its ``compress_ratio``-folded grid for one that does.  Precomputed by the backend that
    knows the ratio, so the core reads a boundary set instead of dividing one per layer."""

    position_k: torch.Tensor
    """The key stream's own document-relative positions (``[B, C]``, ``C`` the row under one degree).

    The queries rotate at the positions carried beside the input, which are the query frame's by
    construction, so the entry states only the other side: the stream the key projections read.
    They are the document-relative positions of the input to the compressor.
    """

    ratio: int
    """The compression ratio this entry describes; every consumer grids this ratio."""

    q: KernelFrame
    """The query frame: the row's boundaries at one degree, this rank's chunks under CP."""

    swa_k: KernelFrame
    """The sliding-window keys' frame: the whole row at every degree, with ``seqused`` the
    per-document reach."""

    cmp_k: KernelFrame | None
    """The compressed pool's frame (``None`` for a geometry that does not pool)."""


register_dataclass(DeepSeekV41Metadata, serialized_type_name=f"{DeepSeekV41Metadata.__module__}.DeepSeekV41Metadata")


def build_v41_frames(
    cu_seq_q: torch.Tensor,
    cu_seq_k: torch.Tensor,
    ratio: int,
) -> tuple[KernelFrame, KernelFrame, KernelFrame | None]:
    """The row's frames: boundary differences as the prefixes, the pool folded at this ratio."""
    seqused = torch.diff(cu_seq_q).to(torch.int32)
    q = KernelFrame(cu_seqlens=cu_seq_q, seqused=seqused)
    swa_k = KernelFrame(cu_seqlens=cu_seq_q, seqused=seqused)
    cmp_k = None
    if ratio > 0:
        cmp_k = KernelFrame(
            cu_seqlens=cu_seq_k,
            seqused=(seqused // ratio).to(torch.int32),
            # A ratio of one addresses the row itself: the axis is not folded, so there is no
            # trailing group and the frame keeps ``residual`` unset.  A3's kernels take zeros
            # for it; A5's reject a value, so the frame's ``None`` passes through.
            residual=None if ratio == 1 else (seqused % ratio).to(torch.int32),
        )
    return q, swa_k, cmp_k


class DeepSeekV41TransformerBlock(TransformerBlock):
    """Transformer block with HC mixing around attention and the MoE feed-forward."""

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        # Redeclared with the V4.1 types so config builders can reach the fields the
        # sharding and MTP helpers need.
        attention: Attention.Config  # pyrefly: ignore [bad-override]
        feed_forward: MoE.Config  # pyrefly: ignore [bad-override]
        hc_attn_pre: HcPre.Config
        hc_ffn_pre: HcPre.Config
        hc_post: HcPost.Config
        engram: Engram.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        cfg = config
        self.moe_enabled = True
        self.attention = cfg.attention.build()
        self.attention_norm = cfg.attention_norm.build()
        self.ffn_norm = cfg.ffn_norm.build()
        self.feed_forward = cfg.feed_forward.build()
        self.hc_attn_pre = cfg.hc_attn_pre.build()
        self.hc_ffn_pre = cfg.hc_ffn_pre.build()
        self.hc_post = cfg.hc_post.build()
        self.engram = cfg.engram.build() if cfg.engram is not None else None
        self._remat_encode_optional_outputs = False

    def configure_remat_regions(self, save_patterns, recompute_patterns=()):
        super().configure_remat_regions(save_patterns, recompute_patterns)
        self._remat_encode_optional_outputs = True

    def forward(
        self,
        x: torch.Tensor,
        input_ids: torch.Tensor,
        attention_metadata: DeepSeekV41Metadata,
        positions: torch.Tensor | None = None,
        *,
        pre_mix: torch.Tensor,
        cmp_k: torch.Tensor | None = None,
        idx_k: torch.Tensor | None = None,
        topk_indices: torch.Tensor | None = None,
        topk_scores: torch.Tensor | None = None,
        candidates: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        engram_token_history: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Returns ``(x, pre_mix, cmp_k, idx_k, topk_indices, topk_scores, candidates)``.

        ``pre_mix`` is the attention-input coefficient the next block must consume, and
        the shared attention tensors are this block's contribution to the chain.
        ``image_mask`` is the block's only modality input and comes last, after the
        cross-layer attention state: the text stack's forward signature is that state
        and nothing else.  It is ``None`` whenever the caller has no modality, which is
        every text-only forward, and both consumers already read that as "no modality".
        """
        if self.engram is not None:
            x = self.engram(x, input_ids, positions, image_mask=image_mask, token_history=engram_token_history)
        residual = x
        x, attn_pre, post, comb = self.hc_attn_pre(x, pre_mix)
        x, cmp_k, idx_k, topk_indices, topk_scores, candidates = self.attention(
            self.attention_norm(x),
            positions,
            attention_metadata,
            cmp_k=cmp_k,
            idx_k=idx_k,
            topk_indices=topk_indices,
            topk_scores=topk_scores,
            candidates=candidates,
            aux_loss_denominator=aux_loss_denominator,
            padding_mask_T=padding_mask,
        )
        remat.recompute_needs_tensor(x)
        x = self.hc_post(x, residual, post, comb)

        residual = x
        x, ffn_pre, post, comb = self.hc_ffn_pre(x, attn_pre)
        x = self.feed_forward(
            self.ffn_norm(x),
            image_mask=image_mask,
            padding_mask_T=padding_mask,
            aux_loss_denominator=aux_loss_denominator,
        )
        if torch.compiler.is_compiling():
            remat.recompute_needs_tensor(x)
            x = self.hc_post(x, residual, post, comb)
        else:
            # The block ends here. Post backward needs its four inputs, and
            # nothing in this block reads the post result during replay.
            x = remat.region(self.hc_post, self.remat_region_name("moe_hc_post"), recompute=False)(
                x, residual, post, comb
            )
        outputs = (x, ffn_pre, cmp_k, idx_k, topk_indices, topk_scores, candidates)
        if self._remat_encode_optional_outputs:
            # torch_remat's checkpoint boundary only accepts tensors. Attention
            # carry tensors have rank >= 2, so a scalar bool marks an absent slot.
            return tuple(value if value is not None else x.new_zeros((), dtype=torch.bool) for value in outputs)
        return outputs


def _layer_attention_metadata(attention_metadata: AttentionMetadataMap, layer: nn.Module) -> DeepSeekV41Metadata:
    """The metadata one layer reads: its own map entry, keyed by its backend.

    Upstream #4897 hands every layer the entry its own attention backend named, which is what
    lets one stack carry several backends -- or, with a geometry key, several geometries of one
    backend -- at once.  The key is the layer's own, so a missing entry means the config built
    no metadata for a backend the layer runs: a failure, not a reason to hand the layer another
    geometry's grid.
    """
    key = layer.attention.attention_metadata_key  # pyrefly: ignore [missing-attribute]
    metadata = attention_metadata.get(key)
    if metadata is None:
        raise ValueError(f"no attention metadata was built for {key!r}")
    # The map's value type is the pinned union (a Flex/Varlen mask or a varlen metadata); this
    # stack's backends only ever publish the row contract, which is what the layer reads.
    return cast("DeepSeekV41Metadata", metadata)


class DeepSeekV41Model(GeometryAttentionMetadataMixin, Decoder):
    """DeepSeek-V4.1 text backbone: CSA2 policy over the packed varlen contract.

    No MTP depths, no vision tower, no modality input: the stack consumes tokens,
    positions and the model-owned metadata, and nothing else.  The multimodal stack is
    :class:`DeepSeekV41MultimodalModel`, which only changes how the input embeddings are
    built and whether an ``image_mask`` reaches the blocks.
    """

    supports_pipeline_parallel = False

    def _validate_parallelize_kwargs(self, **kwargs) -> None:
        from .parallelize import validate_deepseek_v4_1_parallelism

        parallelism = kwargs["parallelism"]
        validate_deepseek_v4_1_parallelism(self.config, training=kwargs.get("training"), parallelism=parallelism)
        if getattr(parallelism, "disable_expert_replication", False):
            from .engram.host import HostEngramTable

            for module in self.modules():
                if isinstance(module, HostEngramTable) and module.shard_over_efsdp:
                    module._shard_over_dp_replicate = True

    def parallelize(self, **kwargs):
        self._validate_parallelize_kwargs(**kwargs)
        return super().parallelize(**kwargs)

    @classmethod
    def _register_optimizer_hooks(cls, optimizers, model_parts, parallelism_context):
        from torchtitan.models.common.aux_loss import register_aux_loss_zero_hook
        from torchtitan.models.common.moe import register_moe_load_balancing_hook

        from .peft_adapter import is_lora_parameter

        if not any(is_lora_parameter(name) for model in model_parts for name, _ in model.named_parameters()):
            register_moe_load_balancing_hook(optimizers, model_parts, parallelism_context)
        register_aux_loss_zero_hook(optimizers, model_parts, parallelism_context)

    def apply_model_compile(self, model_compile):
        if getattr(self, "_blocks_compiled", False):
            return
        from .parallelize import _apply_compile_v4_1

        _apply_compile_v4_1(self, compile_config=model_compile)
        self._blocks_compiled = True

    def _apply_fsdp(self, **kwargs):
        from .parallelize import apply_deepseek_v4_1_fsdp

        if self.config.block_compile is not None:
            if compiles_under_cp(kwargs["parallelism_context"]):
                self.apply_model_compile(self.config.block_compile)
            else:
                logger.warning(
                    "Skipping block_compile for %s: arch22 fused kernels read device row counts "
                    "under context parallelism. Running the model eagerly.",
                    type(self).__name__,
                )
        apply_deepseek_v4_1_fsdp(self, **kwargs)

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        _supports_disable_expert_replication: ClassVar[bool] = True
        # Document CP needs the transformed config and input sharding installed by
        # configure_context_parallel; reject an untransformed model before training.
        _is_document_cp_config: ClassVar[bool] = False
        n_layers: int
        hc_mult: int = 4
        compress_ratios: tuple[int, ...]
        kv_source_layers: tuple[int, ...] = ()
        index_source_layers: tuple[int, ...] = ()
        candidate_source_layer: int = 20
        candidate_topk_blocks: int = 2048
        candidate_block_size: int = 8
        fp32_param_patterns: tuple[str, ...] = ()
        """Parameter name patterns retained in FP32 under FSDP mixed precision."""
        block_compile: ModelCompileConfig | None = None
        """Compile decoder blocks after activation remat and before FSDP."""

        def __post_init__(self) -> None:
            if len(self.compress_ratios) != self.n_layers or len(self.layers) != self.n_layers:
                raise ValueError(f"layers and compress_ratios must match n_layers ({self.n_layers})")

        def build_attention_flops_estimator(self) -> Callable[[torch.Tensor], int]:
            """Group attention and indexer costs by compression ratio and visible-key cap."""

            flops_per_pair: Counter[tuple[int, int | None]] = Counter()
            sparse_flops_per_pair = 0
            scores_need_grad = False
            # Attribute each Reuse layer's sparse attention and score-gradient
            # demand to the preceding Full or Reindex layer that selected its KV.
            for layer in reversed(self.layers):
                attention = layer.attention
                inner = attention.inner_attention
                attention_flops_per_pair = 12 * attention.n_heads * attention.head_dim
                flops_per_pair[1, inner.window_size] += attention_flops_per_pair
                ratio = attention.compress_ratio
                if ratio == 0:
                    continue

                sparse_flops_per_pair += attention_flops_per_pair
                scores_need_grad |= inner.aux_loss is not None
                indexer = attention.indexer
                if indexer.mode is IndexerMode.REUSE:
                    continue

                # Count the configured logical candidate pool, including for
                # backends that score a wider prefix before applying the mask.
                inner_indexer = indexer.inner_indexer
                candidate_limit = None
                topk = indexer.index_topk
                if indexer.mode is IndexerMode.REINDEX and inner_indexer.candidate_topk_blocks > 0:
                    candidate_limit = inner_indexer.candidate_topk_blocks * inner_indexer.candidate_block_size
                    topk = min(topk, candidate_limit)

                flops_per_pair[ratio, topk] += sparse_flops_per_pair
                index_dim = indexer.num_index_heads * indexer.index_head_dim
                flops_per_pair[ratio, candidate_limit] += 2 * index_dim
                if scores_need_grad:
                    flops_per_pair[ratio, topk] += 4 * index_dim
                sparse_flops_per_pair = 0
                scores_need_grad = False

            def estimate(positions: torch.Tensor) -> int:
                num_keys = positions + 1
                flops = 0
                for (ratio, limit), cost in flops_per_pair.items():
                    visible = num_keys if ratio == 1 else num_keys // ratio
                    if limit is not None:
                        visible = visible.clamp(max=limit)
                    flops += cost * int(visible.sum())
                return flops

            return estimate

        def get_nparams_and_flops(self, model: nn.Module, seq_len: int) -> tuple[int, int]:
            """Estimate V4.1 model FLOPs per token using TorchTitan's MFU convention.

            Engram table weights are sparse lookup storage and do not belong in the
            dense ``6P`` term. Hierarchical Reindex is charged for logical candidate
            work rather than eager-reference overcompute.
            """
            from torchtitan.models.common.flops import get_nparams_and_active_nparams

            deepseek_v4_1_model = cast("DeepSeekV41Model", model)
            excluded = []
            for layer in deepseek_v4_1_model.layers.values():
                engram = cast("DeepSeekV41TransformerBlock", layer).engram
                if engram is not None:
                    excluded.append(engram.table)
            excluded.extend(getattr(deepseek_v4_1_model, name, None) for name in ("vision_encoder", "aligner"))
            nparams, active_nparams = get_nparams_and_active_nparams(
                deepseek_v4_1_model, modules_excluded_from_active_params=excluded
            )
            attention_flops = self.build_attention_flops_estimator()
            num_flops_per_token = 6 * active_nparams + attention_flops(torch.arange(seq_len, device="cpu")) // seq_len
            return nparams, num_flops_per_token

    def __init__(self, config: Config):
        super().__init__(config)
        cfg = config
        self.hc_mult = cfg.hc_mult
        self.compress_ratios = tuple(cfg.compress_ratios)
        self.engram_history_size = max(
            (max(layer.engram.table.ngram_orders) - 1 for layer in cfg.layers if layer.engram is not None),
            default=0,
        )

        # A Reuse objective trains the last selection. Reindex selections train the
        # keys from the last Full layer. Resolve those consumers before FSDP wraps
        # blocks, so unused outputs cannot materialize zero parameter gradients.
        scores_need_grad = keys_need_grad = False
        for layer in reversed(tuple(self.layers.values())):
            attention = cast("Attention", layer.attention)
            indexer = getattr(attention, "indexer", None)
            if indexer is None:
                continue
            scores_need_grad |= attention.compress_ratio > 0 and attention.inner_attention.aux_loss is not None
            if indexer.mode is not IndexerMode.REUSE:
                indexer.scores_need_grad = scores_need_grad
                keys_need_grad |= scores_need_grad
                scores_need_grad = False
            if indexer.mode is IndexerMode.FULL:
                indexer.keys_need_grad = keys_need_grad
                keys_need_grad = False

    def _embedded_inputs(
        self,
        tokens: torch.Tensor,
        *,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the input embedding stream of one forward.

        The text stack takes a caller-supplied stream or embeds the tokens itself.  The
        multimodal stack keeps this contract and derives the modality mask in its own
        override, because the mask is an input to the stack rather than part of the
        embedding stream.
        """
        tok_embeddings = self.tok_embeddings
        if input_embeds is not None:
            return input_embeds
        if tok_embeddings is None:
            return tokens
        return tok_embeddings(tokens)

    def forward(  # pyrefly: ignore [bad-override]
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        *,
        attention_metadata: AttentionMetadataMap,
        input_embeds: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        engram_token_history: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        """V4.1 forward with Single-Pass mHC on a folded token stream.

        Embeddings are ``[T, D]``; each block carries residual branches
        ``[T, hc, D]`` and input-mixing coefficients ``[T, hc]``.

        The cross-layer attention state is threaded through the stack as ordinary local
        variables: an attention source layer returns the tensors it produced, and every
        other layer returns what it was handed.  ``image_mask`` is the stack's only
        modality input: it is ``None`` on the text stack, which never has one, and the
        multimodal stack hands it the mask it derives from ``special_tokens``.

        ``attention_metadata`` is the seam's per-layer map -- one entry per distinct
        attention-backend key, built once per microbatch -- and every layer reads the entry
        its own backend named.
        """
        hidden = self._embedded_inputs(tokens, input_embeds=input_embeds)
        input_ids = tokens.detach().long()
        hidden = hidden.unsqueeze(1).repeat(1, self.hc_mult, 1)

        pre_mix = HcPre.identity_pre_mix(hidden, self.hc_mult)
        cmp_k: torch.Tensor | None = None
        idx_k: torch.Tensor | None = None
        topk_indices: torch.Tensor | None = None
        topk_scores: torch.Tensor | None = None
        candidates: torch.Tensor | None = None
        for layer in self.layers.values():
            (
                hidden,
                pre_mix,
                cmp_k,
                idx_k,
                topk_indices,
                topk_scores,
                candidates,
            ) = layer(
                hidden,
                input_ids,
                _layer_attention_metadata(attention_metadata, layer),
                positions,
                pre_mix=pre_mix,
                cmp_k=cmp_k,
                idx_k=idx_k,
                topk_indices=topk_indices,
                topk_scores=topk_scores,
                candidates=candidates,
                image_mask=image_mask,
                engram_token_history=engram_token_history,
                padding_mask=padding_mask,
                aux_loss_denominator=None if aux_loss_denominators is None else aux_loss_denominators[0],
            )
            if layer._remat_encode_optional_outputs:
                cmp_k, idx_k, topk_indices, topk_scores, candidates = (
                    None if value.ndim == 0 and value.dtype == torch.bool else value
                    for value in (cmp_k, idx_k, topk_indices, topk_scores, candidates)
                )

        # The stack has no learned output head: it collapses with the last block's
        # attention-input coefficients.
        main_hidden = _final_collapse(hidden, pre_mix)
        main_hidden = self.norm(main_hidden) if self.norm is not None else main_hidden

        if self._skip_lm_head or self.lm_head is None:
            return main_hidden
        return self.lm_head(main_hidden)


class DeepSeekV41MultimodalModel(DeepSeekV41Model, MultimodalModel):
    """DeepSeek-V4.1 text backbone plus the canonical TorchTitan vision path."""

    multimodal_encoder_fqns = ("vision_encoder", "aligner")
    IMAGE_SPECIAL_TOKEN_FIELDS = ("vision_start", "vision_end", "image_newline")

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV41Model.Config):
        vision_encoder: DeepSeekVisionEncoder.Config
        aligner: DeepSeekVisionAligner.Config
        image_special_embeddings: Embedding.Config

    def __init__(self, config: Config):
        super().__init__(config)
        self.vision_encoder = config.vision_encoder.build()
        self.aligner = config.aligner.build()
        self.image_special_embeddings = config.image_special_embeddings.build()

    def parallelize(self, **kwargs):
        """Apply activation remat to the decoder and vision tower.

        Canonical ``MultimodalModel.parallelize`` calls ``activation_remat.apply``
        on every encoder. That helper names every block ``layers.N`` and its
        inner regions ``layers.N::...``; with the decoder and vision tower in
        one forward those names collide. Qualify the vision regions with the
        encoder FQN. The aligner is a single small block and is left unrematted
        because its region would collide with the immediately preceding vision
        tower in the same forward.
        """
        from torchtitan.distributed.local_compile import apply_local_compile

        self._validate_parallelize_kwargs(**kwargs)
        apply_local_compile(kwargs["local_compile_regions"])
        parallelism_context = kwargs["parallelism_context"]
        with parallelism_context.activate_spmd():
            self._parallelize(parallelism_context)
            activation_remat = kwargs["activation_remat"]
            if activation_remat is not None:
                activation_remat.apply(self)
                for encoder_fqn in self.multimodal_encoder_fqns:
                    # The aligner is a single two-linear block. Its region runs
                    # immediately after the vision tower in the same forward and
                    # is not worth the torch_remat region-name interaction there;
                    # keep FSDP on it, but skip its activation remat.
                    if encoder_fqn == "aligner":
                        continue
                    encoder = getattr(self, encoder_fqn, None)
                    if encoder is not None:
                        _apply_encoder_activation_remat(encoder, activation_remat, prefix=encoder_fqn)
            self._apply_fsdp(
                parallelism_context=parallelism_context,
                training=kwargs["training"],
                parallelism=kwargs["parallelism"],
            )
        return self

    def preprocess_inputs(
        self,
        input_dict,
        *,
        parallelism_context,
        parallelism,
        max_num_documents=None,
        max_context_length=None,
        global_routing_token_counts=None,
        **kwargs,
    ):
        from torchtitan.distributed.spmd_types import annotate_input_spmd_types
        from torchtitan.models.common.aux_loss import AuxLoss
        from torchtitan.models.common.decoder_sharding import token_id_placement

        del kwargs
        loss_kwargs = input_dict.pop("loss_kwargs", {})
        padding_mask = input_dict.get("padding_mask")
        positions = input_dict.get("positions")
        if positions is not None:
            input_dict["attention_metadata"] = self._get_attention_metadata(
                positions=positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
                max_context_length=max_context_length,
            )
        if "mrope_positions" in input_dict:
            raise ValueError("DeepSeek-V4.1-Flash uses ordinary 1D positions, not M-RoPE")

        if parallelism_context.cp_enabled and self.tok_embeddings is not None:
            special_tokens = input_dict.get("special_tokens")
            if input_dict.get("pixel_values") is not None:
                if special_tokens is None or "image_id" not in special_tokens:
                    raise ValueError("pixel_values require special_tokens with an 'image_id' entry.")
                input_dict["image_vision_bank_indices_T"] = build_vision_bank_indices(
                    input_dict["input"],
                    placeholder_id=special_tokens["image_id"],
                )

        input_shardings = {
            **decoder_input_sharding(),
            **multimodal_input_sharding(),
        }
        if "image_vision_bank_indices_T" in input_dict:
            input_shardings["image_vision_bank_indices_T"] = token_id_placement()
        assert positions is not None, "DeepSeek-V4.1-Flash needs positions"
        input_shardings.update(dict.fromkeys(loss_kwargs, input_shardings["labels"]))
        input_dict.update(loss_kwargs)
        if parallelism_context.cp_enabled:
            input_dict = self._cp_shard(
                input_dict,
                input_shardings=input_shardings,
                parallelism_context=parallelism_context,
                parallelism=parallelism,
            )
        input_dict = annotate_input_spmd_types(parallelism_context, input_dict, input_shardings)
        loss_kwargs = {name: input_dict.pop(name) for name in loss_kwargs}
        inputs = input_dict.pop("input")
        labels = input_dict.pop("labels")
        if next(self.config.traverse(AuxLoss.Config), None) is not None:
            input_dict["aux_loss_denominators"] = global_routing_token_counts
        return inputs, labels, input_dict, loss_kwargs

    def _embed_special_tokens(self, tokens, special_tokens):
        """Embed tokens without looking up any special-token id."""
        if self.tok_embeddings is None:
            return tokens
        if self.image_special_embeddings is None or special_tokens is None:
            return self.tok_embeddings(tokens)
        table_indices = torch.full_like(tokens, -1)
        for index, field in enumerate(self.IMAGE_SPECIAL_TOKEN_FIELDS):
            token_id = special_tokens.get(f"{field}_id")
            if token_id is None:
                raise ValueError(f"special_tokens is missing an entry for {field}_id")
            table_indices = torch.where(tokens == token_id, index, table_indices)
        mask = table_indices >= 0
        # Appended special ids (image/pad/...) may exceed tok_embeddings' size.
        lookup_mask = mask
        for token_id in special_tokens.values():
            lookup_mask = lookup_mask | (tokens == token_id)
        inputs_embeds = self.tok_embeddings(tokens.masked_fill(lookup_mask, 0))
        special_embeds = self.image_special_embeddings(table_indices.clamp(min=0))
        return torch.where(mask.unsqueeze(-1), special_embeds, inputs_embeds)

    def _text_backbone_tokens(self, tokens, padding_mask, special_tokens):
        """Tokens as the text backbone sees them: padding and special ids masked to 0."""
        text_tokens = tokens if padding_mask is None else tokens.masked_fill(padding_mask, 0)
        if special_tokens is not None:
            for token_id in special_tokens.values():
                text_tokens = text_tokens.masked_fill(text_tokens == token_id, 0)
        return text_tokens

    def _image_mask_from_tokens(self, tokens, special_tokens):
        if special_tokens is None:
            return None
        ids = [special_tokens["image_id"]]
        ids += [special_tokens[f"{field}_id"] for field in self.IMAGE_SPECIAL_TOKEN_FIELDS]
        return torch.isin(tokens, torch.tensor(ids, device=tokens.device, dtype=torch.long))

    def _prepare_multimodal_embeds(
        self,
        tokens,
        *,
        pixel_values,
        grid_thw,
        special_tokens,
        image_vision_bank_indices_T,
        vision_positions=None,
        image_patch_indices=None,
    ):
        inputs_embeds = self._embed_special_tokens(tokens, special_tokens)
        if self.vision_encoder is None:
            return inputs_embeds
        image_is_dummy = pixel_values is None or grid_thw is None
        if image_is_dummy:
            grid_size = self.aligner.downsample_ratio
            pixel_values, grid_thw = build_dummy_vision_inputs(
                patch_dim=self.vision_encoder.patch_embed.in_features,
                grid_thw=(1, grid_size, grid_size),
                device=inputs_embeds.device,
            )
        vision_embeds = self.vision_encoder(pixel_values, grid_thw=grid_thw, positions=vision_positions)
        vision_embeds = self.aligner(vision_embeds, grid_thw=grid_thw, patch_indices=image_patch_indices)
        if image_is_dummy:
            inputs_embeds = add_zero_vision_dependency(inputs_embeds, vision_embeds)
            if self.image_special_embeddings is not None:
                # The marker table also needs a zero gradient on ranks without
                # images, otherwise FSDP ranks would have different autograd
                # graphs for the same module.
                inputs_embeds = inputs_embeds + 0.0 * self.image_special_embeddings.weight.sum().to(inputs_embeds.dtype)
            return inputs_embeds
        if special_tokens is None:
            raise ValueError("special_tokens is required for image inputs")
        if image_vision_bank_indices_T is None:
            image_vision_bank_indices_T = build_vision_bank_indices(
                tokens,
                placeholder_id=special_tokens["image_id"],
            )
            num_placeholders = int((image_vision_bank_indices_T >= 0).sum())
            if num_placeholders != vision_embeds.shape[0]:
                raise ValueError(
                    "multimodal misalignment: token sequence has "
                    f"{num_placeholders} image placeholders but the aligner "
                    f"produced {vision_embeds.shape[0]} image embeddings"
                )
        return gather_vision_embeds(
            inputs_embeds,
            vision_bank_VD=vision_embeds,
            vision_bank_indices_T=image_vision_bank_indices_T,
        )

    def forward(  # pyrefly: ignore [bad-override]
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        *,
        attention_metadata: AttentionMetadataMap,
        pixel_values: torch.Tensor | None = None,
        grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        grid_thw_videos: torch.Tensor | None = None,
        special_tokens: dict[str, int] | None = None,
        image_vision_bank_indices_T: torch.Tensor | None = None,
        vision_positions: torch.Tensor | None = None,
        image_patch_indices: torch.Tensor | None = None,
        input_embeds: torch.Tensor | None = None,
        engram_token_history: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        if pixel_values_videos is not None or grid_thw_videos is not None:
            raise NotImplementedError("DeepSeek-V4.1-Flash vision path is image-only")
        if input_embeds is not None:
            raise ValueError("DeepSeek-V4.1 multimodal forward builds input_embeds itself")
        from torchtitan.distributed.spmd_types import spmd_local_context

        with spmd_local_context("dp"):
            embeds = self._prepare_multimodal_embeds(
                tokens,
                pixel_values=pixel_values,
                grid_thw=grid_thw,
                special_tokens=special_tokens,
                image_vision_bank_indices_T=image_vision_bank_indices_T,
                vision_positions=vision_positions,
                image_patch_indices=image_patch_indices,
            )
        image_mask = self._image_mask_from_tokens(tokens, special_tokens)
        # The text backbone (notably Engram) indexes a vocabulary-sized token map.
        text_tokens = self._text_backbone_tokens(tokens, padding_mask, special_tokens)
        return super().forward(
            text_tokens,
            positions,
            attention_metadata=attention_metadata,
            input_embeds=embeds,
            image_mask=image_mask,
            engram_token_history=engram_token_history,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )


class _GraphTrainerDeepSeekV41Model(GraphTrainerModel):
    def named_buffers(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True):
        # Sparse optimizer accumulation stays registered for SDC, but is not
        # a graph input: None becomes a sparse tensor after the first backward.
        # Skip the entry before reading its value so GraphTrainer microbatches
        # never trigger lazy COO materialization on HostEngramTable.
        def _module_buffers(module: torch.nn.Module):
            if isinstance(module, HostEngramTable):
                return ((key, module._buffers[key]) for key in module._buffers if key != "_pending_sparse_grad")
            return module._buffers.items()

        return self._named_members(  # pyrefly: ignore [missing-attribute]
            _module_buffers,
            prefix=prefix,
            recurse=recurse,
            remove_duplicate=remove_duplicate,
        )

    def parallelize(self, **kwargs):
        from .parallelize import parallelize_graph_trainer_deepseek_v4_1

        with kwargs["parallelism_context"].activate_spmd():
            return parallelize_graph_trainer_deepseek_v4_1(self, **kwargs)


class GraphTrainerDeepSeekV41Model(_GraphTrainerDeepSeekV41Model, DeepSeekV41Model):
    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV41Model.Config):
        _supports_disable_expert_replication: ClassVar[bool] = False
        _supports_document_cp_overlap: ClassVar[bool] = True


class GraphTrainerDeepSeekV41MultimodalModel(_GraphTrainerDeepSeekV41Model, DeepSeekV41MultimodalModel):
    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV41MultimodalModel.Config):
        _supports_disable_expert_replication: ClassVar[bool] = False

    def __init__(self, config: Config):
        super().__init__(config)
        # Vision and aligner Linears are built outside the GraphTrainer config traversal.
        for encoder_fqn in self.multimodal_encoder_fqns:
            for module in getattr(self, encoder_fqn).modules():
                if isinstance(module, Linear):
                    module.inplace_wgrad_accum = False
        for layer in self.layers.values():
            router = cast("DeepSeekV41TransformerBlock", layer).feed_forward.router
            bias = getattr(router, "bias_vl", None)
            if bias is not None:
                # The bias only affects discrete expert selection, so eager
                # never computes a gradient for it either.
                bias.requires_grad_(False)

    def preprocess_inputs(self, input_dict, *, parallelism_context, **kwargs):
        from torch._dynamo.decorators import mark_unbacked
        from torchtitan.distributed.spmd_types import annotate_input_spmd_types
        from torchtitan.models.common.decoder_sharding import token_id_placement

        from .vision.vision_encoder import MAX_SINGLE_IMAGE_PATCHES, image_patch_indices

        batch = super().preprocess_inputs(input_dict, parallelism_context=parallelism_context, **kwargs)
        inputs, _, model_kwargs, _ = batch
        patches, grid = model_kwargs.get("pixel_values"), model_kwargs.get("grid_thw")
        if patches is None or patches.ndim != 2 or grid is None or grid.shape != (1, 3):
            raise ValueError("DeepSeek V4.1 GraphTrainer requires one image per microbatch")
        if grid.dtype not in (torch.int32, torch.int64):
            raise ValueError("Image grid dimensions must be integers")
        grids = grid.tolist()
        t, h, w = grids[0]
        if t != 1 or h <= 0 or w <= 0 or h * w != patches.shape[0]:
            raise ValueError("Expected a single frame with height * width patches")
        if patches.shape[0] > MAX_SINGLE_IMAGE_PATCHES:
            raise ValueError(f"Single-image dense SDPA supports at most {MAX_SINGLE_IMAGE_PATCHES} patches")
        indices = image_patch_indices(h, w, self.aligner.downsample_ratio, patches.device)
        bank = build_vision_bank_indices(inputs, placeholder_id=model_kwargs["special_tokens"]["image_id"])
        if int((bank >= 0).sum()) != indices.shape[0]:
            raise ValueError("Image placeholder count does not match the aligner output")
        positions = self.vision_encoder.build_positions(grids, patches.device)
        layout = multimodal_input_sharding()["pixel_values"]
        visual = {"image_vision_bank_indices_T": bank, "image_patch_indices": indices, "vision_positions": positions}
        placements = dict.fromkeys(visual, layout)
        placements["image_vision_bank_indices_T"] = token_id_placement()
        model_kwargs.update(annotate_input_spmd_types(parallelism_context, visual, placements))
        for tensor in (patches, indices, positions):
            mark_unbacked(tensor, 0, min=1)
        return batch
