# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Override: run DeepSeek-V4 DSA with fused AscendC TND kernels.

This module holds the AscendC backend: the AI_CPU metadata tier the fused path consumes
(``AscV4Metadata`` + the ``*_metadata`` fills, built by
``AscCompressedSparseInnerAttention.Config.build_attention_metadata``, upstream
#4897's seam) and the fused TND kernel (``AscCompressedSparseInnerAttention``).
The ``sparse_attn`` package ``__init__`` defines the registration, so the
override path stays ``override.deepseek_v4.sparse_attn.asc``.

The fused path only bridges the AscendC TND kernels' forward/backward with a
slim ``torch.autograd.Function``.  The indexer is the separate
``lightning_indexer.asc`` override: this bridge consumes its ``topk_indices``,
and SMLAG's backward emits the teacher on the indexer's ``topk_scores`` edge.
All AscendC AI_CPU metadata is precomputed at the backend's own metadata boundary and
carried in the registered ``AscV4Metadata``, so this module never builds or
caches metadata per layer; because they describe *frames*, the CP
transform rebuilds them for this rank (``prepare_cp_metadata``).  The CP path's
``S(1) -> R`` sharding gathers the KV streams to the whole row at the wrapper
boundary, and the frames' ``seqused`` limits each rank's view.  Every fused
kernel of arch22, however, anchors its mask at the *end* of the key frame it is
given (it reads no ``seqused`` there), so on that SoC the options state the reach
itself as the frame and the wrapper compacts both gathered rows onto it before the
kernel call -- the metadata's ``a3_workaround``, built once per microbatch beside the
AI_CPU metadata (``override/a3_workaround.py``).  The kernels therefore see the reach as
their key frame's end, while the picks and indices keep the model's
document-local numbering.  There is no container or ``_assemble_tnd`` step.

The kernel inputs follow the training autocast contract: q/k/v are bf16 and
the sink is fp32 — an eager-fp32 caller fails loudly at the kernel's dtype
check.
"""

from dataclasses import dataclass

import cann_ops_transformer  # noqa: F401  (registers the torch.ops below)
import torch

from torchtitan_npu.models.deepseek_v4.attention import CompressedSparseInnerAttention
from torchtitan_npu.models.deepseek_v4.indexer_loss import IndexerLoss
from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata, KernelFrame
from torchtitan_npu.override import _IS_A5
from torchtitan_npu.override.deepseek_v4.asc_metadata import AicpuGeometry, AscV4Metadata
from torchtitan_npu.patches.torchtitan.models.common.aux_loss import AuxLoss

_LAYOUT = "TND"
_ORI_MASK_MODE = 4
_CMP_MASK_MODE = 3


def kernel_options(
    *,
    q: KernelFrame,
    swa_k: KernelFrame,
    cmp_k: KernelFrame | None,
    ratio: int,
    window_size: int,
):
    """The options the SMLA/SMLAG kernels and their metadata builders share.

    ``swa_k`` / ``cmp_k`` are the frames the kernels are addressed with: the metadata's own, which on
    arch22 are the per-document reach this rank may read (``a3_workaround``).
    """
    has_cmp = cmp_k is not None
    return dict(
        cu_seqlens_q=q.cu_seqlens,
        cu_seqlens_ori_kv=swa_k.cu_seqlens,
        cu_seqlens_cmp_kv=None if cmp_k is None else cmp_k.cu_seqlens,
        seqused_q=q.seqused,
        seqused_ori_kv=swa_k.seqused,
        seqused_cmp_kv=None if cmp_k is None else cmp_k.seqused,
        cmp_residual_kv=None if cmp_k is None else cmp_k.residual,
        cmp_ratio=max(ratio, 1),
        ori_mask_mode=_ORI_MASK_MODE,
        cmp_mask_mode=0 if _IS_A5 and not has_cmp else _CMP_MASK_MODE,
        ori_win_left=window_size - 1,
        ori_win_right=0,
        layout_q=_LAYOUT,
        layout_kv=_LAYOUT,
    )


def kernel_aicpu_metadata(
    *,
    q: KernelFrame,
    swa_k: KernelFrame,
    cmp_k: KernelFrame | None,
    ratio: int,
    geometry: AicpuGeometry,
    has_indexer: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The SMLA/SMLAG AI_CPU metadata for these frames."""
    options = kernel_options(q=q, swa_k=swa_k, cmp_k=cmp_k, ratio=ratio, window_size=geometry.window_size)
    has_cmp_kv = cmp_k is not None
    geometry_kwargs = dict(
        ori_topk=0,
        # Only a geometry with an indexer selects compressed entries.  A ratio-128 HCA layer
        # addresses the whole causal prefix, and the kernel rejects a non-zero ``cmp_topk``
        # with a ratio above 4 (the error the A3 integration run surfaced).
        cmp_topk=geometry.index_topk if has_indexer else 0,
        has_ori_kv=True,
        has_cmp_kv=has_cmp_kv,
    )
    smla_metadata = torch.ops.cann_ops_transformer.sparse_flash_mla_metadata(
        geometry.num_heads,
        1,
        geometry.head_dim,
        ori_topk_length=None,
        cmp_topk_length=None,
        **options,
        **geometry_kwargs,
    )
    smla_grad_metadata = torch.ops.cann_ops_transformer.sparse_flash_mla_grad_metadata(
        geometry.num_heads,
        1,
        geometry.head_dim,
        **options,
        **geometry_kwargs,
    )
    return smla_metadata, smla_grad_metadata


def score_and_scale(aux_loss, masked_teacher, topk_scores, teacher, *, padding_mask: torch.Tensor | None = None):
    """Record the objective's value and scale the teacher the kernel differentiates.

    A fused port has no injection point: the marginal appears in the attention's backward and the
    indexer's kernel turns it into parameter gradients, so ``coeff`` over the step's token count is
    applied here, where the teacher is produced.  When ``padding_mask`` is provided, padded query
    rows are zeroed on both ``masked_teacher`` and ``teacher`` so they contribute neither logged KL
    nor SLIKG gradients.
    """
    denominator = AuxLoss._step_denominator
    if denominator is None:
        raise ValueError(
            "AuxLoss.set_step_denominator() must be called with the step's global valid-token "
            "count before the first forward."
        )
    if padding_mask is not None:
        pad = padding_mask.reshape(-1, *([1] * (masked_teacher.ndim - 1))).to(
            device=masked_teacher.device, dtype=torch.bool
        )
        masked_teacher = masked_teacher.masked_fill(pad, 0.0)
        teacher = teacher.masked_fill(pad, 0.0)
    with torch.no_grad():
        aux_loss.instance_acc.add_(aux_loss._logged_kl(masked_teacher, topk_scores) / denominator)
    return teacher * (aux_loss.coeff / denominator)


class _SparseMLA(torch.autograd.Function):
    """SMLA forward with SMLAG backward, in the TND layout of one packed row.

    ``cmp_k`` is the pooled container (a ratio above one, addressed by ``topk_indices``) or the
    full-resolution second stream (ratio one).  ``topk_scores`` arrives as the indexer's own
    scores at the selection and leaves as the teacher: SMLAG produces ``p`` in this backward and
    the loss scales it into that edge, which is the only thing the indexer's backward reads.
    """

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx,
        q,
        swa_k,
        cmp_k,
        topk_indices,
        sinks,
        attention_metadata,
        softmax_scale,
        ratio,
        window_size,
        topk_scores,
        aux_loss,
    ):
        if not isinstance(attention_metadata, AscV4Metadata):
            raise TypeError("the fused core needs AscV4Metadata")
        options = kernel_options(
            q=attention_metadata.q,
            swa_k=attention_metadata.swa_k,
            cmp_k=attention_metadata.cmp_k,
            ratio=ratio,
            window_size=window_size,
        )
        # The CP window has at least one key for every nonempty query chunk.
        torch._check(swa_k.size(0) > 0)
        output, lse = torch.ops.cann_ops_transformer.sparse_flash_mla(
            q,
            ori_kv=swa_k,
            cmp_kv=cmp_k,
            cmp_sparse_indices=topk_indices,
            ori_block_table=None,
            cmp_block_table=None,
            sinks=sinks,
            metadata=attention_metadata.aicpu_metadata.sparse_attn.fwd,
            softmax_scale=softmax_scale,
            return_softmax_lse=True,
            **options,
        )
        # Saved so the backward can score the objective: the teacher arrives there, not here.
        padding_mask = getattr(attention_metadata, "padding_mask", None)
        ctx.save_for_backward(q, swa_k, cmp_k, topk_indices, sinks, output, lse, topk_scores, padding_mask)
        ctx.softmax_scale, ctx.ratio, ctx.window_size = softmax_scale, ratio, window_size
        ctx.aux_loss = aux_loss
        # Not the same fact as ``aux_loss``: a forward may carry no carrier while the loss stays
        # configured, and a gradient cannot be returned for an input that was not in the graph.
        ctx.has_carrier = topk_scores is not None
        # A dataclass cannot go through ``save_for_backward``; it holds only the frames the graph
        # already keeps, and is released when this backward has run.
        ctx.attention_metadata = attention_metadata
        ctx.mark_non_differentiable(lse)
        return output, lse

    @staticmethod
    def backward(ctx, grad_output, grad_lse):  # pyrefly: ignore [bad-override]
        del grad_lse
        q, swa_k, cmp_k, topk_indices, sinks, output, lse, topk_scores, padding_mask = ctx.saved_tensors
        options = kernel_options(
            q=ctx.attention_metadata.q,
            swa_k=ctx.attention_metadata.swa_k,
            cmp_k=ctx.attention_metadata.cmp_k,
            ratio=ctx.ratio,
            window_size=ctx.window_size,
        )
        dq, dswa_k, dcmp_k, dsinks, _, teacher = torch.ops.cann_ops_transformer.sparse_flash_mla_grad(
            q,
            grad_output.contiguous(),
            output,
            lse,
            ori_kv=swa_k,
            cmp_kv=cmp_k,
            ori_sparse_indices=None,
            cmp_sparse_indices=topk_indices,
            sinks=sinks,
            metadata=ctx.attention_metadata.aicpu_metadata.sparse_attn.bwd,
            ori_topk_length=None,
            cmp_topk_length=None,
            softmax_scale=ctx.softmax_scale,
            **options,
        )
        if not ctx.has_carrier:
            # No teacher edge was threaded through the forward, so nothing to answer for it.
            return (
                dq,
                dswa_k,
                dcmp_k if cmp_k is not None else None,
                None,
                dsinks,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        # An unused slot holds tiling residue, not a probability: the indexer's kernel stops at the
        # first ``-1``, and the objective masks those slots for its own ``Z``.  ``p`` travels on.
        p_TK = teacher.masked_fill(topk_indices < 0, 0.0)
        scaled_teacher = score_and_scale(ctx.aux_loss, p_TK, topk_scores, teacher, padding_mask=padding_mask)
        # One gradient per forward input, in order.
        return (
            dq,
            dswa_k,
            dcmp_k if cmp_k is not None else None,
            None,
            dsinks,
            None,
            None,
            None,
            None,
            scaled_teacher,
            None,
        )


def _compact_key_rows(swa_k, cmp_k, metadata):
    """arch22 reads only this rank's reach, so both key streams are compacted onto it.

    The gathers are differentiable, so the kernels' gradients scatter back onto the gathered
    rows; on the rank whose reach is every document in full they are the identity.
    """
    if _IS_A5:
        return swa_k, cmp_k
    workaround = metadata.a3_workaround
    assert workaround is not None, "an arch22 metadata states the key workaround"
    if workaround.swa_k_gather is not None:
        swa_k = swa_k.index_select(0, workaround.swa_k_gather)
    if cmp_k is not None and workaround.cmp_k_gather is not None:
        cmp_k = cmp_k.index_select(0, workaround.cmp_k_gather)
    return swa_k, cmp_k


class AscSparseMLAMixin:
    """The kernel-facing half both stacks' fused cores share.

    The reference cores differ (V4's single indexer against V4.1's indexer modes and kv
    sources), so the ports share behaviour here rather than a base class: the row/TND
    translation, the arch22 compaction and the Function call.
    """

    training: bool
    softmax_scale: float
    compress_ratio: int
    window_size: int
    # ``None`` on a layer without the objective; the fused core only reads it.
    aux_loss: IndexerLoss | None

    def __init__(self, config) -> None:
        super().__init__(config)  # pyrefly: ignore [bad-argument-count]
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.index_num_heads = config.index_num_heads
        self.index_head_dim = config.index_head_dim

    def forward(  # pyrefly: ignore [bad-override]
        self,
        q,
        swa_k,
        attn_sink: torch.Tensor,
        attention_metadata,
        *,
        cmp_k=None,
        topk_indices=None,
        topk_scores=None,
    ) -> torch.Tensor:
        """One fixed query chunk against the keys the module boundary already gathered."""
        batch_size, seqlen = q.shape[0], q.shape[1]
        swa_k, cmp_k = _compact_key_rows(
            swa_k.flatten(0, 1),
            None if cmp_k is None else cmp_k.flatten(0, 1),
            attention_metadata,
        )
        swa_k = swa_k.unsqueeze(1).contiguous()
        if cmp_k is not None:
            cmp_k = cmp_k.unsqueeze(1).contiguous()
        indices = None if topk_indices is None else topk_indices.reshape(-1, 1, topk_indices.shape[-1])
        # Training-only by-product: its gradient is the indexer's only edge.
        aux_loss = self.aux_loss
        carrier = None
        if self.training and topk_scores is not None and aux_loss is not None:
            carrier = topk_scores.reshape(-1, 1, topk_scores.shape[-1])
        output, _lse = _SparseMLA.apply(
            q.flatten(0, 1),
            swa_k,
            cmp_k,
            indices,
            attn_sink.float(),
            attention_metadata,
            self.softmax_scale,
            self.compress_ratio,
            self.window_size,
            carrier,
            aux_loss,
        )
        return output.reshape(batch_size, seqlen, *output.shape[1:])


class AscCompressedSparseInnerAttention(AscSparseMLAMixin, CompressedSparseInnerAttention):
    """Run SMLA/SMLAG in a local TND layout, consuming the indexer's selection.

    The core reads this geometry's frames and calls the AscendC ops directly; the indexer is the
    separate ``lightning_indexer.asc`` override, which emits ``topk_indices`` and the student
    scores this core's backward writes the scaled teacher onto.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(CompressedSparseInnerAttention.Config):
        """The fused config: the reference core's fields plus the geometry its AI_CPU metadata need."""

        num_heads: int  # pyrefly: ignore [bad-override]
        head_dim: int
        """The main attention geometry the SMLA/SMLAG AI_CPU metadata are sized with."""

        index_num_heads: int
        index_head_dim: int
        """The indexer geometry its metadata and SLIKG backward are sized with."""

        aux_loss: IndexerLoss.Config | None = None  # pyrefly: ignore [bad-override]
        """The indexer objective this core's backward scores the teacher by."""

        @property
        def geometry(self) -> AicpuGeometry:
            """The numbers the AI_CPU operators are called with, read off this layer's config."""
            return AicpuGeometry(
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                window_size=self.window_size,
                index_topk=self.index_topk,
                index_num_heads=self.index_num_heads,
                index_head_dim=self.index_head_dim,
            )

        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> AscV4Metadata:
            """This backend's per-microbatch metadata (upstream #4897).

            The model-dir plain row plus the AI_CPU metadata tier: this geometry's four ``*_metadata``
            kernel outputs, computed here once per microbatch for every layer of the geometry.
            """
            del max_num_documents, max_context_length
            metadata = DeepSeekV4Metadata.from_positions(positions, self.compress_ratio, padding_mask=padding_mask)
            return AscV4Metadata.build_aicpu_metadata(metadata, geometry=self.geometry)

        def build_aclgraph_metadata(self, positions, *, document_capacity, padding_mask=None, **_kwargs):
            """Build this backend's AI_CPU metadata from ACLGraph's fixed frames."""
            from torchtitan_npu.models.deepseek_v4.aclgraph_metadata import build_v4_metadata

            metadata = build_v4_metadata(
                positions,
                self.compress_ratio,
                document_capacity=document_capacity,
                padding_mask=padding_mask,
            )
            if hasattr(self, "quant_mode"):
                from torchao_npu.quantized_modules.deepseek_v4.attention_metadata import QuantV4Metadata

                return QuantV4Metadata.build_aicpu_metadata(
                    metadata, geometry=self.geometry, quant_mode=self.quant_mode
                )
            return AscV4Metadata.build_aicpu_metadata(metadata, geometry=self.geometry)
