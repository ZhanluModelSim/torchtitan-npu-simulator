# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Override: run DeepSeek-V3.2 sparse attention with fused AscendC kernels.

The TND metadata the fused kernels take and the fused attention core live
together here: both belong to the same backend, so the backend's config builds
the metadata (upstream #4897) and its forward consumes it.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate

import spmd_types as spmd
import torch
import torch_npu
from torchtitan.models.common.attention import VarlenMetadata
from torchtitan.protocols.module import Module

from torchtitan_npu.models.deepseek_v3_2.model import (
    SparseIndexerLoss,
    build_reference_varlen_metadata,
)
from torchtitan_npu.patches.torchtitan.models.common.attention_metadata import cp_shard_context
from torchtitan_npu.patches.torchtitan.models.common.aux_loss import AuxLoss


@spmd.register_autograd_function
class _AscSparseIndexerLossFunc(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx,
        q_nope_TNH,
        k_nope_T1H,
        idx_q_TNH,
        idx_k_T1H,
        idx_w_TN,
        sparse_indices,
        softmax_max,
        softmax_sum,
        scale_value,
        q_rope_TNH,
        k_rope_T1H,
        actual_seq_qlen,
        actual_seq_klen,
        acc_buffer,
    ):
        ctx.save_for_backward(
            q_nope_TNH,
            k_nope_T1H,
            idx_q_TNH,
            idx_k_T1H,
            idx_w_TN,
            sparse_indices,
            softmax_max,
            softmax_sum,
            q_rope_TNH,
            k_rope_T1H,
        )
        ctx.scale_value = scale_value
        ctx.actual_seq_qlen = actual_seq_qlen
        ctx.actual_seq_klen = actual_seq_klen
        ctx.acc_buffer = acc_buffer
        return torch.zeros((), device=q_nope_TNH.device, dtype=torch.float32)

    @staticmethod
    def typecheck_forward(
        q_nope_TNH,
        k_nope_T1H,
        idx_q_TNH,
        idx_k_T1H,
        idx_w_TN,
        sparse_indices,
        softmax_max,
        softmax_sum,
        scale_value,
        q_rope_TNH,
        k_rope_T1H,
        actual_seq_qlen,
        actual_seq_klen,
        acc_buffer,
    ):
        return _AscSparseIndexerLossFunc.apply(
            q_nope_TNH,
            k_nope_T1H,
            idx_q_TNH,
            idx_k_T1H,
            idx_w_TN,
            sparse_indices,
            softmax_max,
            softmax_sum,
            scale_value,
            q_rope_TNH,
            k_rope_T1H,
            actual_seq_qlen,
            actual_seq_klen,
            acc_buffer,
        )

    @staticmethod
    def backward(ctx, grad_scale):  # pyrefly: ignore [bad-override]
        (
            q_nope_TNH,
            k_nope_T1H,
            idx_q_TNH,
            idx_k_T1H,
            idx_w_TN,
            sparse_indices,
            softmax_max,
            softmax_sum,
            q_rope_TNH,
            k_rope_T1H,
        ) = ctx.saved_tensors

        d_q_idx, d_k_idx, d_w, loss = torch_npu.npu_sparse_lightning_indexer_grad_kl_loss(
            q_nope_TNH,
            k_nope_T1H,
            idx_q_TNH,
            idx_k_T1H,
            idx_w_TN,
            sparse_indices,
            softmax_max,
            softmax_sum,
            scale_value=ctx.scale_value,
            query_rope=q_rope_TNH,
            key_rope=k_rope_T1H,
            actual_seq_qlen=ctx.actual_seq_qlen,
            actual_seq_klen=ctx.actual_seq_klen,
            layout="TND",
            sparse_mode=3,
        )

        # ``grad_scale`` arrives from ``AuxLoss.inject`` and already carries
        # ``coeff / global_valid_tokens`` -- one factor for the coefficient and one
        # for the step's token count, the denominator the main loss uses.
        d_q_idx = d_q_idx * grad_scale
        d_k_idx = d_k_idx * grad_scale
        d_w = d_w * grad_scale

        # The kernel answers with the summed KL only on the backward, so the metric
        # is accumulated here; ``inject``'s forward accumulation adds the zero
        # placeholder it was handed.
        denominator = AuxLoss._step_denominator
        assert denominator is not None, "AuxLoss.set_step_denominator() must be called"
        ctx.acc_buffer.add_(loss.squeeze() / denominator)

        return (
            None,
            None,
            d_q_idx,
            d_k_idx,
            d_w,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class AscSparseIndexerLoss(SparseIndexerLoss):
    @dataclass(kw_only=True, slots=True)
    class Config(SparseIndexerLoss.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__(config)

    def forward(  # pyrefly: ignore [bad-override, bad-param-name-override]
        self,
        q_nope_TNH,
        k_nope_T1H,
        idx_q_TNH,
        idx_k_T1H,
        idx_w_TN,
        sparse_indices,
        softmax_max,
        softmax_sum,
        scale,
        q_rope_TNH,
        k_rope_T1H,
        actual_seq_qlen,
        actual_seq_klen,
        *,
        carrier,
    ):
        dummy = _AscSparseIndexerLossFunc.apply(
            q_nope_TNH,
            k_nope_T1H,
            idx_q_TNH,
            idx_k_T1H,
            idx_w_TN,
            sparse_indices,
            softmax_max,
            softmax_sum,
            scale,
            q_rope_TNH,
            k_rope_T1H,
            actual_seq_qlen,
            actual_seq_klen,
            self.instance_acc,
        )
        # ``AuxLoss`` owns the per-step normalization: the summed KL goes in raw,
        # and the coefficient and the global valid-token count are applied inside.
        return self.inject(dummy, carrier=carrier)


class AscSparseInnerAttention(Module):
    """Sparse attention using AscendC fused ops (MLA-absorb mode)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        index_topk: int
        indexer_loss: AscSparseIndexerLoss.Config | None

        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> AscVarlenMetadata:
            """The TND metadata this backend consumes (upstream #4897).

            The packed layout comes from the reference core's builder -- the
            fused path reads the same documents -- and the host length lists the
            TND kernels take are read here: once per microbatch for every layer
            of this geometry, instead of once per layer.
            """
            del padding_mask, max_num_documents, max_context_length
            return AscVarlenMetadata.from_varlen(
                build_reference_varlen_metadata(positions), batch_size=positions.size(0), seq_len=positions.size(1)
            )

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.index_topk = config.index_topk
        self.indexer_loss = AscSparseIndexerLoss(config.indexer_loss) if config.indexer_loss is not None else None

    def forward(  # pyrefly: ignore [bad-param-name-override]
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
    ) -> torch.Tensor:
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
        )[0]

    def _forward_sparse(
        self,
        q_nope_BLNH: torch.Tensor,
        k_nope_BL1H: torch.Tensor,
        q_rope_BLNH: torch.Tensor,
        k_rope_BL1H: torch.Tensor,
        idx_q_BLNH: torch.Tensor | None,
        idx_k_BL1H: torch.Tensor | None,
        idx_w_BLN: torch.Tensor | None,
        *,
        attention_masks: AscVarlenMetadata,
        scale: float,
        sparse_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L_q, N, _ = q_nope_BLNH.shape
        T_q = B * L_q

        q_nope_TNH = q_nope_BLNH.reshape(T_q, N, -1)
        q_rope_TNH = q_rope_BLNH.reshape(T_q, N, -1)
        k_nope_T1H = attention_masks.pack_kv(k_nope_BL1H)
        k_rope_T1H = attention_masks.pack_kv(k_rope_BL1H)

        varlen_meta = attention_masks.varlen_meta
        cu_seq_q_1 = varlen_meta.cu_seq_q[1:]
        cu_seq_k_1 = varlen_meta.cu_seq_k[1:]

        indexer_inputs = None
        if sparse_indices is None:
            assert idx_q_BLNH is not None and idx_k_BL1H is not None and idx_w_BLN is not None
            N2 = idx_q_BLNH.size(2)
            indexer_inputs = (
                idx_q_BLNH.reshape(T_q, N2, -1),
                attention_masks.pack_kv(idx_k_BL1H).unsqueeze(1),
                idx_w_BLN.reshape(T_q, N2),
            )
            sparse_indices, _ = torch_npu.npu_lightning_indexer(
                *indexer_inputs,
                actual_seq_lengths_query=cu_seq_q_1,
                actual_seq_lengths_key=cu_seq_k_1,
                layout_query="TND",
                layout_key="TND",
                sparse_count=self.index_topk,
                sparse_mode=3,
                return_value=False,
            )

        output_TNH, softmax_max, softmax_sum = torch_npu.npu_sparse_flash_attention(
            q_nope_TNH,
            k_nope_T1H,
            k_nope_T1H,
            sparse_indices,
            scale,
            actual_seq_lengths_query=cu_seq_q_1,
            actual_seq_lengths_kv=cu_seq_k_1,
            query_rope=q_rope_TNH,
            key_rope=k_rope_T1H,
            layout_query="TND",
            layout_kv="TND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=True,
        )

        if self.training and indexer_inputs is not None and self.indexer_loss is not None:
            output_TNH = self.indexer_loss(
                q_nope_TNH,
                k_nope_T1H,
                *indexer_inputs,
                sparse_indices,
                softmax_max,
                softmax_sum,
                scale,
                q_rope_TNH,
                k_rope_T1H,
                attention_masks.actual_seq_qlen,
                attention_masks.actual_seq_klen,
                carrier=output_TNH,
            )

        return output_TNH.reshape(B, L_q, N, -1), sparse_indices


# ---------------------------------------------------------------------------
# TND varlen metadata handler
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class AscVarlenMetadata:
    """Varlen metadata with the host offsets the TND kernels require.

    ``actual_seq_qlen``/``actual_seq_klen`` are the CANN ``actual_seq_lengths``
    form of the packed layout -- the cumulative end offsets, not per-segment
    lengths -- read off the device once per batch and kept next to the tensor
    they came from, so a rank's copy is re-read in one transfer.
    """

    varlen_meta: VarlenMetadata
    actual_seq_qlen: list[int]
    actual_seq_klen: list[int]
    batch_size: int
    seq_len: int
    kv_ranges: tuple[tuple[int, int], ...] | None = None

    @classmethod
    def from_varlen(cls, varlen_meta: VarlenMetadata, *, batch_size: int, seq_len: int) -> AscVarlenMetadata:
        """Read both host offset lists of a packed layout in one transfer."""
        cu_q, cu_k = varlen_meta.cu_seq_q, varlen_meta.cu_seq_k
        actual_seq_qlen, actual_seq_klen = torch.stack([cu_q[1:], cu_k[1:]]).cpu().tolist()
        return cls(
            varlen_meta=varlen_meta,
            actual_seq_qlen=actual_seq_qlen,
            actual_seq_klen=actual_seq_klen,
            batch_size=batch_size,
            seq_len=seq_len,
        )

    @staticmethod
    def prepare_cp_metadata(metadata: AscVarlenMetadata, *, permutation: torch.Tensor | None) -> AscVarlenMetadata:
        context = cp_shard_context()
        if context.load_balancer is not None or permutation is not None:
            raise ValueError("TND sparse context parallelism requires contiguous shards without a load balancer.")
        mesh = context.cp_mesh
        degree, rank = mesh.size(), mesh.get_local_rank()
        seq_len = metadata.seq_len
        if seq_len % degree:
            raise ValueError(f"DSA sequence length {seq_len} must be divisible by context parallel degree {degree}.")
        local_len = seq_len // degree
        start, end = rank * local_len, (rank + 1) * local_len
        documents = (0, *metadata.actual_seq_qlen)
        q_lengths: list[int] = []
        k_lengths: list[int] = []
        kv_ranges: list[tuple[int, int]] = []
        for row in range(metadata.batch_size):
            base = row * seq_len
            doc = bisect_right(documents, base + start) - 1
            kv_ranges.append((documents[doc] - base, end))
            # Each overlapping document's query interval is a suffix of its
            # retained key interval. End-aligned causal masking then exposes
            # exactly up to the query's original position in that document.
            while documents[doc] < base + end:
                left, right = documents[doc], min(documents[doc + 1], base + end)
                q_lengths.append(right - max(left, base + start))
                k_lengths.append(right - left)
                doc += 1

        q_offsets, k_offsets = list(accumulate(q_lengths)), list(accumulate(k_lengths))
        template = metadata.varlen_meta.cu_seq_q
        return AscVarlenMetadata(
            varlen_meta=VarlenMetadata(
                template.new_tensor([0, *q_offsets]),
                template.new_tensor([0, *k_offsets]),
                max(q_lengths),
                max(k_lengths),
                cu_seq_q_host=(0, *q_offsets),
            ),
            actual_seq_qlen=q_offsets,
            actual_seq_klen=k_offsets,
            batch_size=metadata.batch_size,
            seq_len=seq_len,
            kv_ranges=tuple(kv_ranges),
        )

    def pack_kv(self, source: torch.Tensor) -> torch.Tensor:
        """Pack the retained per-row prefixes after native CP gathers."""
        if self.kv_ranges is None:
            return source.flatten(0, 1)
        if source.shape[:2] != (self.batch_size, self.seq_len):
            raise ValueError("TND sparse context parallelism requires full sequence K/V before packing.")
        if self.batch_size == 1:
            left, right = self.kv_ranges[0]
            return source[0, left:right]
        return torch.cat([source[row, left:right] for row, (left, right) in enumerate(self.kv_ranges)], dim=0)
