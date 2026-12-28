# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Document boundaries, kernel frames and batch-local CP routing; no communication."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Self

import torch
from torch.utils._pytree import SUPPORTED_NODES, register_dataclass

from torchtitan_npu.models.deepseek_v4.cp_layout import DocumentRanges


@dataclass(frozen=True, kw_only=True, slots=True)
class KernelFrame:
    """Boundaries and visible prefixes of one kernel operand."""

    cu_seqlens: torch.Tensor
    seqused: torch.Tensor
    residual: torch.Tensor | None = None


# Dynamo's maybe_mark_dynamic still applies 0/1 static specialization on dim-0 sizes.
# Biasing each per-peer size-carrier tensor by +2 keeps its shape >= 2 for every
# non-negative split count (including 0 and 1), while leaving the split size a backed
# SymInt (size(0) - _SPLIT_SIZE_BIAS) that inductor defines in backward.
_SPLIT_SIZE_BIAS = 2


def _split_size_carrier(count: int, *, device: torch.device) -> torch.Tensor:
    return torch.empty(count + _SPLIT_SIZE_BIAS, dtype=torch.uint8, device=device)


def _invert_permutation(perm: torch.Tensor) -> torch.Tensor:
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), device=perm.device, dtype=perm.dtype)
    return inv


def _xchg_metadata(token_locations, requested_tokens, *, rank, target_device: torch.device | None = None):
    """Route each consumer's requested global tokens from their physical owners.

    token_locations[token] = owner_rank * local_length + owner_local_index.
    Requests are unique and ordered; receives concatenate them in source-rank order.
    """
    local_length = token_locations.numel() // len(requested_tokens)
    owners = token_locations // local_length
    outgoing = [tokens[owners[tokens] == rank] for tokens in requested_tokens]
    wanted = requested_tokens[rank]
    incoming = [wanted[owners[wanted] == peer] for peer in range(len(requested_tokens))]
    device = token_locations.device if target_device is None else target_device
    # Biased per-peer carrier tensors: size(0) - _SPLIT_SIZE_BIAS is a backed split size
    # (never hitting Dynamo 0/1 specialization), so inductor emits its definition without
    # per-batch recompilation across CP peers.
    return (
        token_locations[torch.cat(outgoing)] % local_length,
        tuple(_split_size_carrier(tokens.numel(), device=device) for tokens in outgoing),
        tuple(_split_size_carrier(tokens.numel(), device=device) for tokens in incoming),
        torch.cat(incoming),
    )


@dataclass(frozen=True, kw_only=True, slots=True)
class FlattenMetadata:
    """Restore the compressor's contiguous global token interval."""

    send_per_peer: tuple[torch.Tensor, ...]
    recv_per_peer: tuple[torch.Tensor, ...]
    send_index: torch.Tensor | None
    recv_index: torch.Tensor

    @classmethod
    def build(cls, permutation, *, cp_size, cp_rank, token_locations=None, target_device=None):
        work_dev = permutation.device
        out_dev = work_dev if target_device is None else target_device
        if token_locations is None:
            token_locations = _invert_permutation(permutation.flatten())
        local_length = permutation.numel() // cp_size
        requested = list(torch.arange(permutation.numel(), device=work_dev).split(local_length))
        send_index, send_per_peer, recv_per_peer, received_tokens = _xchg_metadata(
            token_locations, requested, rank=cp_rank, target_device=out_dev
        )
        if torch.equal(send_index, torch.arange(local_length, device=work_dev)):
            send_index = None
        else:
            send_index = send_index.to(out_dev, non_blocking=True)
        recv_index = torch.argsort(received_tokens).to(out_dev, non_blocking=True)
        return cls(
            send_index=send_index,
            send_per_peer=send_per_peer,
            recv_per_peer=recv_per_peer,
            recv_index=recv_index,
        )

    def send_split_sizes(self) -> list[int]:
        return [t.size(0) - _SPLIT_SIZE_BIAS for t in self.send_per_peer]

    def recv_split_sizes(self) -> list[int]:
        return [t.size(0) - _SPLIT_SIZE_BIAS for t in self.recv_per_peer]


@dataclass(frozen=True, kw_only=True, slots=True)
class WindowMetadata:
    """Fetch missing window tokens; head/tail index [local keys, received keys]."""

    send_per_peer: tuple[torch.Tensor, ...]
    recv_per_peer: tuple[torch.Tensor, ...]
    send_index: torch.Tensor
    head_index: torch.Tensor
    tail_index: torch.Tensor | None

    @classmethod
    def build(
        cls,
        permutation,
        cu_seqlens,
        *,
        head: DocumentRanges,
        tail: DocumentRanges | None,
        window_size,
        cp_rank,
        token_locations=None,
        target_device=None,
    ):
        work_dev = permutation.device
        out_dev = work_dev if target_device is None else target_device
        cp_size = head.start.size(0)
        local_length = permutation.numel() // cp_size
        if token_locations is None:
            token_locations = _invert_permutation(permutation.flatten())
        owners_all = token_locations // local_length
        perm_2d = permutation.reshape(cp_size, local_length)
        head_window = head.window(cu_seqlens, window_size)
        head_prefix = DocumentRanges(head_window.start, head.start)
        tail_window, tail_prefix = None, None
        if tail is not None:
            tail_window = tail.window(cu_seqlens, window_size)
            tail_prefix = DocumentRanges(tail_window.start, tail.start)
        requested = []
        for peer in range(cp_size):
            if tail_prefix is None:
                # Per-document head prefixes are already strictly disjoint and ascending.
                tokens = head_prefix.token_ids(peer)
            else:
                h_tok = head_prefix.token_ids(peer)
                t_start = torch.maximum(tail_prefix.start[peer], head.start[peer])
                t_end = torch.maximum(t_start, tail_prefix.end[peer])
                t_tok = DocumentRanges(t_start.unsqueeze(0), t_end.unsqueeze(0)).token_ids(0)
                tokens = torch.cat((h_tok, t_tok))
                if tokens.numel() > 1:
                    tokens, _ = torch.sort(tokens)
            remote = tokens[owners_all[tokens] != peer]
            # Route two actual local keys (when available) through the collective as well.
            # Even a rank with no remote halo must participate when checkpointing replays it,
            # and keeping >= 2 elements avoids Dynamo 0/1 specialization on send_index/received.
            local_key = perm_2d[peer, : min(2, local_length)]
            requested.append(torch.cat((remote, local_key)))
        send_index, send_per_peer, recv_per_peer, received_tokens = _xchg_metadata(
            token_locations, requested, rank=cp_rank, target_device=out_dev
        )
        token_to_buffer = token_locations % local_length
        token_to_buffer[received_tokens] = torch.arange(received_tokens.numel(), device=work_dev) + local_length
        head_index = token_to_buffer[head_window.token_ids(cp_rank)].to(out_dev, non_blocking=True)
        tail_index = (
            None
            if tail_window is None
            else token_to_buffer[tail_window.token_ids(cp_rank)].to(out_dev, non_blocking=True)
        )
        return cls(
            send_index=send_index.to(out_dev, non_blocking=True),
            send_per_peer=send_per_peer,
            recv_per_peer=recv_per_peer,
            head_index=head_index,
            tail_index=tail_index,
        )

    def send_split_sizes(self) -> list[int]:
        return [t.size(0) - _SPLIT_SIZE_BIAS for t in self.send_per_peer]

    def recv_split_sizes(self) -> list[int]:
        return [t.size(0) - _SPLIT_SIZE_BIAS for t in self.recv_per_peer]


def compressor_boundaries(cu_seqlens: torch.Tensor, *, width: int, rank: int, ratio: int) -> torch.Tensor:
    """Document boundaries of the restored flat slab, including the ratio-4 predecessor block."""
    start = rank * width - (ratio if rank and ratio == 4 else 0)
    end = (rank + 1) * width
    inside = cu_seqlens[(cu_seqlens > start) & (cu_seqlens < end)] - start
    return torch.cat((inside.new_zeros(1), inside, inside.new_full((1,), end - start))).to(torch.int32)


def _is_identity_permutation_cpu(perm: torch.Tensor) -> bool:
    """Check on CPU whether a 1-D permutation tensor equals ``[0, 1, ..., N - 1]``."""
    if perm.device.type != "cpu" or perm.is_meta:
        return False
    n = perm.numel()
    if n == 0:
        return True
    if int(perm[0]) != 0 or int(perm[-1]) != n - 1:
        return False
    if n == 1:
        return True
    return torch.equal(perm, torch.arange(n, dtype=perm.dtype))


@dataclass(frozen=True, kw_only=True, slots=True)
class CPExchanges:
    cmp: FlattenMetadata
    swa: WindowMetadata
    compressor_cu_seqlens: torch.Tensor | None = None
    cmp_gather_to_flat: torch.Tensor | None = None
    local_position_k: torch.Tensor | None = None
    cmp_gather_is_identity: bool = False


for metadata_type in (KernelFrame, FlattenMetadata, WindowMetadata, CPExchanges):
    if metadata_type not in SUPPORTED_NODES:
        register_dataclass(metadata_type, serialized_type_name=f"{metadata_type.__module__}.{metadata_type.__name__}")


def _mark_exchange_split_sizes(xchg: CPExchanges) -> None:
    """Keep the all-to-all split sizes dynamic without unbacked annotations.

    ``mark_dynamic`` records an input range constraint that the varying split lengths
    violate on A3 (``ConstraintViolationError``), so use the weak marking Dynamo
    accepts for these dataclass leaves. Leaving the size backed still lets inductor
    emit the symbol definition, while no ``_dynamo_unbacked_indices`` keeps it out of
    the backward wrapper.
    """
    for plan in (xchg.cmp, xchg.swa):
        for tensor in (*plan.send_per_peer, *plan.recv_per_peer):
            torch._dynamo.maybe_mark_dynamic(tensor, 0)


@dataclass(kw_only=True, slots=True)
class DeepSeekV4Metadata:
    """Global document boundaries and per-operand frames; head/tail are fixed ZigZag entries."""

    ratio: int
    cu_seqlens: torch.Tensor  # Global, even when an operand uses a local window.
    q: KernelFrame
    swa_k: KernelFrame
    cmp_k: KernelFrame | None
    position_k: torch.Tensor  # Document-relative positions of the flat compressor input.
    xchg: CPExchanges | None = None
    head: DeepSeekV4Metadata | None = None
    tail: DeepSeekV4Metadata | None = None
    padding_mask: torch.Tensor | None = None

    @classmethod
    def from_positions(
        cls,
        positions: torch.Tensor,
        ratio: int,
        *,
        padding_mask: torch.Tensor | None = None,
    ) -> Self:
        if ratio < 0:
            raise ValueError(f"a compression ratio must not be negative, got {ratio}.")
        if positions.dim() != 2:
            raise ValueError(f"positions must be [B, S], got shape {tuple(positions.shape)}.")
        if padding_mask is not None:
            if padding_mask.shape != positions.shape:
                raise ValueError(
                    f"padding_mask must match positions {tuple(positions.shape)}, got {tuple(padding_mask.shape)}."
                )
            padding_mask = padding_mask.to(device=positions.device, dtype=torch.bool)
        from torchtitan_npu.patches.torchtitan.models.common.attention_metadata import (
            attention_metadata_build_context,
        )

        flat = positions.reshape(-1)
        compiling_or_meta = torch.compiler.is_compiling() or flat.is_meta
        build_ctx = None if compiling_or_meta else attention_metadata_build_context()
        cache_key = (
            (id(positions), positions.data_ptr(), tuple(positions.shape), positions.dtype, positions.device)
            if build_ctx is not None
            else None
        )
        cached = (
            build_ctx.doc_boundaries_cache.get(cache_key) if build_ctx is not None and cache_key is not None else None
        )
        if cached is not None and cached[0] is positions:
            _, cu_seq_q, lengths = cached
        else:
            use_cpu = not compiling_or_meta and build_ctx is not None and build_ctx.use_cpu_doc_boundaries
            if use_cpu:
                flat_cpu = flat.detach().to(device="cpu", dtype=torch.int64)
                if flat_cpu.numel() == 0:
                    cu_cpu = torch.zeros(1, dtype=torch.int32)
                else:
                    if flat_cpu.numel() > 1:
                        starts = torch.nonzero(flat_cpu[1:] != (flat_cpu[:-1] + 1)).reshape(-1) + 1
                        start_idx = torch.cat((flat_cpu.new_zeros(1), starts))
                    else:
                        start_idx = flat_cpu.new_zeros(1)
                    cu_vals = start_idx - flat_cpu[start_idx]
                    cu_cpu = torch.cat((cu_vals, flat_cpu.new_tensor([flat_cpu.numel()]))).to(torch.int32)
                cu_seq_q = cu_cpu.to(device=flat.device, non_blocking=True)
                lengths = torch.diff(cu_cpu).to(device=flat.device, dtype=torch.int32, non_blocking=True)
            else:
                rows = torch.arange(flat.numel(), device=flat.device, dtype=torch.int64)
                cu_seq_q = torch.cat((torch.unique_consecutive(rows - flat), rows.new_tensor([rows.numel()]))).to(
                    torch.int32
                )
                lengths = torch.diff(cu_seq_q).to(torch.int32)
            if build_ctx is not None and cache_key is not None:
                build_ctx.doc_boundaries_cache[cache_key] = (positions, cu_seq_q, lengths)
        cmp_k = None
        if ratio > 0:
            cmp_k = KernelFrame(
                cu_seqlens=(cu_seq_q // ratio).to(torch.int32),
                seqused=(lengths // ratio).to(torch.int32),
                residual=None if ratio == 1 else (lengths % ratio).to(torch.int32),
            )
        frame = KernelFrame(cu_seqlens=cu_seq_q, seqused=lengths)
        return cls(
            ratio=ratio,
            cu_seqlens=cu_seq_q,
            q=frame,
            swa_k=frame,
            cmp_k=cmp_k,
            position_k=positions,
            padding_mask=padding_mask,
        )

    @staticmethod
    def prepare_cp_metadata(
        attention_metadata: DeepSeekV4Metadata,
        *,
        permutation: torch.Tensor | None,
    ) -> DeepSeekV4Metadata:
        del attention_metadata, permutation
        raise ValueError(
            "the DeepSeek-V4 reference stack does not support context parallel: its metadata "
            "describes one contiguous document stream, so it cannot describe a rank-local row. "
            "Enable the fused stack (override.deepseek_v4.sparse_attn.asc) to run with "
            "--parallelism.context-parallel-degree."
        )

    def rebuild_cp_metadata(self, permutation: torch.Tensor | None, *, window_size: int, build):
        from torchtitan_npu.models.deepseek_v4.cp_layout import DOC_CHUNK_LAYOUT, DOC_ZIGZAG_LAYOUT
        from torchtitan_npu.patches.torchtitan.models.common.attention_metadata import (
            cp_shard_context,
        )

        context = cp_shard_context()
        # Only the layouts this repository registers state a rank-local row.  A pinned balancer
        # (upstream's ``headtail``, which the shard falls back to when the name is unset or
        # unknown) permutes the row into halves these chunk frames cannot describe, so it is
        # refused here instead of producing frames for a row the rank does not hold.
        if context.load_balancer not in (DOC_CHUNK_LAYOUT, DOC_ZIGZAG_LAYOUT):
            raise ValueError(
                f"the {context.load_balancer!r} layout has no rank-local metadata: pass "
                "--parallelism.context-parallel-load-balancer doc_chunk or doc_zigzag."
            )
        assert permutation is not None, "per-document CP requires a token permutation"
        local = self.per_doc_cp_metadata(
            permutation=permutation,
            cp_size=context.cp_mesh.size(),
            cp_rank=context.cp_mesh.get_local_rank(),
            zigzag=context.load_balancer == DOC_ZIGZAG_LAYOUT,
            window_size=window_size,
        )
        if local.head is None:
            return build(local)
        return replace(local, head=build(local.head), tail=build(local.tail))

    def _local_compressor_boundaries(self, width: int, rank: int) -> torch.Tensor | None:
        if self.ratio <= 1:
            return None
        return compressor_boundaries(self.cu_seqlens, width=width, rank=rank, ratio=self.ratio)

    def per_doc_cp_metadata(
        self, *, permutation: torch.Tensor, cp_size: int, cp_rank: int, window_size: int, zigzag: bool = False
    ) -> Self:
        from torchtitan_npu.patches.torchtitan.models.common.attention_metadata import cp_exchange_cache

        num_chunks = 2 * cp_size if zigzag else cp_size
        width = permutation.numel() // cp_size
        out_dev = permutation.device
        use_cpu = out_dev.type != "cpu" and not torch.compiler.is_compiling() and not permutation.is_meta

        cache = cp_exchange_cache()
        cache_key = (id(permutation), window_size, cp_size, cp_rank, zigzag)
        shared = cache.get(cache_key) if cache is not None else None
        if shared is None:
            perm_work = permutation.detach().to("cpu") if use_cpu else permutation
            cu_work = self.cu_seqlens.detach().to("cpu") if use_cpu else self.cu_seqlens
            q_cu_work = self.q.cu_seqlens.detach().to("cpu") if use_cpu else self.q.cu_seqlens
            seqused_work = self.q.seqused.detach().to("cpu") if use_cpu else self.q.seqused
            token_ids_work = perm_work.reshape(cp_size, width)
            query_cu_work = q_cu_work // num_chunks
            head_work = DocumentRanges.build(token_ids_work, query_cu_work)
            tail_work = DocumentRanges.build(token_ids_work, query_cu_work + width // 2) if zigzag else None
            head_window_work = head_work.window(cu_work, window_size)
            tail_window_work = None if tail_work is None else tail_work.window(cu_work, window_size)
            token_locations_work = _invert_permutation(perm_work.flatten())
            cmp_plan = FlattenMetadata.build(
                perm_work,
                cp_size=cp_size,
                cp_rank=cp_rank,
                token_locations=token_locations_work,
                target_device=out_dev,
            )
            swa_plan = WindowMetadata.build(
                perm_work,
                cu_work,
                head=head_work,
                tail=tail_work,
                window_size=window_size,
                cp_rank=cp_rank,
                token_locations=token_locations_work,
                target_device=out_dev,
            )
            rank_tokens = token_ids_work[cp_rank].to(out_dev, non_blocking=True) if use_cpu else token_ids_work[cp_rank]
            local_position_k = self.position_k.index_select(1, rank_tokens)
            head_rank = DocumentRanges(
                head_work.start[cp_rank].to(out_dev, non_blocking=True),
                head_work.end[cp_rank].to(out_dev, non_blocking=True),
            )
            head_win_rank = DocumentRanges(
                head_window_work.start[cp_rank].to(out_dev, non_blocking=True),
                head_window_work.end[cp_rank].to(out_dev, non_blocking=True),
            )
            tail_rank = (
                None
                if tail_work is None
                else DocumentRanges(
                    tail_work.start[cp_rank].to(out_dev, non_blocking=True),
                    tail_work.end[cp_rank].to(out_dev, non_blocking=True),
                )
            )
            tail_win_rank = (
                None
                if tail_window_work is None
                else DocumentRanges(
                    tail_window_work.start[cp_rank].to(out_dev, non_blocking=True),
                    tail_window_work.end[cp_rank].to(out_dev, non_blocking=True),
                )
            )
            shared = (
                perm_work,
                seqused_work,
                token_locations_work,
                cmp_plan,
                swa_plan,
                rank_tokens,
                local_position_k,
                head_rank,
                head_win_rank,
                tail_rank,
                tail_win_rank,
            )
            if cache is not None:
                cache[cache_key] = shared
        else:
            (
                perm_work,
                seqused_work,
                token_locations_work,
                cmp_plan,
                swa_plan,
                rank_tokens,
                local_position_k,
                head_rank,
                head_win_rank,
                tail_rank,
                tail_win_rank,
            ) = shared

        if zigzag:
            alignment = num_chunks * max(self.ratio, 1)
            if torch.any(seqused_work % alignment):
                raise ValueError(
                    f"doc_zigzag ratio={self.ratio} requires document lengths divisible by {alignment}; "
                    "set dataloader.per_doc_alignment to 2 * CP * max(compress_ratio)."
                )

        can_local_pool = self.ratio > 0 and not torch.any(seqused_work % (num_chunks * self.ratio))
        cmp_gather_to_flat = None
        cmp_gather_is_identity = False
        if can_local_pool:
            if self.ratio == 1:
                perm_blocks = token_locations_work
            else:
                block_ids = perm_work.reshape(-1)[:: self.ratio] // self.ratio
                perm_blocks = _invert_permutation(block_ids)
            cmp_gather_is_identity = _is_identity_permutation_cpu(perm_blocks)
            cmp_gather_to_flat = perm_blocks.to(out_dev, non_blocking=True)

        local = replace(self, position_k=self.position_k[:, cp_rank * width : (cp_rank + 1) * width])
        if self.padding_mask is not None:
            local = replace(local, padding_mask=self.padding_mask.index_select(1, rank_tokens))
        head_entry = local._query_chunk(head_rank, head_win_rank)
        if tail_rank is None:
            local = head_entry
        else:
            if tail_win_rank is None:
                raise RuntimeError("tail_win_rank must be initialized when zigzag is enabled.")
            half = width // 2
            tail_entry = local._query_chunk(tail_rank, tail_win_rank)
            if local.padding_mask is not None:
                head_entry = replace(head_entry, padding_mask=local.padding_mask[:, :half])
                tail_entry = replace(tail_entry, padding_mask=local.padding_mask[:, half:])
            local = replace(local, head=head_entry, tail=tail_entry)
        return replace(
            local,
            xchg=CPExchanges(
                cmp=cmp_plan,
                # Both compressors in a block need the same data-dependent document count.
                compressor_cu_seqlens=self._local_compressor_boundaries(width, cp_rank),
                swa=swa_plan,
                cmp_gather_to_flat=cmp_gather_to_flat,
                local_position_k=local_position_k if can_local_pool else None,
                cmp_gather_is_identity=cmp_gather_is_identity,
            ),
        )

    def mark_dynamic(self) -> None:
        """Mark batch-dependent leading dimensions so Dynamo does not specialize.

        The document boundaries, the frames and the SWA window indices follow the
        packing; the arch22 workaround and the selector's forward records are marked when this
        stack carries them.
        """
        tensors: list[torch.Tensor] = [
            self.cu_seqlens,
            self.q.cu_seqlens,
            self.q.seqused,
            self.swa_k.cu_seqlens,
            self.swa_k.seqused,
        ]
        if self.cmp_k is not None:
            tensors += [self.cmp_k.cu_seqlens, self.cmp_k.seqused]
            if self.cmp_k.residual is not None:
                tensors.append(self.cmp_k.residual)
        workaround = getattr(self, "a3_workaround", None)
        if workaround is not None:
            tensors += [gather for gather in (workaround.swa_k_gather, workaround.cmp_k_gather) if gather is not None]
        if self.xchg is not None:
            # The slab width is fixed, but its document count and SWA halo vary with packing.
            if self.xchg.compressor_cu_seqlens is not None:
                tensors.append(self.xchg.compressor_cu_seqlens)
            tensors += [self.xchg.swa.send_index, self.xchg.swa.head_index]
            if self.xchg.swa.tail_index is not None:
                tensors.append(self.xchg.swa.tail_index)
        aicpu = getattr(self, "aicpu_metadata", None)
        lightning = getattr(aicpu, "lightning_indexer", None)
        # Every record the selector launches on inside the compiled region: the unquantized stack
        # carries ``fwd`` alone, the quantized one also the candidate QLI's schedule, QSLI's, and
        # the per-row candidate count the search is bound by.
        for name in ("fwd", "fwd_candidate", "fwd_sparse", "sparse_length"):
            record = getattr(lightning, name, None)
            if record is not None:
                tensors.append(record)
        for tensor in tensors:
            torch._dynamo.maybe_mark_dynamic(tensor, 0)
            # GraphTrainer's tracer reads the dim-0 annotation; the underscore name is the
            # dynamo contract (torchtitan experiments/graph_trainer/dynamic_shapes.py).
            setattr(tensor, "_dynamo_unbacked_indices", {0})  # noqa: B010
        if self.xchg is not None:
            _mark_exchange_split_sizes(self.xchg)

    def _query_chunk(self, query: DocumentRanges, window: DocumentRanges) -> Self:
        chunk = query.end - query.start
        reach = query.end - self.cu_seqlens[:-1]
        window_length = window.end - window.start
        query_cu = torch.cat((chunk.new_zeros(1), chunk.cumsum(0))).to(torch.int32)
        window_cu = torch.cat((window_length.new_zeros(1), window_length.cumsum(0))).to(torch.int32)
        cmp_k = None
        if self.cmp_k is not None:
            cmp_k = KernelFrame(
                cu_seqlens=self.cmp_k.cu_seqlens,
                seqused=reach // self.ratio,
                residual=None if self.ratio == 1 else reach % self.ratio,
            )
        return replace(
            self,
            q=KernelFrame(cu_seqlens=query_cu, seqused=chunk),
            swa_k=KernelFrame(cu_seqlens=window_cu, seqused=window_length),
            cmp_k=cmp_k,
        )
