# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CANN compressor using the operator's native autograd implementation.

The fused kernel compresses one local stream, addressed by that stream's own ``cu_seqlens``.
The kernel's zero tiling table is an operator input built here, from the stream's own shape
symbols, never from a host maximum that a traced graph would bake in; the model-level compressor
interface does not know it exists.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata
from torchtitan_npu.ops.ascendc.compressor import load_compressor

from ..context_parallel import CPCompressor, compressor_input_layout
from ..cp_metadata import DocumentCPMetadata


def configure_compressors_for_compile(model: torch.nn.Module) -> None:
    """Pre-load the CANN compressor op before Dynamo traces fused blocks."""
    compressor_fn = None
    for module in model.modules():
        if isinstance(module, AscCompressor) and module.fused_pooling and module._compressor_fn is None:
            if compressor_fn is None:
                compressor_fn = load_compressor()
            module._compressor_fn = compressor_fn


def _state_inputs(
    cu_seqlens: torch.Tensor,
    x: torch.Tensor,
    *,
    ratio: int,
    head_dim: int,
):
    cu_seqlens = cu_seqlens.to(device=x.device, dtype=torch.int32).contiguous()
    # Two slices, not ``torch.diff``: the document count is an unbacked symbol here and
    # ``diff``'s length check would guard on it, which the FX tracer cannot evaluate.
    seqused = cu_seqlens[1:] - cu_seqlens[:-1]
    block_size = 8 if ratio == 4 else 16
    coff = 2 if ratio == 4 else 1
    # CANN tiling requires state_block_table despite its optional schema.
    # In cache_mode=1, block ID 0 skips cache writes for full-document training.  Neither rows
    # nor width may be a traced host constant: a table captured with one batch's shape would be
    # reused for the next batch's documents.  Both are shape symbols here -- the segment count
    # from the boundaries, the width bounded by the stream itself (a document is no longer than
    # the stream it sits in).
    width = torch.sym_max((x.shape[1] + block_size - 1) // block_size, 1)
    state_block_table = torch.zeros((seqused.numel(), width), dtype=torch.int32, device=x.device)
    state_cache = torch.zeros((1, block_size, 2 * coff * head_dim), dtype=torch.float32, device=x.device)
    return state_block_table, state_cache, cu_seqlens, seqused


class AscCompressor(CPCompressor):
    """Fuse complete packed groups while retaining the upstream compressor layout.

    CANN emits partial groups, whereas upstream packs only complete groups and
    keeps unused pool slots. Eager direct calls therefore verify alignment and
    fall back to upstream arithmetic on partial or empty documents. When called
    with aligned ``DeepSeekV4Metadata`` or ``DocumentCPMetadata``, the fused
    kernel consumes pre-validated boundaries without host synchronization;
    compiled calls with unvalidated explicit ``cu_seqlens`` fall back to
    upstream pooling.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(CPCompressor.Config):
        fused_pooling: bool = True

    def __init__(self, config: Config):
        super().__init__(config)
        self.fused_pooling = config.fused_pooling
        self._compressor_fn = None

    def forward(self, x, positions, cu_seqlens=None, *, attention_metadata=None):
        if self.fused_pooling and cu_seqlens is None:
            if isinstance(attention_metadata, DeepSeekV4Metadata) and attention_metadata.ratio == self.compress_ratio:
                # DeepSeekV4Metadata.q.cu_seqlens is deduplicated, alignment-validated
                # outside the layer, and marked dynamic for torch.compile.
                return self._compress_fused(x, positions, attention_metadata.q.cu_seqlens)
            if (
                isinstance(attention_metadata, DocumentCPMetadata)
                and attention_metadata.entries
                and attention_metadata.entries[0].ratio == self.compress_ratio
            ):
                # DocumentCPPlan.prepare validates alignment by chunks * ratio
                # and builds deduplicated slab-local boundaries outside the layer.
                slab, positions, slab_cu_seqlens, trim = compressor_input_layout(
                    x, attention_metadata, overlap=self.overlap
                )
                return self._compress_fused(slab, positions, slab_cu_seqlens)[trim:]
        return super().forward(x, positions, cu_seqlens, attention_metadata=attention_metadata)

    def _compress_fused(self, x, positions, cu_seqlens):
        ratio = self.compress_ratio
        seqlen = x.shape[0]
        if seqlen == 0:
            return super()._compress(x, positions, cu_seqlens)
        state_block_table, state_cache, cu_seqlens, seqused = _state_inputs(
            cu_seqlens,
            x.unsqueeze(0),
            ratio=ratio,
            head_dim=self.head_dim,
        )
        if self._compressor_fn is None:
            self._compressor_fn = load_compressor()
        pooled = self._compressor_fn(
            x.contiguous(),
            self.wkv.weight,
            self.wgate.weight,
            state_cache,
            self.ape.float(),
            cmp_ratio=ratio,
            state_block_table=state_block_table,
            cu_seqlens=cu_seqlens,
            seqused=seqused,
            coff=1 + int(self.overlap),
            cache_mode=1,
        )
        # CANN allocates at least this many rows. narrow keeps the exact block count in the backward graph.
        pooled = self.norm(pooled.narrow(0, 0, seqlen // ratio).to(x.dtype))
        nope, rope = pooled.split([self.head_dim - self.rope_head_dim, self.rope_head_dim], dim=-1)
        comp_positions = (
            positions[::ratio] if positions is not None else torch.arange(0, seqlen, ratio, device=x.device)
        )
        rope = self.rope(rope.unsqueeze(1), positions=comp_positions).squeeze(1)
        return torch.cat((nope, rope), dim=-1)

    def _compress(self, x, positions, cu_seqlens):
        if not self.fused_pooling:
            return super()._compress(x, positions, cu_seqlens)
        ratio = self.compress_ratio
        seqlen = x.shape[0]
        if seqlen == 0:
            return super()._compress(x, positions, cu_seqlens)
        if cu_seqlens is None:
            if seqlen % ratio:
                return super()._compress(x, positions, cu_seqlens)
            cu_seqlens = torch.tensor([0, seqlen], dtype=torch.int32, device=x.device)
        elif torch.compiler.is_compiling():
            # Explicit cu_seqlens lack out-of-graph alignment validation; fall back
            # to upstream pooling instead of silently misaligning partial documents.
            return super()._compress(x, positions, cu_seqlens)
        else:
            native_cu_seqlens = cu_seqlens
            # Native metadata reserves unused document slots by repeating the
            # final boundary. Keep the first end marker and every internal
            # boundary, including real empty documents, for backend dispatch.
            end_index = torch.searchsorted(cu_seqlens, cu_seqlens[-1], right=False)
            indices = torch.arange(cu_seqlens.numel(), device=cu_seqlens.device)
            cu_seqlens = cu_seqlens[indices <= end_index]
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            if not bool(((lengths > 0) & (lengths % ratio == 0)).all()):
                return super()._compress(x, positions, native_cu_seqlens)
        return self._compress_fused(x, positions, cu_seqlens)
