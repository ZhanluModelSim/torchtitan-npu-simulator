# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""PyPTO compressed sparse attention for V4.1 Flash on A3."""

import warnings
from dataclasses import dataclass

import torch
from torch.utils.weak import WeakIdRef, WeakTensorKeyDictionary

from torchtitan_npu.models.deepseek_v4.indexer_loss import scale_fused_teacher
from torchtitan_npu.ops.pypto.compressed_sparse_attention import compressed_sparse_attention as ops

from .a3_csa import A3CompressedAttention, _layout
from .ascendc import AscV41SparseAttention


class PyPTOV41SparseAttention(AscV41SparseAttention):
    """Reuse the packed A3 frames and the indexer teacher contract."""

    @dataclass(kw_only=True, slots=True)
    class Config(AscV41SparseAttention.Config):
        pass

    # The mixin only calls .apply(). The PyPTO op registers its own autograd formula.
    def _attention_function(self, metadata):  # pyrefly: ignore [bad-override]
        if metadata.q.cu_seqlens.device.type != "npu":
            return super()._attention_function(metadata)
        if not ops.is_available():
            warnings.warn("PyPTO unavailable, using tiled A3 CSA", stacklevel=2)
            return A3CompressedAttention
        return _PyPTOCompressedAttention


_layouts = WeakTensorKeyDictionary()


def _cached_layout(metadata, total_rows, ratio):
    if torch.compiler.is_compiling():
        return _layout(metadata, total_rows, ratio).int()
    # CP ranks can share query boundaries but have different compact key frames.
    # Never retain the microbatch through the cache value.
    q, window, pool = metadata.q, metadata.swa_k, metadata.cmp_k
    frames = (q.seqused, window.cu_seqlens, window.seqused, pool.cu_seqlens, pool.seqused, pool.residual)
    # Only the trailing residual is optional. WeakIdRef equality expects another weak reference.
    signature = tuple(WeakIdRef(x) for x in frames if x is not None)
    cache = _layouts.get(q.cu_seqlens)
    if cache is None:
        cache = {}
        _layouts[q.cu_seqlens] = cache
    entry = cache.get((total_rows, ratio))
    if entry is None or entry[0] != signature:
        entry = signature, _layout(metadata, total_rows, ratio).int()
        cache[total_rows, ratio] = entry
    return entry[1]


class _IndexerTeacher(torch.autograd.Function):
    """Log KL during attention backward even when LoRA freezes the indexer."""

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx, scores, indices, aux_loss, denominator, padding_mask, q, window_keys, pool_keys, sink
    ):
        ctx.aux_loss = aux_loss
        ctx.save_for_backward(scores, indices, denominator, padding_mask)
        return scores.float()

    @staticmethod
    def backward(ctx, teacher):  # pyrefly: ignore [bad-override]
        scores, indices, denominator, padding_mask = ctx.saved_tensors
        if teacher.numel():
            with torch.autocast(scores.device.type, enabled=False):
                teacher = scale_fused_teacher(
                    ctx.aux_loss, teacher, scores, indices, denominator=denominator, padding_mask_T=padding_mask
                )
        return teacher, None, None, None, None, None, None, None, None


class _PyPTOCompressedAttention:
    """Keep the SMLA apply interface while torch.library owns the fused backward."""

    @staticmethod
    def apply(
        q, window_keys, pool_keys, indices, sink, metadata, options, scale, carrier, aux_loss, denominator, padding_mask
    ):
        window_size = options["ori_win_left"] + 1
        tensors = q, window_keys, pool_keys, indices, sink
        if not ops.supports(q, window_keys, pool_keys, indices, window_size):
            return A3CompressedAttention.apply(
                *tensors, metadata, options, scale, carrier, aux_loss, denominator, padding_mask
            )
        layout = _cached_layout(metadata, q.size(0), options["cmp_ratio"])
        with torch.autocast(q.device.type, enabled=False):
            edge = None
            if carrier is not None:
                # Frozen scores alone cannot trigger backward. The attention inputs keep the
                # KL update live without receiving any extra gradients from the teacher.
                edge = _IndexerTeacher.apply(
                    carrier, indices, aux_loss, denominator, padding_mask, q, window_keys, pool_keys, sink
                )
            return ops.pypto_compressed_sparse_attention_fwd(*tensors, layout, window_size, scale, teacher_edge=edge)
