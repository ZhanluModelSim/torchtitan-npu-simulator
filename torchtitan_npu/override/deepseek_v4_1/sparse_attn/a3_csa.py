# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Eager compressed sparse attention over the compact arch22 key frames."""

import torch

from torchtitan_npu.models.deepseek_v4.indexer_loss import scale_fused_teacher


def _layout(metadata, total_rows, ratio):
    query, window, pool = metadata.q, metadata.swa_k, metadata.cmp_k
    # Each document's window and compressed prefix have separate origins under CP.
    offset = query.cu_seqlens.to(torch.long)
    doc = torch.repeat_interleave(
        torch.arange(query.seqused.numel(), device=offset.device), offset.diff(), output_size=total_rows
    )
    row = torch.arange(total_rows, device=offset.device) - offset[doc]
    used = query.seqused[doc]
    end = pool.seqused[doc] * ratio
    if pool.residual is not None:
        end = end + pool.residual[doc]
    return torch.stack(
        (
            window.cu_seqlens[doc],
            window.seqused[doc] - used + row,
            pool.cu_seqlens[doc],
            (end - used + row + 1) // ratio,
            row < used,
        ),
        dim=1,
    )


def _selection(layout, indices, window_size, window_keys, pool_keys):
    start, position, pool_start, causal_length, live = layout.unbind(1)
    local = position[:, None] - torch.arange(window_size, device=position.device)
    valid_window = (local >= 0) & live[:, None].bool()
    window_rows = (start[:, None] + local).masked_fill(~valid_window, 0)
    selected = indices[:, 0].long()
    valid_pool = (selected >= 0) & (selected < causal_length[:, None]) & live[:, None].bool()
    pool_rows = (pool_start[:, None] + selected).masked_fill(~valid_pool, 0)

    # Compaction can yield an empty stream on a rank with no visible pooled keys.
    def gather(keys, rows):
        if keys.size(0) == 0:
            return keys.new_zeros((*rows.shape, keys.size(-1)))
        return keys[:, 0].index_select(0, rows.flatten()).reshape(*rows.shape, keys.size(-1))

    keys = torch.cat((gather(window_keys, window_rows), gather(pool_keys, pool_rows)), dim=1).float()
    return keys, torch.cat((valid_window, valid_pool), dim=1), window_rows, pool_rows


def _probabilities(q, keys, valid, sink, scale):
    logits = torch.bmm(q.float(), keys.transpose(1, 2)).mul_(scale)
    logits.masked_fill_(~valid[:, None], -torch.inf)
    logits = torch.cat((logits, sink.expand(q.size(0), -1).unsqueeze(-1)), dim=-1)
    return logits.softmax(dim=-1), logits.logsumexp(dim=-1)


class A3CompressedAttention(torch.autograd.Function):
    """Recompute each query tile in backward so saved activations stay linear in sequence length."""

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx,
        q,
        window_keys,
        pool_keys,
        indices,
        sink,
        metadata,
        options,
        scale,
        carrier,
        aux_loss,
        denominator,
        padding_mask,
    ):
        with torch.autocast(q.device.type, enabled=False):
            ctx.query_tile = metadata.aicpu_metadata.geometry.a3_query_tile
            window_size = options["ori_win_left"] + 1
            layout = _layout(metadata, q.size(0), options["cmp_ratio"])
            output = torch.empty_like(q)
            lse = q.new_empty((1, *q.shape[:2]), dtype=torch.float32)
            for begin in range(0, q.size(0), ctx.query_tile):
                tile = slice(begin, begin + ctx.query_tile)
                keys, valid, _, _ = _selection(layout[tile], indices[tile], window_size, window_keys, pool_keys)
                probs, log_z = _probabilities(q[tile], keys, valid, sink, scale)
                output[tile] = torch.bmm(probs[..., :-1], keys).to(q.dtype)
                lse[0, tile] = log_z
            ctx.save_for_backward(q, window_keys, pool_keys, indices, sink, layout, carrier, denominator, padding_mask)
            ctx.window_size, ctx.scale, ctx.aux_loss = window_size, scale, aux_loss
            ctx.mark_non_differentiable(lse)
            return output, lse

    @staticmethod
    def backward(ctx, grad_output, grad_lse):  # pyrefly: ignore [bad-override]
        q, window_keys, pool_keys, indices, sink, layout, carrier, denominator, padding_mask = ctx.saved_tensors
        with torch.autocast(q.device.type, enabled=False):
            dq = torch.empty_like(q)
            dwindow = torch.zeros_like(window_keys, dtype=torch.float32)
            dpool = torch.zeros_like(pool_keys, dtype=torch.float32)
            dsink = torch.zeros_like(sink, dtype=torch.float32)
            teacher = torch.empty_like(indices, dtype=torch.float32) if carrier is not None else None
            pool_slots = slice(ctx.window_size, None)
            for begin in range(0, q.size(0), ctx.query_tile):
                tile = slice(begin, begin + ctx.query_tile)
                keys, valid, window_rows, pool_rows = _selection(
                    layout[tile], indices[tile], ctx.window_size, window_keys, pool_keys
                )
                probs, _ = _probabilities(q[tile], keys, valid, sink, ctx.scale)
                weights = probs[..., :-1]
                grad = grad_output[tile].float()
                dweight = torch.bmm(grad, keys.transpose(1, 2))
                row_sum = (dweight * weights).sum(dim=-1, keepdim=True)
                dlogits = weights * (dweight - row_sum)
                dq[tile] = (torch.bmm(dlogits, keys) * ctx.scale).to(q.dtype)
                dkeys = torch.bmm(weights.transpose(1, 2), grad)
                dkeys.add_(torch.bmm(dlogits.transpose(1, 2), q[tile].float()), alpha=ctx.scale)
                for dest, rows, values in (
                    (dwindow, window_rows, dkeys[:, : ctx.window_size]),
                    (dpool, pool_rows, dkeys[:, pool_slots]),
                ):
                    if dest.size(0):
                        dest[:, 0].index_add_(0, rows.flatten(), values.reshape(-1, q.size(-1)))
                dsink.sub_((probs[..., -1:] * row_sum).sum(dim=(0, 2)))
                if teacher is not None:
                    teacher[tile, 0] = weights[..., pool_slots].mean(dim=1)
            if teacher is not None:
                teacher = scale_fused_teacher(
                    ctx.aux_loss, teacher, carrier, indices, denominator=denominator, padding_mask_T=padding_mask
                )
            return (
                dq,
                dwindow.to(window_keys.dtype),
                dpool.to(pool_keys.dtype),
                None,
                dsink,
                None,
                None,
                None,
                teacher,
                None,
                None,
                None,
            )
