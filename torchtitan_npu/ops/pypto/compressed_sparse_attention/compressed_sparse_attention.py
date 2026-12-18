# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""PyPTO-fused forward and backward kernels for arch22 BF16 compressed sparse attention."""

__all__ = ["is_available", "pypto_compressed_sparse_attention_fwd", "supports"]

import os
from functools import cache

import torch

try:
    import pypto
except (ImportError, OSError):
    pypto = None

_BLK = 1024
_TILE = 512
_SINK_TILE = 128


def _pass_options(nbuf: int) -> dict[str, object]:
    return {
        "cube_l1_reuse_setting": {-1: 8, 0: 16},
        "vec_nbuffer_setting": {"DEFAULT": nbuf},
        "cube_nbuffer_setting": {"DEFAULT": nbuf},
    }


def _runtime_options(aicpu: int) -> dict[str, object]:
    return {
        "run_mode": pypto.RunMode.NPU,
        "stitch_function_max_num": 32,
        "device_sched_mode": 0,
        "launch_sched_aicpu_num": aicpu,
    }


@cache
def _get_projection_kernel(rows: int, head_dim: int, slots: int, *, nbuf: int, aicpu: int):
    dyn = pypto.DYNAMIC
    sta = pypto.STATIC

    @pypto.frontend.jit(pass_options=_pass_options(nbuf), runtime_options=_runtime_options(aicpu))
    def _project(
        left: pypto.Tensor([dyn, sta], pypto.DT_BF16),
        k_all: pypto.Tensor([dyn, sta], pypto.DT_BF16),
        gidx: pypto.Tensor([dyn, sta], pypto.DT_INT32),
        block_table: pypto.Tensor([dyn, sta], pypto.DT_INT32),
        scores: pypto.Tensor([dyn, sta], pypto.DT_FP32),
    ):
        pypto.experimental.set_operation_options(combine_axis=True)
        for t in pypto.loop(0, gidx.shape[0], 1, name="LOOP_t", idx_name="tIdx"):
            pypto.set_vec_tile_shapes(128, head_dim)
            x = pypto.view(left, [rows, head_dim], [t * rows, 0], valid_shape=[rows, head_dim])
            idx = pypto.view(gidx, [1, slots], [t, 0], valid_shape=[1, slots])
            gathered = pypto.experimental.gather_in_ub(k_all, idx, block_table, _BLK, -2)
            buf = pypto.tensor([slots, head_dim], pypto.DT_BF16, "k_buf")
            pypto.assemble(gathered, [0, 0], buf)
            k_t = pypto.view(buf, [slots, head_dim], [0, 0], valid_shape=[slots, head_dim])
            pypto.set_vec_tile_shapes(64, 128)
            # FP32 operands preserve the reference reduction order on A3.
            x_float = pypto.cast(x, pypto.DT_FP32)
            k_float = pypto.cast(k_t, pypto.DT_FP32)
            pypto.set_cube_tile_shapes([64, 64], [64, 128], [64, 128])
            dots = pypto.matmul(x_float, k_float, pypto.DT_FP32, b_trans=True)
            pypto.set_vec_tile_shapes(64, 128)
            pypto.assemble(dots, [t * rows, 0], scores)

    return _project


@cache
def _get_value_kernel(rows: int, head_dim: int, slots: int, *, nbuf: int, aicpu: int):
    dyn = pypto.DYNAMIC
    sta = pypto.STATIC

    @pypto.frontend.jit(pass_options=_pass_options(nbuf), runtime_options=_runtime_options(aicpu))
    def _value(
        weights: pypto.Tensor([dyn, sta], pypto.DT_FP32),
        k_all: pypto.Tensor([dyn, sta], pypto.DT_BF16),
        gidx: pypto.Tensor([dyn, sta], pypto.DT_INT32),
        block_table: pypto.Tensor([dyn, sta], pypto.DT_INT32),
        out: pypto.Tensor([dyn, sta], pypto.DT_BF16),
    ):
        pypto.experimental.set_operation_options(combine_axis=True)
        for t in pypto.loop(0, gidx.shape[0], 1, name="LOOP_t", idx_name="tIdx"):
            pypto.set_vec_tile_shapes(128, head_dim)
            idx = pypto.view(gidx, [1, slots], [t, 0], valid_shape=[1, slots])
            gathered = pypto.experimental.gather_in_ub(k_all, idx, block_table, _BLK, -2)
            buf = pypto.tensor([slots, head_dim], pypto.DT_BF16, "k_buf")
            pypto.assemble(gathered, [0, 0], buf)
            k_t = pypto.view(buf, [slots, head_dim], [0, 0], valid_shape=[slots, head_dim])
            pypto.set_vec_tile_shapes(64, 128)
            w = pypto.view(weights, [rows, slots], [t * rows, 0], valid_shape=[rows, slots])
            pypto.set_cube_tile_shapes([64, 64], [64, 128], [64, 128])
            v = pypto.matmul(w, pypto.cast(k_t, pypto.DT_FP32), pypto.DT_FP32)
            pypto.set_vec_tile_shapes(64, 128)
            pypto.assemble(pypto.cast(v, pypto.DT_BF16), [t * rows, 0], out)

    return _value


@cache
def _get_grad_kernel(scale: float, rows: int, head_dim: int, slots: int, *, nbuf: int, aicpu: int):
    dyn = pypto.DYNAMIC
    sta = pypto.STATIC

    @pypto.frontend.jit(pass_options=_pass_options(nbuf), runtime_options=_runtime_options(aicpu))
    def _grad(
        q: pypto.Tensor([dyn, sta], pypto.DT_BF16),
        grad: pypto.Tensor([dyn, sta], pypto.DT_BF16),
        weights: pypto.Tensor([dyn, sta], pypto.DT_FP32),
        dlogits: pypto.Tensor([dyn, sta], pypto.DT_FP32),
        k_all: pypto.Tensor([dyn, sta], pypto.DT_BF16),
        gidx: pypto.Tensor([dyn, sta], pypto.DT_INT32),
        block_table: pypto.Tensor([dyn, sta], pypto.DT_INT32),
        dq: pypto.Tensor([dyn, sta], pypto.DT_BF16),
        dk: pypto.Tensor([dyn, sta], pypto.DT_FP32),
    ):
        pypto.experimental.set_operation_options(combine_axis=True)
        for t in pypto.loop(0, gidx.shape[0], 1, name="LOOP_t", idx_name="tIdx"):
            pypto.set_vec_tile_shapes(128, head_dim)
            idx = pypto.view(gidx, [1, slots], [t, 0], valid_shape=[1, slots])
            gathered = pypto.experimental.gather_in_ub(k_all, idx, block_table, _BLK, -2)
            buf = pypto.tensor([slots, head_dim], pypto.DT_BF16, "k_buf")
            pypto.assemble(gathered, [0, 0], buf)
            k_t = pypto.view(buf, [slots, head_dim], [0, 0], valid_shape=[slots, head_dim])
            pypto.set_vec_tile_shapes(64, 128)
            offset = t * rows
            x = pypto.view(q, [rows, head_dim], [offset, 0], valid_shape=[rows, head_dim])
            dy = pypto.view(grad, [rows, head_dim], [offset, 0], valid_shape=[rows, head_dim])
            w = pypto.view(weights, [rows, slots], [offset, 0], valid_shape=[rows, slots])
            dl = pypto.view(dlogits, [rows, slots], [offset, 0], valid_shape=[rows, slots])
            pypto.set_cube_tile_shapes([64, 64], [64, 128], [64, 128])
            dx = pypto.matmul(dl, pypto.cast(k_t, pypto.DT_FP32), pypto.DT_FP32)
            pypto.set_vec_tile_shapes(64, 128)
            pypto.assemble(pypto.cast(pypto.mul(dx, scale), pypto.DT_BF16), [offset, 0], dq)
            pypto.set_cube_tile_shapes([64, 128], [64, 64], [64, 128])
            dv = pypto.matmul(w, pypto.cast(dy, pypto.DT_FP32), pypto.DT_FP32, a_trans=True)
            dc = pypto.matmul(dl, pypto.cast(x, pypto.DT_FP32), pypto.DT_FP32, a_trans=True)
            pypto.set_vec_tile_shapes(64, 128)
            pypto.assemble(pypto.add(dv, pypto.mul(dc, scale)), [t * slots, 0], dk)

    return _grad


def _device(q):
    os.environ.setdefault("TILE_FWK_DEVICE_ID", str(q.device.index or 0))
    return torch.get_device_module("npu").device(q.device)


def is_available() -> bool:
    return pypto is not None


def supports(q, window_keys, pool_keys, indices, window_size):
    """Return whether inputs match the BF16 Flash PyPTO A3 CSA kernel constraints."""
    if not is_available() or q.device.type != "npu" or q.ndim != 3:
        return False
    if q.dtype != torch.bfloat16 or window_keys.dtype != torch.bfloat16 or pool_keys.dtype != torch.bfloat16:
        return False
    if q.size(1) != 64 or q.size(2) != 512:
        return False
    pool_topk = indices.size(-1)
    if window_size < 16 or window_size % 16 != 0:
        return False
    if pool_topk < 16 or pool_topk % 16 != 0:
        return False
    return (window_size + pool_topk) % 128 == 0


def _prepare_csa_inputs(layout, indices, window_size, window_keys, pool_keys, *, include_scatter: bool = False):
    num_window, num_pool = window_keys.size(0), pool_keys.size(0)
    start, position, pool_start, causal_length, live = layout.unbind(1)
    local = position[:, None] - torch.arange(window_size, device=layout.device)
    valid_w = (local >= 0) & live[:, None].bool()
    rows_w = (start[:, None] + local).masked_fill(~valid_w, 0).to(torch.int32)

    selected = indices[:, 0].long()
    valid_p = (selected >= 0) & (selected < causal_length[:, None]) & live[:, None].bool()
    rows_p = (pool_start[:, None] + selected).masked_fill(~valid_p, 0).to(torch.int32)
    pool_ids = rows_p + num_window if num_pool else rows_p
    gidx = torch.cat((rows_w, pool_ids), dim=1).contiguous()
    valid = torch.cat((valid_w, valid_p), dim=1)
    scatter = gidx.long() if include_scatter else None
    k_all = torch.cat((window_keys[:, 0], pool_keys[:, 0]), dim=0).contiguous()
    total_kv = k_all.size(0)
    if total_kv == 0:
        k_all = window_keys.new_zeros((_BLK, window_keys.size(-1)))
    elif total_kv % _BLK != 0:
        pad = _BLK - (total_kv % _BLK)
        k_all = torch.nn.functional.pad(k_all, (0, 0, 0, pad))
    nblk = k_all.size(0) // _BLK
    block_table = torch.arange(nblk, device=k_all.device, dtype=torch.int32).unsqueeze(0).contiguous()
    # Spread masked reads across the padded key table. Keep gradient destinations unchanged.
    padding = torch.arange(gidx.numel(), device=gidx.device, dtype=gidx.dtype).view_as(gidx) % k_all.size(0)
    gidx = torch.where(valid, gidx, padding)
    return k_all, gidx, scatter, valid, block_table


def _empty_fwd(q, *_):
    return torch.empty_like(q, memory_format=torch.contiguous_format), q.new_empty(
        (1, q.size(0), q.size(1)), dtype=torch.float32
    )


def _project_tiles(q, grad, prepared, sink, scale, nbuf, aicpu):
    """Recompute FP32 probabilities with the reference softmax, including the sink.

    The next kernel gathers keys again to avoid materializing a [tile, slots, dim] FP32 key tensor.
    """
    k_all, gidx, _, valid, block_table = prepared
    tokens, heads, dim = q.shape
    # Reuse the gathered keys for both Q @ K.T and dO @ K.T in backward.
    rows = heads if grad is None else 2 * heads
    slots = gidx.size(1)
    kernel = _get_projection_kernel(rows, dim, slots, nbuf=nbuf, aicpu=aicpu)
    scores = q.new_empty((min(tokens, _TILE) * rows, slots), dtype=torch.float32)
    for begin in range(0, tokens, _TILE):
        n = min(_TILE, tokens - begin)
        tile = slice(begin, begin + n)
        left = q[tile] if grad is None else torch.cat((q[tile], grad[tile]), dim=1)
        dots = scores[: n * rows]
        kernel(left.contiguous().view(-1, dim), k_all, gidx[tile], block_table, dots)
        dots = dots.view(n, rows, slots)
        logits = dots[:, :heads].contiguous().mul_(scale)
        logits.masked_fill_(~valid[tile, None], -torch.inf)
        logits = torch.cat((logits, sink.expand(n, -1).unsqueeze(-1)), dim=-1)
        # Keep the sink in the same softmax reduction as the visible keys.
        probs = logits.softmax(dim=-1)
        yield tile, probs, dots[:, heads:], logits


def _run_pypto_compressed_sparse_attention_fwd(
    q, window_keys, pool_keys, indices, sink, layout, window_size, scale, teacher_edge, *, nbuf=4, aicpu=5
):
    output, lse = _empty_fwd(q)
    if q.size(0):
        prepared = _prepare_csa_inputs(layout, indices, window_size, window_keys, pool_keys)
        with _device(q), torch.autocast(q.device.type, enabled=False):
            k_all, gidx, _, _, table = prepared
            heads, dim = q.shape[1:]
            slots = gidx.size(1)
            kernel = _get_value_kernel(heads, dim, slots, nbuf=nbuf, aicpu=aicpu)
            for tile, probs, _, logits in _project_tiles(q, None, prepared, sink, scale, nbuf, aicpu):
                kernel(
                    probs[..., :-1].contiguous().view(-1, slots), k_all, gidx[tile], table, output[tile].view(-1, dim)
                )
                lse[0, tile] = logits.logsumexp(dim=-1)
    return output, lse


def _empty_bwd(q, window_keys, pool_keys, indices):
    return (
        torch.empty_like(q),
        torch.zeros_like(window_keys),
        torch.zeros_like(pool_keys),
        q.new_zeros((q.size(1),), dtype=torch.float32),
        q.new_empty((0, 1, indices.size(-1)), dtype=torch.float32),
    )


def _run_pypto_compressed_sparse_attention_bwd(*args, nbuf=4, aicpu=5):
    grad_output, q, window_keys, pool_keys, indices, sink, layout, window_size, scale = args
    if not q.size(0):
        return _empty_bwd(q, window_keys, pool_keys, indices)
    prepared = _prepare_csa_inputs(layout, indices, window_size, window_keys, pool_keys, include_scatter=True)
    dq = torch.empty_like(q, memory_format=torch.contiguous_format)
    k_all, gidx, scatter, _, table = prepared
    heads, dim = q.shape[1:]
    slots = gidx.size(1)
    kernel = _get_grad_kernel(float(scale), heads, dim, slots, nbuf=nbuf, aicpu=aicpu)
    buf = q.new_empty((min(q.size(0), _TILE) * slots, dim), dtype=torch.float32)
    # Keep scatter destinations unpadded and independent of the masked read addresses.
    dkeys = q.new_zeros((window_keys.size(0) + pool_keys.size(0), dim), dtype=torch.float32)
    dsink = torch.zeros_like(sink, dtype=torch.float32)
    teacher = torch.empty_like(indices, dtype=torch.float32)
    with _device(q), torch.autocast(q.device.type, enabled=False):
        for tile, probs, dweight, _ in _project_tiles(q, grad_output, prepared, sink, scale, nbuf, aicpu):
            weights = probs[..., :-1]
            row_sum = (dweight.contiguous() * weights).sum(dim=-1, keepdim=True)
            dlogits = weights * (dweight - row_sum)
            n = weights.size(0)
            dk = buf[: n * slots]
            kernel(
                q[tile].contiguous().view(-1, dim),
                grad_output[tile].contiguous().view(-1, dim),
                weights.contiguous().view(-1, slots),
                dlogits.contiguous().view(-1, slots),
                k_all,
                gidx[tile],
                table,
                dq[tile].view(-1, dim),
                dk,
            )
            if dkeys.size(0):
                dkeys.index_add_(0, scatter[tile].flatten(), dk)
            # Match the packed recipe's FP32 sink reduction order across query tiles.
            for part in (probs[..., -1:] * row_sum).split(_SINK_TILE, dim=0):
                dsink.sub_(part.sum(dim=(0, 2)))
            teacher[tile, 0] = weights[..., window_size:].mean(dim=1)
    dw, dp = dkeys.unsqueeze(1).split((window_keys.size(0), pool_keys.size(0)))
    return dq, dw.to(window_keys.dtype), dp.to(pool_keys.dtype), dsink, teacher


_pypto_compressed_sparse_attention_fwd_op = torch.library.custom_op(
    "torchtitan_npu::pypto_compressed_sparse_attention_fwd",
    _run_pypto_compressed_sparse_attention_fwd,
    mutates_args=(),
    device_types="npu",
    schema="(Tensor q, Tensor window_keys, Tensor pool_keys, Tensor indices, Tensor sink, Tensor layout, "
    "SymInt window_size, float scale, Tensor? teacher_edge) -> (Tensor, Tensor)",
)
_pypto_compressed_sparse_attention_bwd_op = torch.library.custom_op(
    "torchtitan_npu::pypto_compressed_sparse_attention_bwd",
    _run_pypto_compressed_sparse_attention_bwd,
    mutates_args=(),
    device_types="npu",
    schema="(Tensor grad_output, Tensor q, Tensor window_keys, Tensor pool_keys, Tensor indices, Tensor sink, "
    "Tensor layout, SymInt window_size, float scale) "
    "-> (Tensor, Tensor, Tensor, Tensor, Tensor)",
)
_pypto_compressed_sparse_attention_fwd_op.register_fake(_empty_fwd)


@_pypto_compressed_sparse_attention_bwd_op.register_fake
def _pypto_compressed_sparse_attention_bwd_fake(
    grad_output, q, window_keys, pool_keys, indices, sink, layout, window_size, scale
):
    return (
        *(torch.empty_like(x) for x in (q, window_keys, pool_keys)),
        sink.new_empty((q.shape[1],), dtype=torch.float32),
        q.new_empty((q.shape[0], 1, indices.shape[-1]), dtype=torch.float32),
    )


def _pypto_compressed_sparse_attention_setup_context(ctx, inputs, output):
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(*inputs[:6])
    ctx.window_size, ctx.scale, edge = inputs[6:]
    ctx.has_teacher = edge is not None


def _pypto_compressed_sparse_attention_autograd_bwd(ctx, grad_output, grad_lse):
    if grad_output is None:
        return (None,) * 9
    dq, dwindow, dpool, dsink, teacher = _pypto_compressed_sparse_attention_bwd_op(
        grad_output, *ctx.saved_tensors, ctx.window_size, ctx.scale
    )
    return dq, dwindow, dpool, None, dsink, None, None, None, teacher if ctx.has_teacher else None


_pypto_compressed_sparse_attention_fwd_op.register_autograd(
    _pypto_compressed_sparse_attention_autograd_bwd, setup_context=_pypto_compressed_sparse_attention_setup_context
)


def pypto_compressed_sparse_attention_fwd(
    q, window_keys, pool_keys, indices, sink, layout, window_size, scale, *, teacher_edge=None
):
    """Return BF16 output and FP32 LSE, routing unscaled teacher mass through the optional gradient edge."""
    return _pypto_compressed_sparse_attention_fwd_op(
        q, window_keys, pool_keys, indices, sink, layout, int(window_size), float(scale), teacher_edge
    )
