# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Row ownership and streamed full-vocabulary loss on the existing FSDP mesh."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import torch
from torch.distributed import _functional_collectives as funcol
from torch.nn import functional as F
from torchtitan.components.loss import IGNORE_INDEX

if TYPE_CHECKING:
    from collections.abc import Iterator

    from torch.distributed.device_mesh import DeviceMesh


def _reduce_replica_grad(grad: torch.Tensor, mesh: DeviceMesh) -> torch.Tensor:
    return funcol.all_reduce(grad.contiguous(), "sum", mesh)


class _ReplicaGrad(torch.autograd.Function):
    """Each replica routes its own requests. Sum the resulting gradient on matching owners."""

    @staticmethod
    def forward(*args: Any, **kwargs: Any) -> torch.Tensor:
        ctx, local, mesh, reduce_dtype = cast("tuple[Any, torch.Tensor, DeviceMesh, torch.dtype]", args)
        ctx.mesh = mesh
        ctx.reduce_dtype = reduce_dtype
        return local

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, None, None]:
        grad = cast("torch.Tensor", grad_outputs[0])
        return _reduce_replica_grad(grad.to(ctx.reduce_dtype), ctx.mesh).to(grad.dtype), None, None


def local_weight(weight, reduce_dtype):
    mesh = weight.device_mesh
    local = weight.to_local()
    return _ReplicaGrad.apply(local, mesh["dp_replicate"], reduce_dtype) if mesh.ndim == 2 else local


def _exchange(tensor, mesh, sends, receives):
    return funcol.all_to_all_single(tensor, receives, sends, mesh)


def _route_ids(flat, destinations, mesh, valid_owners):
    counts = torch.bincount(destinations, minlength=mesh.size())
    incoming = funcol.all_to_all_single(counts, None, None, mesh)
    order = torch.argsort(destinations)
    sends, receives = counts.tolist(), incoming.tolist()
    ids = _exchange(flat.index_select(0, order), mesh, sends, receives)
    return ids, sends, receives, order


def lookup_rows(weight: torch.Tensor, ids: torch.Tensor, vocab: int, meshes: tuple[DeviceMesh, ...]) -> torch.Tensor:
    """Route requests along the axes of [efsdp, ep], then invert each permutation."""
    flat = ids.reshape(-1)
    routes = []
    world = math.prod(mesh.size() for mesh in meshes)
    rows_per_rank = (vocab + world - 1) // world
    owners = (vocab + rows_per_rank - 1) // rows_per_rank
    stride = rows_per_rank
    for mesh in meshes:
        destinations = (flat // stride) % mesh.size()
        flat, sends, receives, order = _route_ids(flat, destinations, mesh, min(owners, mesh.size()))
        routes.append((mesh, sends, receives, order))
        # Only owners matching this axis coordinate remain reachable.
        owners = (owners + mesh.size() - 1 - mesh.get_local_rank()) // mesh.size()
        stride *= mesh.size()

    # Autograd routes row gradients back and sums repeated IDs on the owner.
    rows = F.embedding(flat % rows_per_rank, weight)
    for mesh, sends, receives, order in reversed(routes):
        rows = _exchange(rows, mesh, receives, sends).index_select(0, torch.argsort(order))
    return rows.view(*ids.shape, weight.size(1))


# Reassemble one band of each rank's contiguous vocabulary shard at a time.
# For 8192 ranks on 100T this gives 8 bands of 4 GiB each.
_VOCAB_BANDS = 8


def _gather_weight_band(part: torch.Tensor, mesh: DeviceMesh) -> torch.Tensor:
    return funcol.all_gather_single(part.contiguous(), 0, mesh)


def _bands(
    local: torch.Tensor, targets: torch.Tensor, vocab: int, mesh: DeviceMesh
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]:
    world = mesh.size()
    shard = (vocab + world - 1) // world
    step = (shard + _VOCAB_BANDS - 1) // _VOCAB_BANDS
    owner = targets // shard
    offset = targets % shard
    whole, tail = divmod(vocab, shard)
    for start in range(0, shard, step):
        width = min(step, shard - start)
        part = local[start : start + width]
        if part.size(0) < width:
            part = F.pad(part, (0, 0, 0, width - part.size(0)))
        # Last shard(s) may have fewer rows. Only the prefix of this band
        # contributes to the denominator and only valid rows receive gradients.
        valid = whole * width + min(width, max(0, tail - start))
        cols = (owner * width + offset - start).clamp(0, valid - 1)
        hit = (targets != IGNORE_INDEX) & (offset >= start) & (offset < start + width)
        block = _gather_weight_band(part, mesh)
        yield block[:valid], cols[:, None], hit, width
        del block


def _reduce_weight_grad(grad: torch.Tensor, mesh: DeviceMesh) -> torch.Tensor:
    return funcol.reduce_scatter_single(grad, "sum", 0, mesh)


class _ShardedCrossEntropy(torch.autograd.Function):
    """Accumulate log-normalizers over disjoint bands. Recompute one band per backward step."""

    @staticmethod
    def forward(*args: Any, **kwargs: Any) -> torch.Tensor:
        ctx, x, local, targets, vocab, mesh, reduce_dtype, mm_dtype = cast(
            "tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, int, DeviceMesh, torch.dtype, torch.dtype | None]",
            args,
        )
        # Gather BF16 weight bands, but keep online softmax and accumulated
        # input gradients in FP32 even when all three matrix products use BF16.
        mm_dtype = mm_dtype or x.dtype
        projected = x.to(mm_dtype)
        band_weight = local.to(mm_dtype)
        peak = x.new_full(targets.shape, -torch.inf)
        normalizer = x.new_zeros(targets.shape)
        selected = x.new_zeros(targets.shape)
        for block, cols, hit, _ in _bands(band_weight, targets, vocab, mesh):
            logits = F.linear(projected, block).float()
            # Online softmax. Rescale earlier contributions to the new
            # maximum before including this band in the same denominator.
            band_peak = logits.amax(dim=1)
            next_peak = torch.where(peak > band_peak, peak, band_peak)
            normalizer = normalizer * (peak - next_peak).exp() + (logits - next_peak[:, None]).exp().sum(dim=1)
            peak = next_peak
            selected = torch.where(hit, logits.gather(1, cols).squeeze(1), selected)
            del block, logits
        ctx.save_for_backward(x, local, targets, peak, normalizer)
        ctx.vocab = vocab
        ctx.mesh = mesh
        ctx.reduce_dtype = reduce_dtype
        ctx.mm_dtype = mm_dtype
        return (peak - selected + normalizer.log()).masked_fill(targets == IGNORE_INDEX, 0)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, None, None, None, None, None]:
        grad = cast("torch.Tensor", grad_outputs[0])
        x, local, targets, peak, normalizer = ctx.saved_tensors
        grad = grad.masked_fill(targets == IGNORE_INDEX, 0)
        dx = torch.zeros_like(x)
        shards: list[torch.Tensor] = []
        projected = x.to(ctx.mm_dtype)
        band_weight = local.to(ctx.mm_dtype)
        for block, cols, hit, width in _bands(band_weight, targets, ctx.vocab, ctx.mesh):
            probs = (F.linear(projected, block).float() - peak[:, None]).exp() / normalizer[:, None]
            probs.scatter_add_(1, cols, -hit.to(x.dtype)[:, None])
            dz = (probs * grad[:, None]).to(ctx.mm_dtype)
            dx = dx + (dz @ block).float()
            dw = (dz.T @ projected).to(ctx.reduce_dtype)
            padding = width * ctx.mesh.size() - dw.size(0)
            if padding:
                dw = F.pad(dw, (0, 0, 0, padding))
            shards.append(_reduce_weight_grad(dw, ctx.mesh).to(local.dtype))
            del block, probs, dz, dw
        return dx, torch.cat(shards)[: local.size(0)], None, None, None, None, None


def sharded_cross_entropy(head, states, targets):
    """Share each FSDP band between the main prediction and the MTP predictions."""
    flat_targets = [target.reshape(-1) for target in targets]
    mesh = head.weight.device_mesh
    losses = _ShardedCrossEntropy.apply(
        torch.cat([state.flatten(0, 1) for state in states]),
        local_weight(head.weight, head.vocab_reduce_dtype),
        torch.cat(flat_targets),
        head.out_features,
        mesh["fsdp"] if mesh.ndim == 2 else mesh,
        head.vocab_reduce_dtype,
        head.mm_dtype,
    )
    return losses.split([target.numel() for target in flat_targets])
