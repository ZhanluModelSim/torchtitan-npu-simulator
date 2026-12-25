# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Ulysses exchange for A8 attention and recurrent operators with independent heads."""

import torch
from torch.distributed import DeviceMesh
from torch.distributed._functional_collectives import all_to_all_single
from torch.nn import functional as F


def _pad_heads(x: torch.Tensor, axis: int, degree: int) -> torch.Tensor:
    # KDA has 104 heads, so TP8 leaves 13 per rank. Dummy heads are independent
    # and are dropped before the output projection, including on the backward path.
    pad = -x.size(axis) % degree
    if not pad:
        return x
    return F.pad(x, (0, 0) * (x.ndim - axis - 1) + (0, pad))


def local_heads(x: torch.Tensor, mesh: DeviceMesh | None) -> torch.Tensor:
    """Take the CP-local heads of a replicated per-head parameter [H, ...]."""
    if mesh is None:
        return x
    padded = _pad_heads(x, 0, mesh.size())
    count = padded.size(0) // mesh.size()
    return padded.narrow(0, mesh.get_local_rank() * count, count)


def _exchange(x: torch.Tensor, mesh: DeviceMesh) -> torch.Tensor:
    # The leading dimension is the destination on send and the source on receive.
    received = all_to_all_single(x.reshape(-1, x.size(-1)).contiguous(), None, None, mesh)
    return received.view(x.shape)


def sequence_to_heads(x: torch.Tensor, mesh: DeviceMesh | None) -> torch.Tensor:
    """Exchange [B, S/CP, H, D] for [B, S, ceil(H/CP), D] in sequence order."""
    if mesh is None:
        return x
    padded = _pad_heads(x, 2, mesh.size())
    send = padded.unflatten(2, (mesh.size(), -1)).movedim(2, 0)
    return _exchange(send, mesh).movedim(0, 1).flatten(1, 2)


def heads_to_sequence(x: torch.Tensor, mesh: DeviceMesh | None, num_heads: int) -> torch.Tensor:
    """Undo sequence_to_heads and remove the padding before combining heads."""
    if mesh is None:
        return x
    if x.size(1) % mesh.size() or x.size(2) != (num_heads + mesh.size() - 1) // mesh.size():
        raise ValueError("A8 Ulysses reverse exchange requires a full sequence and a matching local head count")
    send = x.unflatten(1, (mesh.size(), -1)).movedim(1, 0)
    full = _exchange(send, mesh).movedim(0, 2).flatten(2, 3)
    return full if full.size(2) == num_heads else full.narrow(2, 0, num_heads)
