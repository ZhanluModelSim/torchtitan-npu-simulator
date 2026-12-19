# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset


def _projections(kind):
    if kind == "down_proj":
        return ("down_proj",)
    if kind == "gate_up_proj":
        return ("gate_proj", "up_proj")
    raise ValueError(f"Unsupported packed expert projection {kind}")


def unpack_experts(output, prefix, kind, weight):
    """Map a packed E×R×C table into individual HF matrices without a collective."""
    projections = _projections(kind)
    if weight.ndim != 3 or weight.shape[1] % len(projections):
        raise ValueError(f"Invalid shape for {prefix}.{kind}: {tuple(weight.shape)}")
    experts, rows, columns = weight.shape
    height = rows // len(projections)
    if not isinstance(weight, DTensor):
        for expert, matrix in enumerate(weight.unbind(0)):
            for projection, piece in zip(projections, matrix.chunk(len(projections)), strict=True):
                output[f"{prefix}.{expert}.{projection}.weight"] = piece
        return

    placements = weight.placements
    if placements[:-1] not in ((), (Replicate(),)) or not isinstance(placements[-1], (Shard, Replicate)):
        raise ValueError("Distributed packed expert checkpoints require an FSDP dimension with optional replication")
    local = weight.to_local().detach()
    shape, offsets = compute_local_shape_and_global_offset(weight.shape, weight.device_mesh, weight.placements)
    if local.device.type == "meta" or local.shape != shape:
        raise ValueError("Materialize the local packed expert shard before checkpoint loading or saving")
    expert_start, row_start, column_start = offsets
    for expert in range(experts):
        owned = expert_start <= expert < expert_start + shape[0]
        for block, projection in enumerate(projections):
            first, last = block * height, (block + 1) * height
            start = max(row_start, first)
            stop = min(row_start + shape[1], last)
            present = owned and start < stop and shape[2] > 0
            if present:
                local_start = start - row_start
                local_stop = stop - row_start
                part = local[expert - expert_start, local_start:local_stop, :]
            else:
                part = local.new_empty((0, 0))
            # DCP's CheckpointableTensor protocol maps this rank's storage
            # directly onto offsets in one logical HF expert projection.
            key = f"{prefix}.{expert}.{projection}.weight"
            part.__dict__.update(
                global_shape=(height, columns),
                global_offsets=((start - first, column_start),) if present else (),
                local_offsets=((0, 0),) if present else (),
                local_sizes=(tuple(part.shape),) if present else (),
                _qwen4_expert_weight=weight,
                _qwen4_expert_key=key,
            )
            output[key] = part


def pack_experts(state, prefix, kind, num_experts):
    """Recover the DCP-populated FSDP tensor, or pack ordinary HF tensors."""
    projections = _projections(kind)
    first_key = f"{prefix}.0.{projections[0]}.weight"
    weight = getattr(state[first_key], "_qwen4_expert_weight", None)
    matrices = []
    for expert in range(num_experts):
        parts = []
        for projection in projections:
            key = f"{prefix}.{expert}.{projection}.weight"
            part = state.pop(key)
            if getattr(part, "_qwen4_expert_weight", None) is not weight:
                raise ValueError(f"Mixed packed expert checkpoint views at {key}")
            if weight is None:
                parts.append(part)
            elif getattr(part, "_qwen4_expert_key", None) != key:
                raise ValueError(f"Misordered packed expert checkpoint view at {key}")
        if weight is None:
            matrices.append(parts[0] if len(parts) == 1 else torch.cat(parts, dim=0))
    if weight is not None:
        if weight.shape[0] != num_experts:
            raise ValueError(f"Expected {num_experts} experts in {prefix}.{kind}")
        return weight
    return torch.stack(matrices)
