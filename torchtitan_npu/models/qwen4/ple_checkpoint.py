# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence

import torch
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset


def split_ple_weight(weight: torch.Tensor, num_parts: int) -> list[torch.Tensor]:
    """Expose HF row chunks as DCP CheckpointableTensor views of local FSDP storage."""
    rows, width = weight.shape
    if rows == 0 or num_parts <= 0:
        raise ValueError("PLE row count and physical part count must be positive")
    rows_per_part = (rows + num_parts - 1) // num_parts
    if (rows + rows_per_part - 1) // rows_per_part != num_parts:
        raise ValueError(f"torch.chunk would emit fewer than {num_parts} parts for {rows} PLE rows")

    if not isinstance(weight, DTensor):
        parts = list(weight.chunk(num_parts))
        for i, part in enumerate(parts):
            part.__dict__.update(_qwen4_ple_weight=weight, _qwen4_ple_index=(i, num_parts))
        return parts

    if weight.ndim != 2 or weight.placements not in ((Shard(0),), (Replicate(), Shard(0))):
        raise ValueError("Distributed PLE checkpointing requires row sharding with optional replication")
    local = weight.to_local().detach()
    if local.device.type == "meta":
        raise ValueError("Materialize local PLE storage before checkpoint loading or saving")
    shape, offsets = compute_local_shape_and_global_offset(weight.shape, weight.device_mesh, weight.placements)
    if local.shape != shape or len(offsets) != 2:
        raise ValueError("PLE local storage must match the FSDP mesh shard")
    local_start = offsets[0]
    local_end = local_start + local.size(0)
    parts = []
    for i, part_start in enumerate(range(0, rows, rows_per_part)):
        part_end = min(part_start + rows_per_part, rows)
        start, end = max(part_start, local_start), min(part_end, local_end)
        size = max(0, end - start)
        part = local.narrow(0, start - local_start if size else 0, size)
        # CheckpointableTensor is a structural protocol in PyTorch 2.14. Empty
        # tuples tell DCP this rank has no read/write request for this HF key.
        part.__dict__.update(
            global_shape=(part_end - part_start, width),
            global_offsets=((start - part_start, 0),) if size else (),
            local_offsets=((0, 0),) if size else (),
            local_sizes=((size, width),) if size else (),
            _qwen4_ple_weight=weight,
            _qwen4_ple_index=(i, num_parts),
        )
        parts.append(part)
    return parts


def restore_ple_weight(parts: Sequence[torch.Tensor]) -> torch.Tensor:
    """Return the table whose local storage the DCP HF reader populated in place."""
    if not parts:
        raise ValueError("Expected one or more PLE checkpoint tensors")
    weight = getattr(parts[0], "_qwen4_ple_weight", None)
    if weight is None:
        # from_hf may also receive independent safetensors instead of DCP views.
        return torch.cat(list(parts))
    for i, part in enumerate(parts):
        if getattr(part, "_qwen4_ple_weight", None) is not weight or getattr(part, "_qwen4_ple_index", None) != (
            i,
            len(parts),
        ):
            raise ValueError("Expected one complete ordered sequence of views from the same PLE table")
    return weight
