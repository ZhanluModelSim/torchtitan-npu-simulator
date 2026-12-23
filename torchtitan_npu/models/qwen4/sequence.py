# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import torch
from torch.distributed import _functional_collectives as funcol
from torch.distributed.tensor import DeviceMesh


def gather_sequence(tensor: torch.Tensor, mesh: DeviceMesh, dim: int = 1) -> torch.Tensor:
    return funcol.all_gather_single(tensor.contiguous(), dim, mesh)


@dataclass(frozen=True, slots=True)
class SequenceMetadata:
    """Contiguous CP geometry and the packed document boundaries for one forward."""

    positions: torch.Tensor
    start: int
    local_length: int
    mesh: DeviceMesh | None
    reset: torch.Tensor | None = None
    segments: torch.Tensor | None = None
    document_starts: tuple[tuple[int, ...], ...] | None = None
    cu_seqlens: torch.Tensor | None = None
    cu_seqlens_cpu: torch.Tensor | None = None

    @classmethod
    def build(cls, tokens, positions, mesh, *, need_starts, need_offsets):
        batch, length = tokens.shape
        start = 0 if mesh is None else mesh.get_local_rank() * length
        full_length = length if mesh is None else mesh.size() * length
        if positions is None:
            full_positions = torch.arange(full_length, device=tokens.device).expand(batch, -1)
            return cls(full_positions, start, length, mesh)
        if positions.shape != tokens.shape:
            raise ValueError("positions must have the same [batch, sequence] shape as tokens")
        full_positions = positions if mesh is None else gather_sequence(positions, mesh)
        reset = full_positions == 0
        cu, cu_cpu = None, None
        if need_offsets:
            # Each batch row starts an independent sequence, including the
            # case where positions supplied by a caller do not start at zero.
            starts = reset.clone()
            starts[:, 0] = True
            offsets = starts.flatten().nonzero().flatten()
            cu = torch.cat((offsets, offsets.new_tensor([starts.numel()])))
            cu_cpu = cu.cpu()
        document_starts = None
        if need_starts:
            # PLE and the reference GDN use the same boundaries as FLA.
            offsets_cpu = cu_cpu[:-1] if cu_cpu is not None else reset.flatten().nonzero().flatten().cpu()
            rows = [[] for _ in range(batch)]
            for offset in offsets_cpu.tolist():
                row, column = divmod(offset, full_length)
                if column:
                    rows[row].append(column)
            if not any(rows):
                return cls(full_positions, start, length, mesh)
            document_starts = tuple(tuple(row) for row in rows)
        return cls(full_positions, start, length, mesh, reset, reset.long().cumsum(1), document_starts, cu, cu_cpu)

    @property
    def local_positions(self):
        start = self.start
        end = start + self.local_length
        return self.positions[:, start:end]

    def document_window(self, start: int, length: int) -> tuple[torch.Tensor | None, int]:
        """Return segment IDs and the maximum interior boundary count in a PLE window."""
        if self.document_starts is None or self.segments is None:
            return None, 0
        end = start + length
        gaps = max(bisect_left(row, end) - bisect_right(row, start) for row in self.document_starts)
        return self.segments[:, start:end] if gaps else None, gaps
