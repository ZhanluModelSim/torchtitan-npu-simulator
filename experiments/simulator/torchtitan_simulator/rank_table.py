# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Ordered, concurrent process groups from TorchTitan's global DeviceMesh views."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass
class RankTable:
    world_size: int
    dim_degrees: dict[str, int] = field(default_factory=dict)
    groups: dict[str, NDArray[np.int32]] = field(default_factory=dict)
    dim_by_group_name: dict[str, str] = field(default_factory=dict)
    axes: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def coordinates(self, rank: int) -> dict[str, int]:
        return {
            key: int(indices[0]) % matrix.shape[1]
            for key, matrix in self.groups.items()
            if (indices := np.flatnonzero(matrix == rank)).size
        }

    def annotations(self) -> dict[str, Any]:
        """Share read-only matrices across the plan and its graph projection."""
        return {
            "world_size": self.world_size,
            "dim_degrees": self.dim_degrees,
            "groups": self.groups,
            "axes": self.axes,
        }

    def to_dict(self) -> dict[str, Any]:
        """Materialize the legacy list representation only for explicit export."""
        coordinates: dict[str, dict[str, int]] = {str(rank): {} for rank in range(self.world_size)}
        for key, matrix in self.groups.items():
            for index, rank in enumerate(matrix.flat):
                coordinates[str(rank)][key] = index % matrix.shape[1]
        return {
            "world_size": self.world_size,
            "dim_degrees": dict(self.dim_degrees),
            "rank_coordinates": coordinates,
            "process_groups": {key: matrix.tolist() for key, matrix in self.groups.items()},
        }


def _matrix(mesh: NDArray[np.int32], axes: tuple[int, ...]) -> NDArray[np.int32]:
    # Keep all other axes in their native order. Flatten joint axes in caller order.
    width = 1
    for axis in axes:
        width *= mesh.shape[axis]
    ordered = np.moveaxis(mesh, axes, tuple(range(mesh.ndim - len(axes), mesh.ndim)))
    return np.frombuffer(ordered.tobytes(), dtype=np.int32).reshape(-1, width)


def build_rank_table(parallel_dims: Any) -> RankTable:
    """Build each layout once, retaining the framework's local process group names."""
    world_size = int(parallel_dims.world_size)
    if not 0 < world_size < 2**31:
        raise ValueError("Expected a positive int32 world size")
    table = RankTable(
        world_size,
        dim_degrees={
            name: int(getattr(parallel_dims, name)) for name in ("pp", "dp_replicate", "dp_shard", "cp", "tp", "ep")
        },
    )
    world = np.arange(world_size, dtype=np.int32)
    table.groups["world"] = _matrix(world, (0,))
    table.axes["world"] = ("world",)
    names: dict[str, set[str]] = {}
    meshes = parallel_dims._global_meshes

    for role, composite in meshes.items():
        dims = tuple(composite.mesh_dim_names or ())
        if not dims:
            continue
        for name in dims:
            try:
                group = composite[name].get_group()
            except (ValueError, RuntimeError, AttributeError):
                continue  # A disabled dimension may have no process group.
            names.setdefault(str(group.group_name), set()).add(name)
        # TorchTitan exposes loss_mesh as a local flattened slice. Its siblings
        # come from the dataloading mesh, including when TP is interleaved.
        if role == "loss" and "dataloading" in meshes:
            continue
        raw = composite.mesh.cpu().numpy()
        if (
            raw.ndim != len(dims)
            or raw.size != world_size
            or raw.dtype.kind not in "iu"
            or raw.min() < 0
            or raw.max() >= world_size
        ):
            raise ValueError(f"Invalid global rank mesh {role}")
        mesh = raw.astype(np.int32, copy=False)
        if not np.all(np.bincount(mesh.ravel(), minlength=world_size) == 1):
            raise ValueError(f"Duplicate ranks in mesh {role}")
        layouts: dict[str, tuple[str, ...]] = {dim: (dim,) for dim in dims}
        if role == "dataloading" and {"batch", "cp"} <= set(dims):
            layouts["loss_mesh"] = ("batch", "cp")
        if role == "dense" and {"dp_shard", "cp"} <= set(dims):
            layouts["fsdp"] = ("dp_shard", "cp")
        for key, axes in layouts.items():
            matrix = _matrix(mesh, tuple(dims.index(axis) for axis in axes))
            if key in table.groups:
                if not np.array_equal(table.groups[key], matrix):
                    raise ValueError(f"Conflicting global layouts for {key}")
                continue
            # Compound FSDP width includes CP. Keep the scheduler's original DP degree.
            if len(axes) == 1 or key == "loss_mesh":
                table.dim_degrees.setdefault(key, matrix.shape[1])
            if matrix.shape[1] == 1 and np.array_equal(matrix[:, 0], world):
                matrix = table.groups["world"].T
            # Different roles (e.g. FSDP and EFSDP) can have the exact same
            # ordered layout. Only share after comparing all concurrent rows.
            for existing in table.groups.values():
                if existing.shape == matrix.shape and np.array_equal(existing, matrix):
                    matrix = existing
                    break
            table.groups[key] = matrix
            table.axes[key] = axes

    table.dim_by_group_name = {name: next(iter(keys)) for name, keys in names.items() if len(keys) == 1}
    return table
