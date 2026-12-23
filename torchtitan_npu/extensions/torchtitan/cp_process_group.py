# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Separate CP communication from DP and FSDP communication.

The 1-D CP mesh exposed by ``ParallelDims`` and the CP axis of the registered
dense SPMD mesh are backed by a dedicated HCCL process group while keeping
FSDP, DP, TP, loss, and storage meshes on their original process groups.
"""

from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING, Any, cast

import torch.distributed as dist

from torchtitan_npu.extensions.torchtitan.ep_process_group import (
    register_dense_mesh_transform,
)

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh

logger = logging.getLogger(__name__)

_CP_MESHES: dict[Any, DeviceMesh] = {}
_DENSE_MESHES: dict[Any, DeviceMesh] = {}
_FSDP_STORAGE_AXES = frozenset({"dp_shard", "fsdp"})


def _is_unsupported_backend(group: Any) -> bool:
    return dist.is_initialized() and str(dist.get_backend(group)).lower() != "hccl"


def _cp_cache_key(source_group: Any) -> Any:
    if dist.is_initialized() and isinstance(source_group, dist.ProcessGroup):
        ranks = tuple(dist.get_process_group_ranks(source_group))
        return (id(dist.group.WORLD), ranks)
    return source_group.group_name


def _dense_cache_key(dense_mesh: DeviceMesh) -> Any:
    mesh_dim_names = getattr(dense_mesh, "mesh_dim_names", None)
    dim_group_names = tuple(dense_mesh._dim_group_names)
    if dist.is_initialized():
        return (id(dist.group.WORLD), mesh_dim_names, dim_group_names)
    return (mesh_dim_names, dim_group_names)


def _fsdp_group_names(parallel_dims: Any) -> set[str]:
    """Collect process group names bound to FSDP storage meshes."""
    names: set[str] = set()
    global_meshes = getattr(parallel_dims, "_global_meshes", None)
    if isinstance(global_meshes, dict):
        dense_storage = global_meshes.get("dense")
        if dense_storage is not None:
            names.update(getattr(dense_storage, "_dim_group_names", ()))
    single_axis = getattr(parallel_dims, "_single_axis_meshes", None)
    if isinstance(single_axis, dict):
        for axis in _FSDP_STORAGE_AXES:
            mesh = single_axis.get(axis)
            if mesh is not None:
                names.update(getattr(mesh, "_dim_group_names", ()))
    return names


def _is_reusable_isolated_cp_group(
    source_group: Any,
    avoid_group_names: set[str] | None,
) -> bool:
    """Return True when ``source_group`` is already isolated from WORLD and FSDP."""
    if avoid_group_names is None or not dist.is_initialized():
        return False
    world_group = dist.group.WORLD
    if source_group is world_group:
        return False
    if world_group is not None and getattr(source_group, "group_name", None) == getattr(
        world_group, "group_name", None
    ):
        return False
    return source_group.group_name not in avoid_group_names


def _should_replace_spmd_cp_axes(mesh_dim_names: Any) -> bool:
    return mesh_dim_names is not None and "cp" in mesh_dim_names and _FSDP_STORAGE_AXES.isdisjoint(mesh_dim_names)


def _create_separate_cp_mesh(cp_mesh: DeviceMesh) -> DeviceMesh:
    from torch_npu._C._distributed_c10d import (  # pyrefly: ignore[missing-import]
        ProcessGroupHCCL,
    )

    return cp_mesh._unflatten(
        0,
        (cp_mesh.size(),),
        ("cp",),
        backend_override={"cp": ProcessGroupHCCL.Options()},
    )


def _warm_spmd_mesh_axis(cp_mesh: DeviceMesh) -> None:
    """Convert a new CP PG before it can be observed by ``torch.compile``."""
    group = cp_mesh.get_group()
    if isinstance(group, dist.ProcessGroup):
        import spmd_types as spmd

        spmd.MeshAxis.of(group)


def _separate_cp_mesh(
    cp_mesh: DeviceMesh | None,
    *,
    avoid_group_names: set[str] | None = None,
) -> DeviceMesh | None:
    """Return a CP-axis mesh backed by an HCCL PG isolated from DP/FSDP."""
    if cp_mesh is None or cp_mesh.size() <= 1:
        return cp_mesh

    source_group = cp_mesh.get_group()
    if _is_unsupported_backend(source_group):
        return cp_mesh
    if any(mesh is cp_mesh for mesh in _CP_MESHES.values()):
        return cp_mesh

    cache_key = _cp_cache_key(source_group)
    if cache_key in _CP_MESHES:
        return _CP_MESHES[cache_key]

    if _is_reusable_isolated_cp_group(source_group, avoid_group_names):
        _warm_spmd_mesh_axis(cp_mesh)
        _CP_MESHES[cache_key] = cp_mesh
        logger.info(
            "Reusing isolated CP process group: group=%s",
            source_group.group_name,
        )
        return cp_mesh

    separate_mesh = _create_separate_cp_mesh(cp_mesh)
    _warm_spmd_mesh_axis(separate_mesh)
    _CP_MESHES[cache_key] = separate_mesh
    logger.info(
        "Created dedicated CP process group: source=%s dedicated=%s",
        source_group.group_name,
        separate_mesh.get_group().group_name,
    )
    return separate_mesh


def _replace_dense_cp_mesh(dense_mesh: DeviceMesh) -> DeviceMesh:
    """Return ``dense_mesh`` with its CP axis using the isolated CP PG."""
    mesh_dim_names = getattr(dense_mesh, "mesh_dim_names", None)
    if mesh_dim_names is None or "cp" not in mesh_dim_names:
        return dense_mesh

    source_cp_mesh = dense_mesh["cp"]
    dense_key = _dense_cache_key(dense_mesh)
    cached = _DENSE_MESHES.get(dense_key)
    if cached is not None:
        return cached

    separate_cp_mesh = _separate_cp_mesh(source_cp_mesh)
    if separate_cp_mesh is None:
        return dense_mesh

    cp_index = mesh_dim_names.index("cp")
    if separate_cp_mesh._dim_group_names[0] == dense_mesh._dim_group_names[cp_index]:
        return dense_mesh

    # DeviceMesh does not expose a public API for swapping one dimension's
    # process group.  Copying the mesh and its private group-name table keeps
    # DP/TP axes unchanged while reusing the already-resolved CP PG.
    separate_dense_mesh = copy.copy(dense_mesh)
    separate_dense_mesh._dim_group_names = list(dense_mesh._dim_group_names)
    separate_dense_mesh._dim_group_names[cp_index] = separate_cp_mesh._dim_group_names[0]
    _DENSE_MESHES[dense_key] = separate_dense_mesh
    return separate_dense_mesh


def _patch_parallel_dims_build_mesh() -> None:
    """Align ``ParallelDims`` CP and SPMD dense meshes on the isolated CP PG."""
    import torchtitan.distributed.parallel_dims as parallel_dims

    original = parallel_dims.ParallelDims.build_mesh

    def patched(self, *args, **kwargs):
        world_mesh = original(self, *args, **kwargs)
        cp_mesh = self._single_axis_meshes.get("cp")
        if cp_mesh is None or cp_mesh.size() <= 1 or _is_unsupported_backend(cp_mesh.get_group()):
            return world_mesh

        separate_cp_mesh = _separate_cp_mesh(cp_mesh, avoid_group_names=_fsdp_group_names(self))
        if separate_cp_mesh is None:
            return world_mesh

        replaced_by_id: dict[int, DeviceMesh] = {}
        if separate_cp_mesh is not cp_mesh:
            self._single_axis_meshes["cp"] = separate_cp_mesh
            replaced_by_id[id(cp_mesh)] = separate_cp_mesh

        global_meshes = getattr(self, "_global_meshes", None)
        if isinstance(global_meshes, dict) and "spmd_dense_for_fwdbwd" in global_meshes:
            fwdbwd_mesh = global_meshes["spmd_dense_for_fwdbwd"]
            replaced_fwdbwd = _replace_dense_cp_mesh(fwdbwd_mesh)
            if replaced_fwdbwd is not fwdbwd_mesh:
                global_meshes["spmd_dense_for_fwdbwd"] = replaced_fwdbwd
                replaced_by_id[id(fwdbwd_mesh)] = replaced_fwdbwd

        multi_axis_meshes = getattr(self, "_multi_axis_meshes", None)
        if isinstance(multi_axis_meshes, dict):
            for key, mesh in list(multi_axis_meshes.items()):
                if not _should_replace_spmd_cp_axes(getattr(mesh, "mesh_dim_names", key)):
                    continue
                replaced_multi = _replace_dense_cp_mesh(mesh)
                if replaced_multi is not mesh:
                    multi_axis_meshes[key] = replaced_multi
                    replaced_by_id[id(mesh)] = replaced_multi

        spmd_meshes = getattr(self, "_spmd_meshes", None)
        if isinstance(spmd_meshes, list):
            new_spmd_meshes = []
            for mesh in spmd_meshes:
                if id(mesh) in replaced_by_id:
                    new_spmd_meshes.append(replaced_by_id[id(mesh)])
                elif _should_replace_spmd_cp_axes(getattr(mesh, "mesh_dim_names", None)):
                    new_spmd_meshes.append(_replace_dense_cp_mesh(mesh))
                else:
                    new_spmd_meshes.append(mesh)
            self._spmd_meshes = new_spmd_meshes

        return world_mesh

    cast("Any", parallel_dims.ParallelDims).build_mesh = patched


register_dense_mesh_transform(_replace_dense_cp_mesh)
_patch_parallel_dims_build_mesh()
