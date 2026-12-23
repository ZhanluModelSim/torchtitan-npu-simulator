# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def cp_process_group():
    """Load the extension without importing the NPU package bootstrap."""
    dense_transforms = []
    ep_process_group = types.ModuleType("torchtitan_npu.extensions.torchtitan.ep_process_group")
    ep_process_group.register_dense_mesh_transform = lambda fn: (
        dense_transforms.append(fn) if fn not in dense_transforms else None
    )

    parallel_dims = types.ModuleType("torchtitan.distributed.parallel_dims")

    class ParallelDims:
        def __init__(self, single_axis_meshes, spmd_meshes=None, global_meshes=None, multi_axis_meshes=None):
            self._single_axis_meshes = dict(single_axis_meshes)
            self._spmd_meshes = list(spmd_meshes or [])
            self._global_meshes = dict(global_meshes or {})
            self._multi_axis_meshes = dict(multi_axis_meshes or {})

        def build_mesh(self):
            return "world"

    parallel_dims.ParallelDims = ParallelDims

    modules = {
        "torchtitan": types.ModuleType("torchtitan"),
        "torchtitan.distributed": types.ModuleType("torchtitan.distributed"),
        "torchtitan.distributed.parallel_dims": parallel_dims,
        "torchtitan_npu": types.ModuleType("torchtitan_npu"),
        "torchtitan_npu.extensions": types.ModuleType("torchtitan_npu.extensions"),
        "torchtitan_npu.extensions.torchtitan": types.ModuleType("torchtitan_npu.extensions.torchtitan"),
        "torchtitan_npu.extensions.torchtitan.ep_process_group": ep_process_group,
    }
    previous = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    path = Path(__file__).resolve().parents[4] / "torchtitan_npu" / "extensions" / "torchtitan" / "cp_process_group.py"
    spec = importlib.util.spec_from_file_location("cp_process_group_test_impl", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module._dense_transforms = dense_transforms
    module._ParallelDims = ParallelDims
    yield module
    sys.modules.pop(spec.name, None)
    for name, prev in previous.items():
        if prev is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = prev


class _FakeMesh:
    def __init__(self, group, size=2):
        self._group = group
        self._size = size
        self._dim_group_names = [group.group_name]

    def size(self):
        return self._size

    def get_group(self):
        return self._group


class _FakeDenseMesh:
    def __init__(self, mesh_dim_names, group_names, cp_size=2):
        self.mesh_dim_names = tuple(mesh_dim_names)
        self._dim_group_names = list(group_names)
        self._cp_size = cp_size

    def __getitem__(self, mesh_dim_name):
        idx = self.mesh_dim_names.index(mesh_dim_name)
        return _FakeMesh(
            SimpleNamespace(group_name=self._dim_group_names[idx]), self._cp_size if mesh_dim_name == "cp" else 2
        )

    def get_group(self, mesh_dim):
        return SimpleNamespace(group_name=self._dim_group_names[self.mesh_dim_names.index(mesh_dim)])


@pytest.fixture(autouse=True)
def _reset_registry(cp_process_group):
    cp_meshes = cp_process_group._CP_MESHES.copy()
    dense_meshes = cp_process_group._DENSE_MESHES.copy()
    cp_process_group._CP_MESHES.clear()
    cp_process_group._DENSE_MESHES.clear()
    yield
    cp_process_group._CP_MESHES.clear()
    cp_process_group._DENSE_MESHES.clear()
    cp_process_group._CP_MESHES.update(cp_meshes)
    cp_process_group._DENSE_MESHES.update(dense_meshes)


def test_skips_cp1_non_hccl_and_caches_warmed_dedicated_mesh(cp_process_group, monkeypatch):
    cp1_mesh = _FakeMesh(SimpleNamespace(group_name="cp1"), size=1)
    assert cp_process_group._separate_cp_mesh(cp1_mesh) is cp1_mesh

    non_hccl = _FakeMesh(SimpleNamespace(group_name="gloo"))
    monkeypatch.setattr(cp_process_group, "_is_unsupported_backend", lambda group: True)
    assert cp_process_group._separate_cp_mesh(non_hccl) is non_hccl

    source = _FakeMesh(SimpleNamespace(group_name="source"))
    dedicated = _FakeMesh(SimpleNamespace(group_name="dedicated"))
    created, warmed = [], []
    monkeypatch.setattr(cp_process_group, "_is_unsupported_backend", lambda group: False)
    monkeypatch.setattr(cp_process_group, "_warm_spmd_mesh_axis", warmed.append)
    monkeypatch.setattr(cp_process_group, "_create_separate_cp_mesh", lambda m: (created.append(m), dedicated)[1])

    assert cp_process_group._separate_cp_mesh(source) is dedicated
    assert cp_process_group._separate_cp_mesh(source) is dedicated
    assert cp_process_group._separate_cp_mesh(dedicated) is dedicated
    assert created == [source]
    assert warmed == [dedicated]


def test_replace_dense_cp_mesh_updates_only_cp_axis_and_is_idempotent(cp_process_group, monkeypatch):
    assert cp_process_group._dense_transforms == [cp_process_group._replace_dense_cp_mesh]
    cp1_dense = _FakeDenseMesh(("dp", "cp", "tp"), ("dp-0", "cp-1", "tp-0"), cp_size=1)
    assert cp_process_group._replace_dense_cp_mesh(cp1_dense) is cp1_dense

    source = _FakeDenseMesh(("dp", "cp", "tp"), ("dp-0", "cp-0", "tp-0"))
    dedicated = _FakeMesh(SimpleNamespace(group_name="cp-dedicated"))
    monkeypatch.setattr(cp_process_group, "_is_unsupported_backend", lambda group: False)
    monkeypatch.setattr(cp_process_group, "_create_separate_cp_mesh", lambda m: dedicated)

    replaced = cp_process_group._replace_dense_cp_mesh(source)
    assert replaced is not source
    assert (
        replaced.get_group("dp").group_name,
        replaced.get_group("cp").group_name,
        replaced.get_group("tp").group_name,
    ) == (
        "dp-0",
        "cp-dedicated",
        "tp-0",
    )
    assert cp_process_group._replace_dense_cp_mesh(source) is replaced
    assert cp_process_group._replace_dense_cp_mesh(replaced) is replaced


def test_build_mesh_syncs_spmd_dense_and_preserves_fsdp_storage(cp_process_group, monkeypatch):
    cp_single = _FakeMesh(SimpleNamespace(group_name="0"))
    dense_storage = _FakeDenseMesh(
        ("pp", "dp_replicate", "dp_shard", "cp", "tp"), ("pp-0", "rep-0", "shard-0", "fsdp-cp", "tp-0")
    )
    fwdbwd = _FakeDenseMesh(("dp", "cp", "tp"), ("dp-0", "fwdbwd-cp", "tp-0"))
    dp_cp = _FakeDenseMesh(("dp", "cp"), ("dp-0", "fwdbwd-cp"))
    fsdp_multi = _FakeDenseMesh(("dp_shard", "cp"), ("shard-0", "fsdp-cp"))
    ep_mesh = _FakeMesh(SimpleNamespace(group_name="ep-0"))
    dedicated = _FakeMesh(SimpleNamespace(group_name="cp-dedicated"))
    created = []

    monkeypatch.setattr(cp_process_group, "_is_unsupported_backend", lambda group: False)
    monkeypatch.setattr(cp_process_group, "_cp_cache_key", lambda group: (123, (0, 1)))
    monkeypatch.setattr(cp_process_group, "_create_separate_cp_mesh", lambda m: (created.append(m), dedicated)[1])

    pd = cp_process_group._ParallelDims(
        {"cp": cp_single},
        spmd_meshes=[dp_cp, ep_mesh],
        global_meshes={"dense": dense_storage, "spmd_dense_for_fwdbwd": fwdbwd},
        multi_axis_meshes={("dp", "cp"): dp_cp, ("dp_shard", "cp"): fsdp_multi},
    )
    assert pd.build_mesh() == "world"
    assert created == [cp_single]
    assert pd._single_axis_meshes["cp"] is dedicated
    assert pd._global_meshes["spmd_dense_for_fwdbwd"].get_group("cp").group_name == "cp-dedicated"
    assert pd._multi_axis_meshes[("dp", "cp")].get_group("cp").group_name == "cp-dedicated"
    assert pd._spmd_meshes == [pd._multi_axis_meshes[("dp", "cp")], ep_mesh]
    assert pd._global_meshes["dense"] is dense_storage
    assert pd._multi_axis_meshes[("dp_shard", "cp")] is fsdp_multi


def test_subworld_cp_reuses_isolated_pg_and_creates_on_fsdp_collision(cp_process_group, monkeypatch):
    world = SimpleNamespace(group_name="0")
    monkeypatch.setattr(cp_process_group.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(cp_process_group.dist, "group", SimpleNamespace(WORLD=world))
    monkeypatch.setattr(cp_process_group, "_is_unsupported_backend", lambda group: False)
    monkeypatch.setattr(cp_process_group, "_cp_cache_key", lambda group: (id(world), (0, 1)))

    # Isolated sub-world CP group: reuse without creating an extra PG.
    cp_reused = _FakeMesh(SimpleNamespace(group_name="dataloading-cp"))
    dense_storage = _FakeDenseMesh(("dp_shard", "cp"), ("shard-0", "fsdp-cp"))
    fwdbwd = _FakeDenseMesh(("dp", "cp", "tp"), ("dp-0", "fwdbwd-cp", "tp-0"))
    dp_cp = _FakeDenseMesh(("dp", "cp"), ("dp-0", "fwdbwd-cp"))
    warmed = []
    monkeypatch.setattr(cp_process_group, "_warm_spmd_mesh_axis", warmed.append)
    monkeypatch.setattr(
        cp_process_group,
        "_create_separate_cp_mesh",
        lambda m: (_ for _ in ()).throw(AssertionError("unexpected extra PG")),
    )
    pd = cp_process_group._ParallelDims(
        {"cp": cp_reused},
        spmd_meshes=[dp_cp],
        global_meshes={"dense": dense_storage, "spmd_dense_for_fwdbwd": fwdbwd},
        multi_axis_meshes={("dp", "cp"): dp_cp},
    )
    pd.build_mesh()
    assert warmed == [cp_reused]
    assert pd._single_axis_meshes["cp"] is cp_reused
    assert pd._global_meshes["spmd_dense_for_fwdbwd"].get_group("cp").group_name == "dataloading-cp"
    assert pd._spmd_meshes[0] is pd._multi_axis_meshes[("dp", "cp")]

    # Collision with FSDP storage group: create a dedicated CP PG.
    cp_process_group._CP_MESHES.clear()
    cp_process_group._DENSE_MESHES.clear()
    shared = _FakeMesh(SimpleNamespace(group_name="fsdp-cp"))
    dedicated = _FakeMesh(SimpleNamespace(group_name="cp-dedicated"))
    created = []
    monkeypatch.setattr(cp_process_group, "_create_separate_cp_mesh", lambda m: (created.append(m), dedicated)[1])
    pd_collide = cp_process_group._ParallelDims(
        {"cp": shared},
        spmd_meshes=[shared],
        global_meshes={"dense": dense_storage},
    )
    pd_collide.build_mesh()
    assert created == [shared]
    assert pd_collide._single_axis_meshes["cp"] is dedicated
    assert pd_collide._spmd_meshes == [dedicated]
