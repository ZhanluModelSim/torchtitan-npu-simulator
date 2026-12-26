# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import torch.distributed as dist
from torchtitan_simulator.capture.comm_events import (
    _group_name,
    _resolve_comm_ranks,
    _resolve_world_size,
    default_collective_context,
)


def test_functional_mesh_axis_resolves_actual_group_instead_of_tuple_length(monkeypatch):
    class Group:
        group_name = "expert-shard"

        def size(self):
            return 4

    group = Group()

    class Mesh:
        def get_group(self, axis):
            assert axis == "efsdp"
            return group

    monkeypatch.setattr(dist, "get_process_group_ranks", lambda pg: [8, 10, 12, 14] if pg is group else [])
    mesh_group = (Mesh(), "efsdp")
    # A default TP context must not overwrite an explicit expert-shard axis.
    with default_collective_context("tp", object()):
        assert _resolve_world_size(mesh_group) == 4
        assert _group_name(mesh_group) == "expert-shard"
        assert _resolve_comm_ranks(mesh_group) == [[8, 10, 12, 14]]
    assert _resolve_comm_ranks([8, 10, 12, 14]) == [[8, 10, 12, 14]]


def test_explicit_context_names_a_numeric_fake_dtensor_group(monkeypatch):
    class Group:
        group_name = "0"

        def size(self):
            return 2

    group = Group()
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda value: [0, 1] if value is group else [])
    monkeypatch.setattr(
        dist.distributed_c10d,
        "_resolve_process_group",
        lambda value: group if value == "0" else value,
    )
    with default_collective_context("cp", [0, 1]):
        assert _resolve_world_size(group) == 2
        assert _group_name(group) == "0"
        assert _resolve_comm_ranks(group) == [[0, 1]]
        assert _resolve_world_size("0") == 2
        assert _group_name("0") == "0"
        assert _resolve_comm_ranks("0") == [[0, 1]]
    # A real process group may itself carry the numeric fake name. Resolving
    # the explicit context target must never redirect back to itself.
    with default_collective_context("tp", group):
        assert _resolve_world_size(group) == 2
        assert _resolve_comm_ranks(group) == [[0, 1]]


def test_numeric_world_context_uses_the_same_effective_members_and_width(monkeypatch):
    class World:
        group_name = "0"

        def size(self):
            return 8

    world = World()
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=world))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist.distributed_c10d, "_resolve_process_group", lambda _: world)
    with default_collective_context("tp", [1, 3]):
        assert _group_name("0", use_context=False) == "0"
        assert _group_name("0") == "tp"
        assert _resolve_comm_ranks("0") == [[1, 3]]
        assert _resolve_world_size("0") == 2
