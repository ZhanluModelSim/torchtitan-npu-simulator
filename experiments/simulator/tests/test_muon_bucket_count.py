# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import pytest
import torch
from torchtitan.distributed.flex_shard import BucketConfig, dist_muon
from torchtitan.distributed.flex_shard.dist_muon import DistMuon
from torchtitan_simulator.compat.muon import install_meta_muon
from torchtitan_simulator.compat.patches import PatchScope
from torchtitan_simulator.config import SimulationConfig
from torchtitan_simulator.runner import simulate


@pytest.mark.parametrize(
    "device, expected",
    [
        ("cpu", (("attention", ("attention.*",)), ("mlp", ("mlp.*",)))),
        ("meta", (("all", ("*",)),)),
    ],
    ids=["native-config", "simulator-default"],
)
def test_muon_bucket_binding_selects_policy_by_layout_device(device, expected):
    configs = (
        BucketConfig(name="attention", patterns=("attention.*",)),
        BucketConfig(name="mlp", patterns=("mlp.*",)),
    )
    layouts = tuple(
        SimpleNamespace(fqn=fqn, param=torch.empty((2, 2), device=device), storage_is_compute_ready=True)
        for fqn in ("attention.weight", "mlp.weight")
    )
    original_bind = dist_muon._bind_bucket_configs

    with PatchScope() as scope:
        install_meta_muon(scope)
        specs = dist_muon._bind_bucket_configs(
            configs,
            layouts,
            get_fqn=lambda layout: layout.fqn,
            get_storage_dtensor=lambda layout: layout.param,
            requires_redistribution=lambda layout: not layout.storage_is_compute_ready,
            get_redistribution_storage_mesh_axis=lambda _: None,
        )

    assert tuple((spec.name, spec.patterns) for spec in specs) == expected
    assert dist_muon._bind_bucket_configs is original_bind


@pytest.mark.parametrize(
    "ep, count, expected",
    [
        (1, None, ("all",)),
        (2, None, ("bucket_1", "bucket_2")),
        (1, 1, ("all",)),
        (1, 3, ("bucket_1", "bucket_2", "bucket_3")),
        (2, 2, ("bucket_1", "bucket_2")),
    ],
    ids=["default-single", "default-two-transport-groups", "explicit-single", "explicit-three", "explicit-two"],
)
def test_configured_muon_count_builds_nonempty_native_plans(monkeypatch, ep, count, expected):
    original = DistMuon._initialize_plan
    observed = []

    def initialize_plan(optimizer, layouts):
        original(optimizer, layouts)
        observed.append(tuple(spec.name for spec in optimizer._specs))
        assert len(optimizer._bucket_plans) == len(expected)

    monkeypatch.setattr(DistMuon, "_initialize_plan", initialize_plan)
    simulate(
        SimulationConfig(
            optimizer_name="Muon", muon_ns_steps=1, muon_bucket_count=count, world_size=8, expert_parallel_degree=ep
        )
    )
    assert observed == [expected]


def test_muon_bucket_count_cannot_merge_distinct_transport_groups():
    with pytest.raises(ValueError, match="too small for 2 distinct transport groups"):
        simulate(
            SimulationConfig(
                optimizer_name="Muon", muon_ns_steps=1, muon_bucket_count=1, world_size=8, expert_parallel_degree=2
            )
        )
