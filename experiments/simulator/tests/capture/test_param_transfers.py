# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Parameter offload fact capture: policy marking, scope selection, path derivation."""

import math
import types

import pytest
from torchtitan_simulator.capture.param_transfers import (
    _common_module_path,
    _policy_offloaded,
)
from torchtitan_simulator.compat.distributed import (
    _PARAM_OFFLOAD_GROUPS,
    apply_param_offload_scope,
    reset_param_offload_registry,
)


class _FakeParam:
    def __init__(self, name: str, offload: bool, marked: bool = False, pinned: bool = False):
        self.name = name
        self.offload_to_cpu = offload
        self.pin_memory = pinned
        self._simulator_policy_offload = marked


def test_policy_offloaded_uses_true_policy_mark_over_suppressed_flag():
    # The capture-time suppression patch flips offload_to_cpu off inside its
    # window but marks the true policy state; observers must stay accurate.
    marked_only = _FakeParam("a", offload=False, marked=True)
    plain = _FakeParam("b", offload=False)
    streaming = _FakeParam("c", offload=True)
    assert _policy_offloaded([marked_only, plain, streaming]) == [marked_only, streaming]
    assert _policy_offloaded([plain]) == []


def test_common_module_path_extracts_shared_prefix():
    assert _common_module_path(["layers.0.attn.q", "layers.0.attn.k", "layers.0.mlp"]) == "layers.0"
    assert _common_module_path(["layers.0", "layers.1"]) == "layers"
    # A single fqn without a dot keeps its whole name as the layer.
    assert _common_module_path(["head"]) == "head"
    assert _common_module_path(["embed", "head.attn"]) == "embed"


def _register(groups: int, params_per_group: int = 2):
    for index in range(groups):
        _PARAM_OFFLOAD_GROUPS.append(
            types.SimpleNamespace(
                fsdp_params=[_FakeParam(f"g{index}.p{slot}", True, pinned=True) for slot in range(params_per_group)]
            )
        )


def test_scope_all_keeps_every_group_streaming():
    _register(3)
    result = apply_param_offload_scope("all")
    assert result == {"param_offload_scope": "all"}
    assert _PARAM_OFFLOAD_GROUPS == []


def test_scope_fraction_keeps_earliest_ceil_share_streaming():
    _register(4)
    result = apply_param_offload_scope(0.5)
    # ceil(0.5 * 4) = 2 earliest groups keep their streaming policy; the rest
    # flip back to device residency exactly like the suppression patch does.
    assert result["param_offload_scope"] == 0.5
    assert result["param_offload_groups"] == 4
    assert result["param_offload_deselected_params"] == 4
    assert _PARAM_OFFLOAD_GROUPS == []


def test_scope_ratio_one_keeps_everything_and_rounds_up():
    _register(3, params_per_group=1)
    result = apply_param_offload_scope(0.34)
    # ceil(0.34 * 3) = 2 groups stay streaming, the remaining one flips off.
    assert result["param_offload_deselected_params"] == 1
    assert math.ceil(0.34 * 3) == 2


def test_scope_without_registered_groups_is_rejected():
    with pytest.raises(RuntimeError, match="No FSDP groups registered"):
        apply_param_offload_scope(0.5)


def test_registry_reset_clears_between_sessions():
    _register(1)
    reset_param_offload_registry()
    assert _PARAM_OFFLOAD_GROUPS == []
