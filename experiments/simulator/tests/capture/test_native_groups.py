# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native SAC occurrence and optimizer group behavior on deterministic CPU tensors."""

import pytest
import torch
from torchtitan_simulator.capture.stream_groups import (
    inventory,
    partition_adamw,
    selected,
    validate_groups,
)
from torchtitan_simulator.selective_ac import SimulatorSelectiveAC
from torchtitan_simulator.selective_offload import strict_actions


def rules():
    return {
        "strict": True,
        "actions": [
            {"layer": "layers.0", "op": "aten.mm.default", "occurrences": [1], "action": "retain"},
            {"layer": "layers.0", "op": "aten.mm.default", "occurrences": [2], "action": "offload"},
            {"layer": "layers.0", "op": "aten.sigmoid.default", "occurrences": [1], "action": "recompute"},
        ],
    }


def test_occurrences_are_exact_and_unique():
    policy = rules()
    assert strict_actions(policy)[("layers.0", "aten.mm.default", 2)] == "offload"
    policy["actions"].append(policy["actions"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        strict_actions(policy)


@pytest.mark.parametrize("invalid", [[True], [0, 0], [1.5], [-1], "half"])
def test_reject_invalid_group_selection(invalid):
    with pytest.raises(ValueError):
        validate_groups(dict(param=invalid, grad=[], optimizer=[], parts=1))
    with pytest.raises(ValueError):
        selected([1], 1)


def test_inventory_counts_repeated_shards_once():
    one = {"kind": "param_ag", "group": 1, "offloaded": True, "params": [{"fqn": "p", "bytes": 10}]}
    assert inventory([one, one, dict(one, kind="grad_rs")]) == {"param": {1: {"p": 10}}, "grad": {1: {"p": 10}}}
    with pytest.raises(ValueError, match="changed size"):
        inventory([one, dict(one, params=[{"fqn": "p", "bytes": 12}])])


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.eye(3))
        self.b = torch.nn.Parameter(torch.ones(3, 3))

    def forward(self, x):
        return torch.mm(torch.sigmoid(torch.mm(x, self.a)), self.b)


def train(checkpoint):
    model = _Block()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)
    if checkpoint:
        partition_adamw(optimizer.step, 2)
        assert [len(group["params"]) for group in optimizer.param_groups] == [1, 1]
        config = SimulatorSelectiveAC.Config(activation_policy=rules())
        wrapped = SimulatorSelectiveAC(config)._wrap_block(model, base_fqn="layers.0")
    else:
        wrapped = model
    recorded = []
    for _ in range(2):
        x = torch.arange(6, dtype=torch.float32).reshape(2, 3).requires_grad_()
        optimizer.zero_grad()
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach().clone(), lambda t: t):
            y = wrapped(x)
            y.square().sum().backward()
        recorded.extend(t.detach().clone() for t in (y, x.grad, model.a.grad, model.b.grad))
        optimizer.step()
        recorded.extend(p.detach().clone() for p in model.parameters())
        for state in optimizer.state.values():
            recorded.extend(t.detach().clone() for t in state.values())
    return recorded


def test_native_sac_and_partitioned_adamw_match_uncheckpointed_two_steps():
    from torch.utils.checkpoint import DefaultDeviceType

    previous = DefaultDeviceType.get_device_type()
    try:
        DefaultDeviceType.set_device_type("cpu")
        actual, reference = train(True), train(False)
    finally:
        DefaultDeviceType.set_device_type(previous)
    for value, expected in zip(actual, reference, strict=True):
        torch.testing.assert_close(value, expected, atol=0, rtol=0)


def test_warmup_only_dispatch_does_not_relax_measured_rules():
    from torchtitan_simulator.capture.sac_trace import sac_warmup_scope, warming_up

    policy = rules()
    policy["actions"].pop()
    block = SimulatorSelectiveAC(SimulatorSelectiveAC.Config(activation_policy=policy))._wrap_block(
        _Block(), base_fqn="layers.0"
    )
    x = torch.ones((2, 3), requires_grad=True)
    with sac_warmup_scope():
        block(x)
    assert not warming_up.get()
    with pytest.raises(ValueError, match="Missing SAC rule"):
        block(x)
