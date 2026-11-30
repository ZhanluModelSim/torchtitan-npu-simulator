# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU boundary scheduling with real checkpoint and FSDP input views."""

import copy
import gc
import importlib.util
import sys
import types
import weakref
from pathlib import Path
from typing import NamedTuple

import pytest
import torch
from torch import nn
from torch.distributed.fsdp._fully_shard._fsdp_param_group import RegisterPostBackwardFunction
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig, FullActivationRematConfig
from torchtitan.models.base.module import Module


class CpuSwapBackend:
    """Emulate storage retirement/restoration; does not emulate NPU streams."""

    def __init__(self):
        self.tensors = {}
        self.host = {}
        self.calls = []
        self.restored_refs = []

    def register_tensor(self, tensor, name):
        self.tensors[name] = tensor.detach()
        self.calls.append(("register", name))

    def execute(self, name, action):
        self.calls.append((action, name))
        tensor = self.tensors[name]
        if action == "D2H":
            self.host[name] = tensor.clone()
            tensor.untyped_storage().resize_(0)
        elif action == "H2D":
            tensor.untyped_storage().resize_(tensor.numel() * tensor.element_size())
            tensor.copy_(self.host.pop(name))

    def pop_tensor_by_name(self, name, *, device_waited=False):
        assert device_waited
        assert self.calls[-1] == ("WAIT_DEVICE", name)
        tensor = self.tensors.pop(name)
        self.restored_refs.append(weakref.ref(tensor))
        return tensor

    def remove_tensor(self, name):
        self.tensors.pop(name, None)
        self.host.pop(name, None)


@pytest.fixture
def offload_module(monkeypatch):
    backend = CpuSwapBackend()
    # Isolate only package activation and the hardware transfer API. The
    # scheduler, checkpoint engine and FSDP autograd function remain real.
    for name in ("torchtitan_npu", "torchtitan_npu.extensions", "torchtitan_npu.extensions.novaswap"):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    sys.modules["torchtitan_npu.extensions.novaswap"].swap_api = backend
    path = Path(__file__).resolve().parents[4] / "torchtitan_npu/extensions/cpu_offload/activation_offload.py"
    spec = importlib.util.spec_from_file_location("_activation_boundary_unit", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module, backend


@pytest.fixture
def cpu_manager(offload_module):
    module, backend = offload_module

    class CpuActivationOffload(module.ActivationBoundaryOffload):
        def _candidate(self, value):
            return (
                isinstance(value, torch.Tensor)
                and value.requires_grad
                and value.numel() > 0
                and self._has_compact_activation_storage(value)
            )

    return CpuActivationOffload(min_tensor_bytes=1), backend


class PackingBlock(nn.Module):
    """Call pack during the block, allowing tests to inspect the post-forward transfer."""

    def __init__(self, manager, output):
        super().__init__()
        self.manager = manager
        self.output = output
        self.token = None
        manager.hooks_for_block(self, "layers.0")

    def forward(self, x):
        self.token = self.manager.pack(x)
        return self.output(x)


def test_fsdp_input_identity_view_is_swappable(cpu_manager):
    manager, backend = cpu_manager
    value = torch.arange(24.0).reshape(3, 8).clone().requires_grad_()
    wrapped = RegisterPostBackwardFunction.apply(None, value)[0]
    parameter = nn.Parameter(value.detach().clone())
    block = PackingBlock(manager, lambda x: x.clone())

    for unsafe in (parameter.view_as(parameter), value[:1], value.t()):
        with manager.microbatch():
            block(unsafe)
        assert backend.calls == []
    with manager.microbatch():
        block(wrapped)
        torch.testing.assert_close(manager.unpack(block.token), torch.arange(24.0).reshape(3, 8))
    assert [action for action, _ in backend.calls] == ["register", "D2H", "H2D", "WAIT_DEVICE"]


def test_storage_probe_failure_is_filtered(cpu_manager):
    manager, backend = cpu_manager

    class UnallocatedStorageTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, value):
            return torch.Tensor._make_subclass(cls, value, value.requires_grad)

        def untyped_storage(self):
            raise RuntimeError("storage is unavailable")

    value = UnallocatedStorageTensor(torch.ones(4, requires_grad=True))
    with manager.microbatch():
        PackingBlock(manager, lambda _: torch.zeros(1))(value)
    assert not backend.calls


class NamedTensorOutput(NamedTuple):
    value: torch.Tensor


class UnknownContainer:
    def __init__(self, value):
        self.value = value


@pytest.mark.parametrize("container", [NamedTensorOutput, UnknownContainer])
def test_aliased_or_unknown_outputs_stay_resident(cpu_manager, container):
    manager, backend = cpu_manager
    x = torch.ones(4, requires_grad=True)
    with manager.microbatch():
        output = PackingBlock(manager, container)(x)
    assert output.value is x
    assert not backend.calls


def test_offload_settings_require_full_eager_remat(offload_module):
    module, _ = offload_module
    config = types.SimpleNamespace(
        training=types.SimpleNamespace(activation_offload_min_bytes=1),
        parallelism=types.SimpleNamespace(pipeline_parallel_degree=1),
        activation_remat=FullActivationRematConfig(),
        compile=None,
    )
    policy = module.configure_offload(config)
    assert isinstance(policy, FullActivationRematConfig)
    assert policy.manager.min_tensor_bytes == 1
    config.activation_remat = DefaultActivationRematConfig()
    with pytest.raises(ValueError, match="FullActivationRematConfig"):
        module.configure_offload(config)
    config.activation_remat = FullActivationRematConfig()
    config.parallelism.pipeline_parallel_degree = 2
    with pytest.raises(ValueError, match="pipeline"):
        module.configure_offload(config)
    config.parallelism.pipeline_parallel_degree = 1
    config.compile = object()
    with pytest.raises(ValueError, match="eager"):
        module.configure_offload(config)


def test_pack_defers_swap_registration_until_forward_selection(cpu_manager):
    manager, backend = cpu_manager

    def forward(x):
        assert not backend.calls
        return x.square()

    block = PackingBlock(manager, forward)
    with manager.microbatch():
        block(torch.ones(4, requires_grad=True))
        assert [action for action, _ in backend.calls] == ["register", "D2H"]
    assert not backend.tensors and not backend.host


def test_resident_token_releases_scheduler_reference_after_unpack(cpu_manager):
    manager, _ = cpu_manager
    block = PackingBlock(manager, lambda x: x)
    with manager.microbatch():
        block(torch.ones(4, requires_grad=True))
        restored = manager.unpack(block.token)
        ref = weakref.ref(restored)
        del restored
        gc.collect()
        assert ref() is None


@pytest.mark.parametrize("error", [ValueError, RuntimeError])
def test_registration_rejection_or_backend_error(cpu_manager, monkeypatch, error):
    manager, backend = cpu_manager

    def fail_registration(*_args):
        raise error("register")

    monkeypatch.setattr(backend, "register_tensor", fail_registration)
    block = PackingBlock(manager, lambda x: x.clone())
    value = torch.ones(4, requires_grad=True)
    with manager.microbatch():
        if error is ValueError:
            block(value)
            torch.testing.assert_close(manager.unpack(block.token), value)
        else:
            with pytest.raises(RuntimeError, match="register"):
                block(value)
    assert not backend.calls


def test_cleanup_retries_failed_registration_removal(cpu_manager, monkeypatch):
    manager, backend = cpu_manager
    with monkeypatch.context() as patch:

        def fail_remove(_name):
            raise RuntimeError("cleanup")

        patch.setattr(backend, "remove_tensor", fail_remove)
        with pytest.raises(RuntimeError, match="Failed to clean"), manager.microbatch():
            PackingBlock(manager, lambda x: x.clone())(torch.ones(4, requires_grad=True))
    assert backend.tensors
    manager.close()
    assert not backend.tensors and not backend.host


def test_close_releases_forward_callbacks(offload_module):
    module, _ = offload_module
    block = nn.Linear(2, 2)
    manager = module.ActivationBoundaryOffload()
    manager.hooks_for_block(block, "layers.0")
    ref = weakref.ref(manager)
    manager.close()
    del manager
    gc.collect()
    assert ref() is None


class RematBlock(Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)
        self.backward_count = 0

    def post_backward(self):
        self.backward_count += 1

    def forward(self, value):
        return self.linear(value).tanh()


class RematStack(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([RematBlock(), RematBlock()])

    def forward(self, value):
        for block in self.layers:
            value = block(RegisterPostBackwardFunction.apply(block, value)[0])
        return value


def test_checkpoint_fsdp_views_restore_values_and_gradients(offload_module, cpu_manager, monkeypatch):
    from torch.utils.checkpoint import DefaultDeviceType

    monkeypatch.setattr(DefaultDeviceType, "_default_device_type", "cpu")
    module, backend = offload_module
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        reference = RematStack()
    candidate = copy.deepcopy(reference)
    policy = module.OffloadedFullRemat()
    manager, _ = cpu_manager
    policy.manager = manager
    policy.apply(candidate)
    value = torch.linspace(-0.9, 0.8, 32).reshape(4, 8).requires_grad_()
    expected_input = value.detach().clone().requires_grad_()
    expected = reference(expected_input)
    expected.square().sum().backward()

    with manager.microbatch():
        actual = candidate(value)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.square().sum().backward()
        gc.collect()
        assert all(ref() is None for ref in backend.restored_refs)

    torch.testing.assert_close(value.grad, expected_input.grad, rtol=0, atol=0)
    for param, expected_param in zip(candidate.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(param.grad, expected_param.grad, rtol=0, atol=0)
    d2h = [name for action, name in backend.calls if action == "D2H"]
    h2d = [name for action, name in backend.calls if action == "H2D"]
    assert len(d2h) == 2
    assert h2d == d2h[::-1]
    assert len([action for action, _ in backend.calls if action == "WAIT_DEVICE"]) == 2
    assert all(action != "WAIT" for action, _ in backend.calls)
    first_wait = next(i for i, (action, _) in enumerate(backend.calls) if action == "WAIT_DEVICE")
    assert sum(action == "H2D" for action, _ in backend.calls[:first_wait]) == 2
    assert [block.backward_count for block in candidate.layers] == [1, 1]
    manager.close()
    assert backend.tensors == {}
    assert backend.host == {}


def test_five_replica_recipe_rejects_empty_placement_before_model(tmp_path, monkeypatch):
    from torchtitan_npu_recipes.models import deepseek_v4_1_packed_64k as recipe

    placement = tmp_path / "placement.json"
    placement.write_text("[[], [[-1,-1,-1,-1,-1]]]")
    monkeypatch.setenv("EXPERT_PLACEMENT_PATH", str(placement))
    monkeypatch.setattr(recipe, "owner", lambda **kwargs: pytest.fail("constructed model for an empty placement"))
    with pytest.raises(ValueError, match="replica"):
        recipe.five_replicas()


def test_saved_alias_survives_offload_across_blocks(cpu_manager):
    manager, _ = cpu_manager
    value = torch.arange(8.0, requires_grad=True)
    view = value.detach()[2:6]
    expected = view.clone()
    block = PackingBlock(manager, lambda x: x.clone())
    with manager.microbatch():
        block(value)
        # Another block can save a view after the first block has submitted D2H.
        assert block.token.state == "offloaded"
        torch.testing.assert_close(view, expected)
        torch.testing.assert_close(manager.unpack(block.token), value)
        torch.testing.assert_close(view, expected)
