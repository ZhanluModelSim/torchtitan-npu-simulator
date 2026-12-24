# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU boundary scheduling with real checkpoint and FSDP input views."""

import copy
import gc
import importlib.util
import inspect
import sys
import types
import weakref
from functools import partial
from pathlib import Path
from typing import NamedTuple

import pytest
import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.fsdp._fully_shard._fsdp_param_group import RegisterPostBackwardFunction
from torch.utils.checkpoint import DefaultDeviceType, checkpoint, create_selective_checkpoint_contexts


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

    def offload_snapshot(self, name, tensor):
        self.host[name] = tensor.clone()
        self.tensors[name] = tensor.new_empty(tensor.shape)
        self.calls.append(("D2H", name))

    def offload_many(self, names):
        for name in names:
            self.execute(name, "D2H")

    def offload_snapshot_many(self, names, tensors):
        for name, tensor in zip(names, tensors, strict=True):
            self.offload_snapshot(name, tensor)

    def restore_many(self, names):
        for name in names:
            self.execute(name, "H2D")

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


def test_fsdp_input_identity_view_is_swappable(offload_module):
    module, _ = offload_module
    value = torch.arange(24.0).reshape(3, 8).clone().requires_grad_()
    wrapped = RegisterPostBackwardFunction.apply(None, value)[0]
    parameter = nn.Parameter(value.detach().clone())

    assert wrapped._base is value
    assert module.ActivationBoundaryOffload._has_compact_activation_storage(wrapped)
    assert not module.ActivationBoundaryOffload._has_compact_activation_storage(parameter.view_as(parameter))
    assert not module.ActivationBoundaryOffload._has_compact_activation_storage(value[:1])
    assert not module.ActivationBoundaryOffload._has_compact_activation_storage(value.t())


def test_storage_probe_failure_is_filtered(offload_module):
    module, _ = offload_module

    class UnallocatedStorageTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, value):
            return torch.Tensor._make_subclass(cls, value, value.requires_grad)

        def untyped_storage(self):
            raise RuntimeError("storage is unavailable")

    value = UnallocatedStorageTensor(torch.ones(4, requires_grad=True))
    assert not module.ActivationBoundaryOffload._has_compact_activation_storage(value)


class NamedTensorOutput(NamedTuple):
    value: torch.Tensor


def test_output_aliases_supports_pytree_containers(offload_module):
    module, _ = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)
    candidate = torch.ones(4)

    assert manager._output_aliases(NamedTensorOutput(candidate), candidate)


def test_output_aliases_fails_closed_for_unknown_containers(offload_module):
    module, _ = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)
    candidate = torch.ones(4)

    class UnknownContainer:
        def __init__(self, value):
            self.value = value

    assert manager._output_aliases(UnknownContainer(candidate), candidate)


def test_close_restores_checkpoint_wrapper_forward(offload_module):
    module, _ = offload_module
    wrapped = checkpoint_wrapper(nn.Identity())
    original_forward = wrapped.forward
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)

    assert manager.install([wrapped]) == 1
    assert wrapped.forward.__func__ is not original_forward.__func__
    assert wrapped._activation_boundary_offload

    manager.close()

    assert wrapped.forward.__func__ is original_forward.__func__
    assert not hasattr(wrapped, "_activation_boundary_offload")


def test_pack_defers_swap_registration_until_forward_selection(offload_module, monkeypatch):
    module, backend = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)
    monkeypatch.setattr(manager, "_candidate", lambda value: isinstance(value, torch.Tensor))
    group = manager._begin_group()
    token = manager.pack(torch.ones(4, requires_grad=True))

    assert isinstance(token, module._ActivationToken)
    assert backend.calls == []

    manager._finish_group(group, torch.zeros(1))

    assert [action for action, _ in backend.calls] == ["register", "D2H"]
    manager._cleanup()


def test_resident_token_releases_scheduler_reference_after_unpack(offload_module, monkeypatch):
    module, _ = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)
    monkeypatch.setattr(manager, "_candidate", lambda value: isinstance(value, torch.Tensor))
    group = manager._begin_group()
    token = manager.pack(torch.ones(4, requires_grad=True))
    manager._finish_group(group, token.tensor)
    resident = token.tensor
    resident_ref = weakref.ref(resident)

    restored = manager.unpack(token)

    assert restored is resident
    assert token.tensor is None
    del resident, restored
    gc.collect()
    assert resident_ref() is None


def test_registration_error_is_not_silently_downgraded(offload_module, monkeypatch):
    module, backend = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)
    monkeypatch.setattr(manager, "_candidate", lambda value: isinstance(value, torch.Tensor))
    monkeypatch.setattr(backend, "register_tensor", lambda *_args: (_ for _ in ()).throw(RuntimeError("register")))
    group = manager._begin_group()
    manager.pack(torch.ones(4, requires_grad=True))

    with pytest.raises(RuntimeError, match="register"):
        manager._finish_group(group, torch.zeros(1))


def test_registration_rejection_keeps_activation_resident(offload_module, monkeypatch):
    module, backend = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)
    monkeypatch.setattr(manager, "_candidate", lambda value: isinstance(value, torch.Tensor))
    monkeypatch.setattr(backend, "register_tensor", lambda *_args: (_ for _ in ()).throw(ValueError("unsupported")))
    group = manager._begin_group()
    token = manager.pack(torch.ones(4, requires_grad=True))

    manager._finish_group(group, torch.zeros(1))

    assert token.state == "resident"
    assert backend.calls == []


def test_cleanup_failure_keeps_live_name_and_raises(offload_module, monkeypatch):
    module, backend = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)
    manager._live_names.add("activation.failed")
    monkeypatch.setattr(backend, "remove_tensor", lambda _name: (_ for _ in ()).throw(RuntimeError("cleanup")))

    with pytest.raises(RuntimeError, match="Failed to clean"):
        manager._cleanup()
    assert "activation.failed" in manager._live_names


class FsdpInputBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block
        self.backward_count = 0

    def post_backward(self):
        self.backward_count += 1

    def forward(self, value):
        value = RegisterPostBackwardFunction.apply(self, value)[0]
        return self.block(value)


@pytest.mark.parametrize("selective", [False, True])
def test_checkpoint_fsdp_views_restore_values_and_gradients(offload_module, monkeypatch, selective):
    if selective and "respect_saved_tensors_hooks" not in inspect.signature(checkpoint).parameters:
        pytest.skip("PyTorch lacks selective checkpoint saved-tensor hooks")
    module, backend = offload_module
    # CPU-only inputs otherwise inherit the default checkpoint accelerator.
    monkeypatch.setattr(DefaultDeviceType, "get_device_type", lambda: "cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        reference = nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 8), nn.Tanh())
    candidate = copy.deepcopy(reference)
    wrap = (
        partial(checkpoint_wrapper, context_fn=partial(create_selective_checkpoint_contexts, []))
        if selective
        else checkpoint_wrapper
    )
    candidate = nn.Sequential(
        FsdpInputBlock(wrap(nn.Sequential(candidate[0], candidate[1]))),
        FsdpInputBlock(wrap(nn.Sequential(candidate[2], candidate[3]))),
    )
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1, selective=selective)
    # CPU tests replace only device eligibility, preserving the production
    # compact-storage and Parameter/view checks that caused the FSDP failure.
    monkeypatch.setattr(
        manager,
        "_candidate",
        lambda value: isinstance(value, torch.Tensor)
        and value.requires_grad
        and value.numel() > 0
        and manager._has_compact_activation_storage(value),
    )
    manager.install([candidate])
    value = torch.linspace(-0.9, 0.8, 32).reshape(4, 8).requires_grad_()
    expected_input = value.detach().clone().requires_grad_()
    expected = reference(expected_input)
    expected.square().sum().backward()

    with manager.microbatch():
        actual = candidate(value)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if selective:
            torch.testing.assert_close(value, expected_input, rtol=0, atol=0)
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
    assert manager._stats["prefetch"] == 1
    assert [block.backward_count for block in candidate] == [1, 1]
    assert backend.tensors == {}
    assert backend.host == {}


@pytest.mark.skipif(
    "respect_saved_tensors_hooks" not in inspect.signature(checkpoint).parameters,
    reason="PyTorch lacks selective checkpoint saved-tensor hooks",
)
def test_selective_cache_group_prefetch_and_exact_gradients(offload_module, monkeypatch):
    module, backend = offload_module
    monkeypatch.setattr(DefaultDeviceType, "get_device_type", lambda: "cpu")
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1, selective=True)
    monkeypatch.setattr(manager, "_candidate", lambda value: value.numel() > 0)
    context_fn = partial(create_selective_checkpoint_contexts, [torch.ops.aten.sin.default, torch.ops.aten.cos.default])

    class Block(nn.Module):
        def forward(self, x):
            return x.sin().cos().square()

    model = nn.Sequential(*(checkpoint_wrapper(Block(), context_fn=context_fn) for _ in range(2)))
    manager.install([model])
    x = torch.linspace(-0.6, 0.9, 12, requires_grad=True)
    reference = x.detach().clone().requires_grad_()
    expected = Block()(Block()(reference))
    expected.sum().backward()
    with manager.microbatch():
        actual = model(x)
        groups = [[token.name for token in group.selected] for group in manager._groups]
        assert [len(group) for group in groups] == [3, 3]
        assert backend.calls == [("D2H", name) for group in groups for name in group]
        assert x.untyped_storage().nbytes() == x.numel() * x.element_size()
        actual.sum().backward()
        assert manager._stats["sac_d2h"] == 4
        assert manager._stats["prefetch"] == 3
        assert backend.calls[6:12] == [("H2D", name) for group in reversed(groups) for name in group]
        assert not backend.tensors and not backend.host
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, reference.grad, rtol=0, atol=0)


@pytest.mark.skipif(
    "respect_saved_tensors_hooks" not in inspect.signature(checkpoint).parameters,
    reason="PyTorch lacks selective checkpoint saved-tensor hooks",
)
def test_selective_cache_detects_mutation_after_forward(offload_module, monkeypatch):
    module, backend = offload_module
    monkeypatch.setattr(DefaultDeviceType, "get_device_type", lambda: "cpu")
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1, selective=True)
    monkeypatch.setattr(manager, "_candidate", lambda value: value.numel() > 0)
    context_fn = partial(create_selective_checkpoint_contexts, [torch.ops.aten.sin.default])
    saved = []

    class Block(nn.Module):
        def forward(self, x):
            y = x.sin()
            saved.append(y)
            return y.cos()

    model = checkpoint_wrapper(Block(), context_fn=context_fn)
    manager.install([model])
    with pytest.raises(RuntimeError, match=r"cached.*mutated"), manager.microbatch():
        output = model(torch.ones(4, requires_grad=True))
        with torch.no_grad():
            saved[0].add_(1)
        output.sum().backward()
    assert not backend.tensors and not backend.host


@pytest.mark.parametrize("error", [ValueError, RuntimeError])
def test_failed_fullac_submission_cleans_registered_name(offload_module, monkeypatch, error):
    module, backend = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)
    monkeypatch.setattr(manager, "_candidate", lambda value: True)

    def fail(names):
        assert names[0] in backend.tensors
        raise error("submit failed")

    monkeypatch.setattr(backend, "offload_many", fail)
    with pytest.raises(error, match="submit failed"), manager.microbatch():
        group = manager._begin_group()
        manager.pack(torch.ones(4, requires_grad=True))
        manager._finish_group(group, torch.zeros(1))
    assert not backend.tensors and not manager._live_names


def test_conj_and_neg_views_are_filtered(offload_module):
    module, _ = offload_module
    conj_view = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex64).conj()
    neg_view = torch._neg_view(torch.tensor([1.0, 2.0]))

    assert not module.ActivationBoundaryOffload._has_compact_activation_storage(conj_view)
    assert not module.ActivationBoundaryOffload._has_compact_activation_storage(neg_view)
    assert module.ActivationBoundaryOffload._has_compact_activation_storage(conj_view.resolve_conj())
    assert module.ActivationBoundaryOffload._has_compact_activation_storage(neg_view.resolve_neg())


@pytest.mark.skipif(
    "respect_saved_tensors_hooks" not in inspect.signature(checkpoint).parameters,
    reason="PyTorch lacks selective checkpoint saved-tensor hooks",
)
@pytest.mark.parametrize("kind", ["conj", "neg"])
@pytest.mark.parametrize("site", ["boundary", "sac_cache"])
def test_selective_skips_conj_and_neg_views_and_preserves_logical_values(offload_module, monkeypatch, kind, site):
    module, backend = offload_module
    monkeypatch.setattr(DefaultDeviceType, "get_device_type", lambda: "cpu")
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1, selective=True)

    def cpu_candidate(value):
        if not isinstance(value, torch.Tensor):
            return False
        if not value.requires_grad and not (manager._active_group and manager._active_group.inside_block):
            return False
        if value.numel() == 0 or value.numel() * value.element_size() < manager.min_tensor_bytes:
            return False
        if not manager._has_compact_activation_storage(value):
            manager._skips["unsafe_storage_or_parameter"] += 1
            return False
        return True

    monkeypatch.setattr(manager, "_candidate", cpu_candidate)

    if kind == "conj":
        saved_op = torch.ops.aten._conj.default

        class Block(nn.Module):
            def forward(self, x):
                y = (x + 0.5).conj() if site == "sac_cache" else x * 2
                assert site != "sac_cache" or y.is_conj()
                return (y * y).real

        x = torch.complex(torch.linspace(-0.5, 0.7, 6), torch.linspace(0.2, -0.4, 6)).requires_grad_()
        boundary = x.conj() if site == "boundary" else x
    else:
        saved_op = torch.ops.aten._neg_view.default

        class Block(nn.Module):
            def forward(self, x):
                y = torch._neg_view(x + 0.5) if site == "sac_cache" else x * 2
                assert site != "sac_cache" or y.is_neg()
                return y.sin() * y

        x = torch.linspace(-0.6, 0.8, 6, requires_grad=True)
        boundary = torch._neg_view(x) if site == "boundary" else x

    ref_x = x.detach().clone().requires_grad_()
    ref_boundary = (ref_x.conj() if kind == "conj" else torch._neg_view(ref_x)) if site == "boundary" else ref_x
    expected = Block()(ref_boundary)
    expected.sum().backward()

    save_ops = [saved_op] if site == "sac_cache" else []
    model = checkpoint_wrapper(Block(), context_fn=partial(create_selective_checkpoint_contexts, save_ops))
    manager.install([model])
    with manager.microbatch():
        actual = model(boundary)
        actual.sum().backward()

    expected_d2h = 0 if site == "boundary" else 1
    assert manager._stats["d2h"] == expected_d2h
    assert manager._stats["sac_d2h"] == 0
    assert manager._skips["unsafe_storage_or_parameter"] >= 1
    assert not backend.tensors and not backend.host
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=0, atol=0)


def test_compiled_activation_offload_fullgraph_excludes_params_and_prefetches(offload_module, monkeypatch):
    """Compiled NovaSwap offload avoids graph breaks, excludes params/shared inputs, and matches grads."""
    ao, backend = offload_module
    monkeypatch.setattr(DefaultDeviceType, "_default_device_type", "cpu")
    monkeypatch.setattr(DefaultDeviceType, "get_device_type", lambda: "cpu")
    if hasattr(torch, "npu"):
        monkeypatch.setattr(torch.npu, "is_bf16_supported", lambda: False, raising=False)

    class _Block(nn.Module):
        def __init__(self, d=32):
            super().__init__()
            self.l1 = nn.Linear(d, d)
            self.l2 = nn.Linear(d, d)
            self.register_buffer("scale", torch.linspace(0.5, 1.5, 16 * d).reshape(16, d))

        def forward(self, x, shared):
            return self.l2(torch.relu(self.l1(x * shared * self.scale))) + x

    class _Model(nn.Module):
        def __init__(self, n=6, d=32):
            super().__init__()
            self.layers = nn.ModuleDict({str(i): checkpoint_wrapper(_Block(d)) for i in range(n)})

        def forward(self, x, shared):
            for blk in self.layers.values():
                x = blk(x, shared)
            return x

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        m_ref, m_opt = _Model(), _Model()
        m_opt.load_state_dict(m_ref.state_dict())
        x_ref = torch.randn(16, 32, requires_grad=True)
        shared = torch.randn(16, 32)
    for blk in m_opt.layers.values():
        blk.compile(fullgraph=True, backend="aot_eager")

    x_opt = x_ref.detach().clone().requires_grad_(True)
    m_ref(x_ref, shared).sum().backward()

    sched = ao.ActivationBoundaryOffload(
        min_tensor_bytes=512, selective=True, compiled=True, prefetch_depth=2, skip_last_layers=2
    )
    assert sched.install([m_opt]) == 6

    monkeypatch.setattr(sched, "_is_offload_device", lambda value: value.device.type == "cpu")
    excluded_hits: set[int] = set()
    offloaded_ptrs: set[int] = set()
    orig_candidate = sched._candidate
    orig_snapshot = backend.offload_snapshot

    def _spy_candidate(value):
        before = sched._skips["excluded_param_or_shared_input"]
        ok = orig_candidate(value)
        if not ok and sched._skips["excluded_param_or_shared_input"] > before:
            excluded_hits.add(value.untyped_storage().data_ptr())
        return ok

    def _spy_snapshot(name, tensor):
        offloaded_ptrs.add(tensor.untyped_storage().data_ptr())
        return orig_snapshot(name, tensor)

    monkeypatch.setattr(sched, "_candidate", _spy_candidate)
    monkeypatch.setattr(backend, "offload_snapshot", _spy_snapshot)
    with sched.microbatch():
        m_opt(x_opt, shared).sum().backward()

    assert not backend.tensors and not backend.host
    assert sched._stats["d2h_batches"] == 4
    assert sched._stats["prefetch"] == 4
    shared_ptr = shared.untyped_storage().data_ptr()
    layers = list(m_opt.layers.values())[:4]
    buffer_ptrs = {blk._checkpoint_wrapped_module.scale.untyped_storage().data_ptr() for blk in layers}
    param_ptrs = {p.untyped_storage().data_ptr() for p in m_opt.parameters()}
    assert shared_ptr in excluded_hits
    assert buffer_ptrs <= excluded_hits
    assert offloaded_ptrs.isdisjoint(param_ptrs | buffer_ptrs | {shared_ptr})
    torch.testing.assert_close(x_opt.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for (_, p1), (_, p2) in zip(m_ref.named_parameters(), m_opt.named_parameters(), strict=True):
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-5)
    sched.close()


def test_resident_non_offloaded_tensor_detects_inplace_mutation(offload_module, monkeypatch):
    """Resident non-offloaded tensors enforce version checks across excluded, duplicate, and alias paths."""
    ao, backend = offload_module
    monkeypatch.setattr(DefaultDeviceType, "_default_device_type", "cpu")
    monkeypatch.setattr(DefaultDeviceType, "get_device_type", lambda: "cpu")
    if hasattr(torch, "npu"):
        monkeypatch.setattr(torch.npu, "is_bf16_supported", lambda: False, raising=False)

    class _MulBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(16, 16)

        def forward(self, x, shared):
            return self.l1(x * shared)

    class _SingleLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleDict({"0": checkpoint_wrapper(_MulBlock())})

        def forward(self, x, shared):
            return self.layers["0"](x, shared)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        m_ref = _SingleLayer()
        m_opt = copy.deepcopy(m_ref)
        x_ref = torch.randn(8, 16, requires_grad=True)
        shared = torch.randn(8, 16)
    m_opt.layers["0"].compile(fullgraph=True, backend="aot_eager")

    sched = ao.ActivationBoundaryOffload(min_tensor_bytes=1, compiled=True, skip_last_layers=0)
    monkeypatch.setattr(sched, "_is_offload_device", lambda value: value.device.type == "cpu")
    assert sched.install([m_opt]) == 1

    m_ref(x_ref, shared).sum().backward()
    x_ctrl = x_ref.detach().clone().requires_grad_(True)
    with sched.microbatch():
        m_opt(x_ctrl, shared).sum().backward()
    assert sched._skips["excluded_param_or_shared_input"] >= 1
    torch.testing.assert_close(x_ctrl.grad, x_ref.grad, atol=1e-5, rtol=1e-5)

    x_mut = x_ref.detach().clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="inplace"), sched.microbatch():
        out = m_opt(x_mut, shared)
        with torch.no_grad():
            shared.add_(1.0)
        out.sum().backward()
    assert not backend.tensors and not backend.host
    sched.close()

    mgr = ao.ActivationBoundaryOffload(min_tensor_bytes=1)
    monkeypatch.setattr(mgr, "_is_offload_device", lambda value: value.device.type == "cpu")
    group = mgr._begin_group()
    t = torch.ones(4, requires_grad=True)
    tok = mgr.pack(t)
    dup = mgr.pack(t)
    mgr._finish_group(group, t)
    assert tok.state == "resident"
    with torch.no_grad():
        t.add_(1.0)
    with pytest.raises(RuntimeError, match="inplace"):
        mgr.unpack(tok)
    with pytest.raises(RuntimeError, match="inplace"):
        mgr.unpack(dup)


def test_eager_default_prefetch_depth_prefetches_only_one_previous_group(offload_module, monkeypatch):
    """Default prefetch_depth=None resolves to 1 in eager mode and 2 in compiled mode."""
    ao, backend = offload_module
    monkeypatch.setattr(DefaultDeviceType, "get_device_type", lambda: "cpu")
    assert ao.ActivationBoundaryOffload(compiled=False)._prefetch_depth == 1
    assert ao.ActivationBoundaryOffload(compiled=True)._prefetch_depth == 2

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        model = nn.Sequential(*(checkpoint_wrapper(nn.Linear(8, 8)) for _ in range(3)))
        x = torch.randn(4, 8, requires_grad=True)

    manager = ao.ActivationBoundaryOffload(min_tensor_bytes=1)
    monkeypatch.setattr(manager, "_is_offload_device", lambda value: value.device.type == "cpu")
    assert manager.install([model]) == 3

    with manager.microbatch():
        model(x).sum().backward()

    d2h = [name for action, name in backend.calls if action == "D2H"]
    first_wait_idx = next(i for i, (action, _) in enumerate(backend.calls) if action == "WAIT_DEVICE")
    h2d_before_first_wait = [name for action, name in backend.calls[:first_wait_idx] if action == "H2D"]
    assert len(d2h) == 3
    assert h2d_before_first_wait == [d2h[2], d2h[1]]
    assert manager._stats["prefetch"] == 2
    assert not backend.tensors and not backend.host


def test_trainer_activation_offload_falls_back_to_eager_when_blocks_not_outer_compiled(monkeypatch):
    """Trainer falls back to eager offload for inner-compiled FullAC, loss-only compile, and CP compile skip."""
    from types import SimpleNamespace

    from torchtitan.distributed.activation_checkpoint import FullAC

    from torchtitan_npu.config import TrainingConfig
    from torchtitan_npu.extensions.cpu_offload import activation_offload as ao_mod
    from torchtitan_npu.extensions.torchtitan.trainer import TrainerEx

    monkeypatch.setattr(DefaultDeviceType, "_default_device_type", "cpu")
    monkeypatch.setattr(DefaultDeviceType, "get_device_type", lambda: "cpu")
    if hasattr(torch, "npu"):
        monkeypatch.setattr(torch.npu, "is_bf16_supported", lambda: False, raising=False)
    backend = CpuSwapBackend()
    monkeypatch.setattr(ao_mod, "swap_api", backend)

    class _LayersModel(nn.Module):
        def __init__(self, *, inner_compiled: bool):
            super().__init__()
            blocks = {}
            for i in range(2):
                blk = nn.Linear(8, 8)
                if inner_compiled:
                    blk.compile(fullgraph=True, backend="aot_eager")
                blocks[str(i)] = checkpoint_wrapper(blk)
            self.layers = nn.ModuleDict(blocks)

        def forward(self, x):
            for blk in self.layers.values():
                x = blk(x)
            return x

    def _make_config(components):
        return SimpleNamespace(
            training=TrainingConfig(enable_activation_offload=True, activation_offload_min_bytes=1),
            activation_checkpoint=FullAC.Config(),
            compile=SimpleNamespace(enable=True, components=components),
            parallelism=SimpleNamespace(pipeline_parallel_degree=1),
        )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        ref = _LayersModel(inner_compiled=False)
        m_cp = _LayersModel(inner_compiled=True)
        m_cp.load_state_dict(ref.state_dict())
        x_ref = torch.randn(4, 8, requires_grad=True)

    assert not ao_mod.ActivationBoundaryOffload.has_compiled_targets([m_cp])
    sched_cp = TrainerEx._build_activation_offload(SimpleNamespace(model_parts=[m_cp]), _make_config(("model",)))
    assert sched_cp is not None
    assert not sched_cp.compiled
    assert sched_cp._prefetch_depth == 1
    assert all(callable(blk._checkpoint_wrapped_module._compiled_call_impl) for blk in m_cp.layers.values())

    monkeypatch.setattr(sched_cp, "_is_offload_device", lambda value: value.device.type == "cpu")
    x_cp = x_ref.detach().clone().requires_grad_(True)
    ref_out = ref(x_ref)
    ref_out.sum().backward()
    with sched_cp.microbatch():
        cp_out = m_cp(x_cp)
        cp_out.sum().backward()
    torch.testing.assert_close(cp_out, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_cp.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert not backend.tensors and not backend.host
    sched_cp.close()

    for components in (("loss",), ("model",)):
        eager_model = _LayersModel(inner_compiled=False)
        sched = TrainerEx._build_activation_offload(
            SimpleNamespace(model_parts=[eager_model]),
            _make_config(components),
        )
        assert sched is not None
        assert not sched.compiled
        assert sched._prefetch_depth == 1
        sched.close()


def test_pinned_cpu_storage_configure_and_training_config_validation():
    from torchtitan_npu.config import TrainingConfig
    from torchtitan_npu.extensions.novaswap.storage.pinned_cpu_memory_pool import PinnedCpuStorage

    assert TrainingConfig().activation_offload_prefetch_depth is None
    cfg = TrainingConfig(
        enable_activation_offload=True,
        activation_offload_prefetch_depth=3,
        activation_offload_skip_last_layers=1,
        novaswap_pinned_cache_gb=64,
    )
    assert (cfg.activation_offload_prefetch_depth, cfg.activation_offload_skip_last_layers) == (3, 1)
    assert cfg.novaswap_pinned_cache_gb == 64
    with pytest.raises(ValueError, match="activation_offload_prefetch_depth"):
        TrainingConfig(activation_offload_prefetch_depth=0)
    with pytest.raises(ValueError, match="novaswap_pinned_cache_gb"):
        TrainingConfig(novaswap_pinned_cache_gb=-2)

    PinnedCpuStorage.shutdown()
    try:
        PinnedCpuStorage.configure(max_cached_bytes=2 * (1 << 20), log_stats=False)
        assert PinnedCpuStorage._get_config_unlocked().max_cached_bytes == 2 * (1 << 20)
        with pytest.raises(ValueError, match="max_cached_bytes"):
            PinnedCpuStorage.configure(max_cached_bytes=-2)
    finally:
        PinnedCpuStorage.shutdown()


def test_record_excluded_ptrs_unwraps_tensor_subclass_flatten(offload_module, monkeypatch):
    """Tensor subclasses in buffers and extra inputs are excluded via tensor flattening."""
    module, _ = offload_module

    class _WrappedTensor(torch.Tensor):
        _inner: torch.Tensor

        def untyped_storage(self):
            raise RuntimeError("wrapper subclass has no direct storage")

    def _wrap(inner: torch.Tensor) -> _WrappedTensor:
        obj = torch.Tensor._make_subclass(_WrappedTensor, torch.empty(0))
        obj._inner = inner
        monkeypatch.setattr(obj, "__tensor_flatten__", lambda: (["_inner"], None), raising=False)
        return obj

    inner_buf = torch.randn(4, 4)
    inner_extra = torch.randn(4, 4)
    mod = nn.Module()
    mod.register_buffer("wrapped_buf", _wrap(inner_buf))

    excl: set[int] = set()
    primary = torch.randn(4, 4)
    module.ActivationBoundaryOffload._record_excluded_ptrs(mod, (primary, _wrap(inner_extra)), {}, excl)
    assert inner_buf.untyped_storage().data_ptr() in excl
    assert inner_extra.untyped_storage().data_ptr() in excl
    assert primary.untyped_storage().data_ptr() not in excl


@pytest.mark.parametrize("compiled", [True, False], ids=["compiled", "eager"])
def test_finish_group_skips_resharded_zero_storage_tensors(offload_module, compiled):
    """Zero-storage tensors resharded before _finish_group are dropped without shadowing valid activations."""
    module, backend = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1, selective=compiled, compiled=compiled)

    resharded = torch.randn(16, 16)
    valid = torch.randn(4, 4)
    group = module._ActivationGroup(index=0)
    tok_resharded = module._ActivationToken(tensor=resharded, restored=None, name="layer0_resharded", group=group)
    tok_valid = module._ActivationToken(tensor=valid, restored=None, name="layer0_valid", group=group)
    group.tokens.extend([tok_resharded, tok_valid])
    manager._active_group = group

    # Simulate FSDP2 post-forward reshard releasing storage before _finish_group runs.
    resharded.untyped_storage().resize_(0)

    manager._finish_group(group, output=torch.randn(2, 2))
    tok_resharded.tensor = None
    del resharded

    assert tok_resharded.state == "resident"
    assert tok_resharded.name not in backend.host
    assert tok_resharded.name not in manager._live_names
    assert tok_valid.state == "offloaded"
    assert tok_valid.name in backend.host
    assert tok_valid.name in manager._live_names
    manager.close()


def test_collect_compiled_targets_prefers_llm_layers_over_vision_blocks(offload_module):
    """Compiled target discovery selects decoder ``model.layers`` and excludes vision blocks."""
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, CheckpointWrapper

    module, _ = offload_module

    class _CompiledBlock(nn.Module):
        def _compiled_call_impl(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _MultimodalModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleDict({str(i): _CompiledBlock() for i in range(4)})
            self.vision_encoder = nn.ModuleList(
                [
                    CheckpointWrapper(
                        _CompiledBlock(),
                        checkpoint_impl=CheckpointImpl.NO_REENTRANT,
                    )
                    for _ in range(3)
                ]
            )
            for block in self.vision_encoder:
                block._compiled_call_impl = lambda x: x  # type: ignore[attr-defined]

    model = _MultimodalModel()
    targets = module.ActivationBoundaryOffload._collect_compiled_targets([model])
    assert len(targets) == 4
    assert targets == list(model.layers.values())


def test_compiled_static_param_ptr_cache_hits_and_invalidates_on_storage_change(offload_module):
    """Compiled offload caches layer parameter pointers and refreshes when storage changes."""
    module, _ = offload_module

    class _Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(4, 4))

        def _compiled_call_impl(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.weight

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleDict({"0": _Layer()})

    model = _Model()
    layer = model.layers["0"]
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1, selective=True, compiled=True, skip_last_layers=0)
    assert manager.install([model]) == 1

    x = torch.randn(4, 4, requires_grad=True)
    with manager.microbatch():
        _ = layer._compiled_call_impl(x)
    assert id(layer) in manager._static_module_ptrs_cache
    old_key, old_ptrs = manager._static_module_ptrs_cache[id(layer)]
    assert layer.weight.untyped_storage().data_ptr() in old_ptrs

    # Replacing parameter tensor with new storage invalidates the cached pointer set.
    layer.weight = nn.Parameter(torch.randn(4, 4))
    with manager.microbatch():
        _ = layer._compiled_call_impl(x)
    new_key, new_ptrs = manager._static_module_ptrs_cache[id(layer)]
    assert new_key != old_key
    assert layer.weight.untyped_storage().data_ptr() in new_ptrs

    manager.close()
    assert not manager._static_module_ptrs_cache
    assert not manager._active_static_ptrs


def test_compiled_selective_enables_respect_saved_tensors_hooks_and_restores_on_close(offload_module):
    """Compiled selective offload binds respect_saved_tensors_hooks=True on non-skipped CheckpointWrappers."""
    from functools import partial

    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, CheckpointWrapper

    module, _ = offload_module

    class _Block(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    def _make_model(num_layers: int = 3) -> nn.Module:
        model = nn.Module()
        layers = {}
        for i in range(num_layers):
            wrapper = CheckpointWrapper(_Block(), checkpoint_impl=CheckpointImpl.NO_REENTRANT)
            wrapper._compiled_call_impl = lambda x: x  # type: ignore[attr-defined]
            layers[str(i)] = wrapper
        model.layers = nn.ModuleDict(layers)
        return model

    # Selective + compiled: non-skipped layers bind respect_saved_tensors_hooks=True,
    # while skipped trailing layers remain untouched.
    model = _make_model(3)
    orig_fns = {k: m.checkpoint_fn for k, m in model.layers.items()}
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1, selective=True, compiled=True, skip_last_layers=1)
    assert manager.install([model]) == 3

    for k in ("0", "1"):
        fn = model.layers[k].checkpoint_fn
        assert isinstance(fn, partial)
        expected_func = orig_fns[k].func if isinstance(orig_fns[k], partial) else orig_fns[k]
        assert fn.func is expected_func
        assert fn.keywords.get("respect_saved_tensors_hooks") is True
    assert model.layers["2"].checkpoint_fn is orig_fns["2"]

    manager.close()
    for k in ("0", "1", "2"):
        assert model.layers[k].checkpoint_fn is orig_fns[k]

    # Non-selective + compiled: checkpoint_fn is never wrapped.
    model_full = _make_model(2)
    orig_full = {k: m.checkpoint_fn for k, m in model_full.layers.items()}
    manager_full = module.ActivationBoundaryOffload(
        min_tensor_bytes=1,
        selective=False,
        compiled=True,
        skip_last_layers=0,
    )
    assert manager_full.install([model_full]) == 2
    for k in ("0", "1"):
        assert model_full.layers[k].checkpoint_fn is orig_full[k]
    manager_full.close()
