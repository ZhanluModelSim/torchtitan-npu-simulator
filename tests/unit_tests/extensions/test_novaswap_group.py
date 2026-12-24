# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""CPU contracts for model-independent NovaSwap group payloads."""

from types import SimpleNamespace

import pytest
import torch

from torchtitan_npu.extensions.novaswap import swap_api
from torchtitan_npu.extensions.novaswap import swap_engine as product_engine
from torchtitan_npu.extensions.novaswap.swap_ir import SwapAction
from torchtitan_npu.extensions.novaswap.swap_primitive import SwapGroupHandle, _copy_logical_storage
from torchtitan_npu.extensions.novaswap.swap_registry import SwapRegistry


@pytest.fixture(autouse=True)
def _reset_swap_registry():
    SwapRegistry.clear_tensors()
    yield
    SwapRegistry.clear_tensors()


def test_register_group_returns_aligned_authoritative_layout():
    first = torch.ones(3, dtype=torch.uint8)
    second = torch.ones(2, dtype=torch.float32)

    registration = swap_api.register_group((first, second), "momentum")

    assert registration.name == "momentum"
    assert [(member.byte_offset, member.num_bytes) for member in registration.members] == [(0, 3), (4, 8)]
    assert registration.total_bytes == 12
    assert SwapRegistry.get_entry_by_name("momentum").group_registration is registration


@pytest.mark.parametrize(
    "tensors, message",
    [
        ((), "at least one"),
        ((torch.ones(4)[::2],), "contiguous"),
        ((torch.ones(4),) * 2, "share storage"),
        ((torch.tensor([1 + 2j, 3 + 4j]).conj(),), "conjugate or negative"),
        ((torch._neg_view(torch.ones(4)),), "conjugate or negative"),
    ],
)
def test_register_group_rejects_invalid_storage(tensors, message):
    with pytest.raises(ValueError, match=message):
        swap_api.register_group(tensors, "invalid")


def test_single_member_group_retains_group_ownership():
    registration = swap_api.register_group((torch.ones(2),), "single")

    entry = SwapRegistry.get_entry_by_name("single")
    assert entry is not None
    assert entry.group_registration is registration
    assert len(entry.storage_tensors) == 1


def test_group_d2h_uses_one_packed_handle(monkeypatch):
    calls = []

    class Worker:
        def enqueue(self, *args):
            calls.append(("release", args))

    def fake_group(tensors, offsets, total_bytes, stream, *, owner):
        calls.append(("group", tensors, offsets, total_bytes, stream, owner))
        return SwapGroupHandle(tensors_npu=tensors, offsets=offsets, transfer="D2H")

    monkeypatch.setattr(product_engine, "d2h_group", fake_group)
    monkeypatch.setattr(product_engine.SwapEngine, "_ready", True)
    monkeypatch.setattr(product_engine.SwapEngine, "_handles", {})
    monkeypatch.setattr(product_engine.SwapEngine, "_offload_stream", object())
    monkeypatch.setattr(product_engine.SwapEngine, "_release_worker", Worker())
    registration = swap_api.register_group((torch.ones(2), torch.ones(3)), "bucket")

    product_engine.SwapEngine.execute(SwapAction("bucket", "", "D2H"))

    assert calls[0][0] == "group"
    assert calls[0][2] == tuple(member.byte_offset for member in registration.members)
    assert calls[0][3] == registration.total_bytes
    assert len(product_engine.SwapEngine._handles["bucket"]) == 1


def test_wait_device_if_needed_is_idempotent(monkeypatch):
    waits = []
    event = object()
    handle = SwapGroupHandle(transfer="H2D", swap_event=event)
    fake_npu = SimpleNamespace(npu=SimpleNamespace(current_stream=lambda: SimpleNamespace(wait_event=waits.append)))
    monkeypatch.setattr(product_engine, "torch_npu", fake_npu)
    monkeypatch.setattr(product_engine.SwapEngine, "_ready", True)
    monkeypatch.setattr(product_engine.SwapEngine, "_handles", {"bucket": (handle,)})
    monkeypatch.setattr(product_engine.SwapEngine, "_release_worker", object())

    swap_api.wait_device_if_needed("bucket")
    swap_api.wait_device_if_needed("bucket")

    assert waits == [event]
    assert product_engine.SwapEngine.handle_phase("bucket") == "H2D_WAITED"


def test_release_npu_releases_every_group_member():
    first = torch.ones(2)
    second = torch.ones(3)

    product_engine._release_npu(SwapGroupHandle(tensors_npu=(first, second)))

    assert first.untyped_storage().size() == 0
    assert second.untyped_storage().size() == 0


def test_storage_copy_does_not_bump_destination_autograd_version():
    value = torch.arange(4.0, requires_grad=True)
    expected = value.detach().clone()
    loss = value.square().sum()
    version = value._version

    _copy_logical_storage(expected, value)

    assert value._version == version
    loss.backward()
    torch.testing.assert_close(value.grad, 2 * expected)


@pytest.fixture
def cpu_engine(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from torchtitan_npu.extensions.novaswap import swap_primitive

    # Use CPU storage with synchronous copies and execute releases immediately.
    stream = Mock()
    npu = SimpleNamespace(Event=Mock, stream=lambda _: nullcontext(), current_stream=lambda: stream)
    monkeypatch.setattr(product_engine, "torch_npu", SimpleNamespace(npu=npu))
    monkeypatch.setattr(swap_primitive, "torch_npu", SimpleNamespace(npu=npu))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    monkeypatch.setattr(
        swap_primitive.PinnedCpuStorage, "allocate", lambda size, owner: torch.empty(size, dtype=torch.uint8)
    )

    def release(name, handle, target):
        if target == "npu":
            product_engine._release_npu(handle)

    worker = Mock()
    worker.enqueue.side_effect = release
    engine = product_engine.SwapEngine
    monkeypatch.setattr(engine, "_ready", True)
    monkeypatch.setattr(engine, "_handles", {})
    monkeypatch.setattr(engine, "_offload_stream", stream)
    monkeypatch.setattr(engine, "_prefetch_stream", stream)
    monkeypatch.setattr(engine, "_release_worker", worker)
    return engine


def test_batched_snapshot_restores_registered_shapes_and_preserves_source_aliases(cpu_engine):
    sources = [torch.arange(12.0).reshape(2, 2, 3), torch.arange(6).reshape(3, 2)]
    aliases = [source.detach() for source in sources]
    expected = [source.clone() for source in sources]
    names = ["block.input", "moe.input"]

    swap_api.offload_snapshot_many(names, sources)
    swap_api.restore_many(names)
    for name, alias, reference in zip(names, aliases, expected, strict=True):
        swap_api.wait_device_if_needed(name)
        restored = swap_api.pop_tensor_by_name(name, device_waited=True)
        torch.testing.assert_close(restored, reference)
        assert alias.untyped_storage().nbytes() == reference.nbytes
        torch.testing.assert_close(alias, reference)


def test_batch_restore_mixed_phases_and_repeated_offload(cpu_engine):
    sources = [torch.arange(4.0), torch.arange(6.0)]
    expected = [source.clone() for source in sources]
    names = ["a", "b"]
    for name, source in zip(names, sources, strict=True):
        swap_api.register_tensor(source, name)
    swap_api.offload_many(names)
    assert all(source.untyped_storage().nbytes() == 0 for source in sources)
    with pytest.raises(AssertionError, match="WAIT_DEVICE"):
        swap_api.offload_many(names)
    swap_api.restore_many(["a"])
    first = cpu_engine._handles["a"][0]
    swap_api.restore_many(names)
    assert cpu_engine._handles["a"][0] is first
    for name, reference in zip(names, expected, strict=True):
        swap_api.wait_device_if_needed(name)
        torch.testing.assert_close(swap_api.pop_tensor_by_name(name, device_waited=True), reference)
    assert not cpu_engine._handles and not SwapRegistry.get_all_tensor_names()


def test_batch_fallback_restores_all_storage_handles(cpu_engine):
    expected = [torch.arange(4.0), torch.arange(6.0)]
    swap_api.register_tensor([tensor.clone() for tensor in expected], "multi")
    swap_api.offload_many(["multi"])
    swap_api.restore_many(["multi"])
    swap_api.wait_device_if_needed("multi")
    torch.testing.assert_close(swap_api.pop_tensor_by_name("multi", device_waited=True), tuple(expected))


def test_failed_snapshot_registration_keeps_existing_entry(cpu_engine):
    swap_api.register_tensor(torch.ones(3), "taken")
    original = SwapRegistry.get_entry_by_name("taken")
    with pytest.raises(ValueError, match="already registered"):
        swap_api.offload_snapshot_many(["new", "taken"], [torch.zeros(4), torch.zeros(4)])
    assert SwapRegistry.get_entry_by_name("new") is None
    assert SwapRegistry.get_entry_by_name("taken") is original


def test_failed_batch_allocation_returns_partial_buffers(monkeypatch):
    from unittest.mock import Mock

    from torchtitan_npu.extensions.novaswap import swap_primitive

    buffer = torch.empty(8, dtype=torch.uint8)
    allocate = Mock(side_effect=[buffer, RuntimeError("pool exhausted")])
    free = Mock()
    monkeypatch.setattr(swap_primitive.PinnedCpuStorage, "allocate", allocate)
    monkeypatch.setattr(swap_primitive.PinnedCpuStorage, "free", free)
    with pytest.raises(RuntimeError, match="pool exhausted"):
        swap_primitive.d2h_many([torch.ones(2), torch.ones(2)], None, ["a", "b"])
    free.assert_called_once_with(buffer, owner="a")


def test_single_snapshot_round_trip_keeps_source_independent(cpu_engine):
    source = torch.arange(6).reshape(2, 3)
    expected = source.clone()
    swap_api.offload_snapshot("single", source)
    source.zero_()
    swap_api.restore("single")
    swap_api.wait_device_if_needed("single")
    result = swap_api.pop_tensor_by_name("single", device_waited=True)
    torch.testing.assert_close(result, expected)
    assert result.data_ptr() != source.data_ptr()


def test_offload_many_rejects_storage_alias_before_submission(cpu_engine):
    source = torch.arange(4)
    swap_api.register_tensor(source, "a")
    swap_api.register_tensor(source.detach(), "alias")
    with pytest.raises(ValueError, match="aliased storage"):
        swap_api.offload_many(["a", "alias"])
    assert not cpu_engine._handles
    torch.testing.assert_close(source, torch.arange(4))


def test_invalid_later_d2h_phase_keeps_first_tensor_resident(cpu_engine):
    source = torch.arange(4)
    swap_api.register_tensor(source, "first")
    swap_api.register_tensor(torch.ones(2), "second")
    swap_api.offload("second")
    with pytest.raises(AssertionError, match="WAIT_DEVICE"):
        swap_api.offload_many(["first", "second"])
    assert swap_api.get_handle_phase("first") is None
    torch.testing.assert_close(source, torch.arange(4))


@pytest.mark.parametrize("failure", ["size", "copy"])
def test_failed_batch_restore_preserves_snapshots_for_retry(cpu_engine, monkeypatch, failure):
    from torchtitan_npu.extensions.novaswap import swap_primitive

    names = ["a", "b"]
    values = [torch.arange(4), torch.arange(2)]
    swap_api.offload_snapshot_many(names, values)
    handles = [cpu_engine._handles[name][0] for name in names]

    def fail_copy(*args, **kwargs):
        raise RuntimeError("copy failed")

    with monkeypatch.context() as patch:
        if failure == "size":
            patch.setattr(handles[1], "snapshot_shape", torch.Size([3]))
        else:
            patch.setattr(swap_primitive, "_foreach_copy_", fail_copy)
        with pytest.raises((ValueError, RuntimeError), match=r"sizes do not match|copy failed"):
            swap_api.restore_many(names)

    assert all(
        handle.tensor_npu.shape == (0,) and handle.tensor_npu.untyped_storage().nbytes() == 0 for handle in handles
    )
    swap_api.restore_many(names)
    for name, expected in zip(names, values, strict=True):
        swap_api.wait_device_if_needed(name)
        torch.testing.assert_close(swap_api.pop_tensor_by_name(name, device_waited=True), expected)


@pytest.mark.parametrize("kind", ["conj", "neg"])
def test_swap_apis_reject_conj_and_neg_views(cpu_engine, kind):
    if kind == "conj":
        view = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex64).conj()
        expected = torch.tensor([1 - 2j, 3 - 4j], dtype=torch.complex64)
    else:
        view = torch._neg_view(torch.tensor([1.0, 2.0]))
        expected = torch.tensor([-1.0, -2.0])

    with pytest.raises(ValueError, match="conjugate or negative"):
        swap_api.offload_snapshot("single_view", view)
    assert not cpu_engine._handles and not SwapRegistry.get_all_tensor_names()

    with pytest.raises(ValueError, match="conjugate or negative"):
        swap_api.offload_snapshot_many(["ok", "bad_view"], [torch.arange(4.0), view])
    assert not cpu_engine._handles and not SwapRegistry.get_all_tensor_names()

    swap_api.register_tensor(view, "registered_view")
    with pytest.raises(ValueError, match="conjugate or negative"):
        swap_api.offload_many(["registered_view"])
    assert not cpu_engine._handles
    assert view.untyped_storage().nbytes() == view.numel() * view.element_size()
    assert torch.equal(view, expected)


def test_snapshot_round_trip_preserves_resolved_logical_values(cpu_engine):
    resolved_conj = torch.tensor([1 + 2j, 3 - 4j], dtype=torch.complex64).conj().resolve_conj()
    resolved_neg = torch._neg_view(torch.tensor([1.5, -2.5])).resolve_neg()
    sources = [resolved_conj, resolved_neg]
    expected = [
        torch.tensor([1 - 2j, 3 + 4j], dtype=torch.complex64),
        torch.tensor([-1.5, 2.5]),
    ]
    names = ["resolved_conj", "resolved_neg"]

    swap_api.offload_snapshot_many(names, sources)
    for source in sources:
        source.zero_()
    swap_api.restore_many(names)
    for name, reference in zip(names, expected, strict=True):
        swap_api.wait_device_if_needed(name)
        restored = swap_api.pop_tensor_by_name(name, device_waited=True)
        assert not restored.is_conj() and not restored.is_neg()
        assert torch.equal(restored, reference)
