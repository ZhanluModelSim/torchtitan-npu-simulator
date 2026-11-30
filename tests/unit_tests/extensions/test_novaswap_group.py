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
    ],
    ids=("empty-group", "noncontiguous-tensor", "shared-storage"),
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
    value.untyped_storage().fill_(0)

    _copy_logical_storage(expected, value)

    torch.testing.assert_close(value, expected)
    loss.backward()
    torch.testing.assert_close(value.grad, 2 * expected)


def test_storage_copy_rejects_broadcast_without_writing():
    source = torch.tensor([7], dtype=torch.uint8)
    destination = torch.zeros(100, dtype=torch.uint8)

    with pytest.raises(RuntimeError, match="size does not match"):
        _copy_logical_storage(source, destination)

    torch.testing.assert_close(destination, torch.zeros_like(destination))


def test_retire_group_protects_every_member(monkeypatch):
    stream = object()
    recorded = []
    members = tuple(SimpleNamespace(record_stream=recorded.append) for _ in range(2))
    handle = SwapGroupHandle(tensors_npu=members, transfer="H2D", device_waited=True)
    engine = product_engine.SwapEngine
    releases = []
    monkeypatch.setattr(engine, "_handles", {"group": (handle,)})
    monkeypatch.setattr(engine, "_release_worker", SimpleNamespace(enqueue=lambda *args: releases.append(args)))
    monkeypatch.setattr(
        product_engine, "torch_npu", SimpleNamespace(npu=SimpleNamespace(current_stream=lambda: stream))
    )
    engine.remove_device_waited("group")
    assert recorded == [stream, stream]
    assert len(releases) == 1
    assert releases[0][2] == "cpu"


def test_empty_replica_rank_keeps_adapter_gradient_without_decoding(monkeypatch):
    from torchtitan_npu.extensions.experiment.moe_offload.packed_replicas import ADAPTER_NAMES, PackedReplicaBank
    from torchtitan_npu.extensions.experiment.moe_offload.replica_layout import ReplicaLayout

    layout = ReplicaLayout([[1], [0]], 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    bank = PackedReplicaBank(layout, object())
    factors = {key: torch.ones((1, 2, 2), requires_grad=True) for key in ADAPTER_NAMES}
    owner = SimpleNamespace(get_parameter=factors.__getitem__)
    calls = []

    def exchange(local, *, trainable):
        calls.append(trainable)
        return local

    monkeypatch.setattr(bank, "_rows", exchange)
    weights = bank.weights(owner, torch.empty(0, dtype=torch.long))
    assert calls == [True]
    weights[ADAPTER_NAMES[0]].sum().backward()
    for factor in factors.values():
        torch.testing.assert_close(factor.grad, torch.zeros_like(factor))


def test_placement_digest_rejects_peer_with_different_slot_ids(monkeypatch):
    from torchtitan_npu.extensions.experiment.moe_offload.replica_routing import verify_replica_placement

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)

    def gather(peers, local, *, group):
        peers[0].copy_(local)
        peers[1].copy_(local)
        peers[1][0] ^= 1

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    with pytest.raises(ValueError, match="across EP ranks"):
        verify_replica_placement("01" * 32, object(), torch.device("cpu"))
