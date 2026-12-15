# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Regression tests for Muon stream separation and pinned CPU momentum."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch_npu
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor.placement_types import Shard

from torchtitan_npu.extensions.cpu_offload import cpu_offload_muon
from torchtitan_npu.extensions.cpu_offload.staging import CpuStaging

requires_npu = pytest.mark.skipif(not torch_npu.npu.is_available(), reason="NPU not available")


class _FakeEvent:
    def __init__(self) -> None:
        self.recorded_on: list[object] = []

    def record(self, stream=None) -> None:
        self.recorded_on.append(stream)

    def synchronize(self) -> None:
        pass


class _FakeStream:
    def __init__(self, name: str) -> None:
        self.name = name
        self.waited_events: list[object] = []
        self.waited_streams: list[object] = []

    def wait_event(self, event) -> None:
        self.waited_events.append(event)

    def wait_stream(self, stream) -> None:
        self.waited_streams.append(stream)


class _FakeMesh:
    device_type = "npu"
    ndim = 1

    def size(self, dim: int = 0) -> int:
        return 2

    def get_coordinate(self) -> list[int]:
        return [0]


def _cpu_dtensor(local: torch.Tensor) -> DTensor:
    mesh = _FakeMesh()
    global_shape = torch.Size([local.shape[0] * 2, *local.shape[1:]])
    spec = DTensorSpec(
        mesh=mesh,
        placements=(Shard(0),),
        tensor_meta=TensorMeta(shape=global_shape, stride=local.stride(), dtype=local.dtype),
    )
    return DTensor(local, spec, requires_grad=False)


def test_local_prefetch_runtime_separates_finalize_stream_from_local_stream(monkeypatch) -> None:
    created: list[_FakeStream] = []

    def make_stream(*, device):
        s = _FakeStream(f"stream-{len(created)}")
        created.append(s)
        return s

    monkeypatch.setattr(cpu_offload_muon.torch_npu.npu, "Stream", make_stream)

    local_stream = _FakeStream("local")
    runtime = cpu_offload_muon.LocalPrefetchRuntime(torch.device("npu:0"), local_stream=local_stream)

    assert runtime._prep_stream is not local_stream
    assert runtime._finalize_stream is not local_stream
    assert runtime._finalize_stream is not runtime._prep_stream

    active_streams: list[object] = []

    class _FakeHandle:
        def stream(self, s):
            class _Ctx:
                def __enter__(self):
                    active_streams.append(s)

                def __exit__(self, *exc):
                    return False

            return _Ctx()

        Event = _FakeEvent

    transfer_stream = _FakeStream("transfer")
    slot = SimpleNamespace(
        compute_done=_FakeEvent(),
        done=_FakeEvent(),
        buffers=SimpleNamespace(record_compute_stream=lambda _s: None),
    )
    context = SimpleNamespace(
        device_handle=_FakeHandle(),
        transfer_stream=transfer_stream,
        slots=(slot,),
    )
    runtime._communication_events = {
        id(slot): cpu_offload_muon._CommunicationEvents(_FakeEvent(), _FakeEvent()),
    }
    work = SimpleNamespace(
        slot=slot,
        storage_buffer=torch.empty(2),
        compute_fragment_buffer=torch.empty(2),
        plan=SimpleNamespace(compute_to_storage_schedule=object(), redistributed_items=()),
    )

    monkeypatch.setattr(cpu_offload_muon, "_execute_packed_all_to_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(cpu_offload_muon, "_finalize_redistributed", lambda *_a, **_kw: None)

    runtime._enqueue_compute_to_storage(work, context, finalize=lambda *_a: None)

    assert active_streams == [transfer_stream, runtime._finalize_stream]
    assert local_stream not in active_streams
    assert slot.done.recorded_on == [runtime._finalize_stream]
    assert runtime._communication_events[id(slot)].reverse_ready in runtime._finalize_stream.waited_events


@requires_npu
def test_muon_pinned_momentum_allocation_and_restore_on_npu() -> None:
    from torchtitan.distributed.flex_shard.dist_muon import _storage_layout_signature

    device = torch.device("npu", torch_npu.npu.current_device())
    staging = CpuStaging(device, owner="test-muon-pin")
    try:
        opt = object.__new__(cpu_offload_muon.CpuOffloadDistributedMuon)
        opt._offload_states = True
        opt._compute_device = device
        opt._momentum_pool = None
        opt.state = {}

        grad_local = torch.randn((16, 32), dtype=torch.bfloat16, device="cpu")
        grad_dt = _cpu_dtensor(grad_local)
        momentum = opt._allocate_pinned_momentum(grad_dt)

        assert isinstance(momentum, DTensor)
        local_mom = momentum.to_local()
        assert local_mom.device.type == "cpu"
        assert local_mom.is_pinned()
        assert torch.count_nonzero(local_mom) == 0
        assert _storage_layout_signature(momentum) == _storage_layout_signature(grad_dt)

        restored_values = torch.arange(16 * 32, dtype=torch.bfloat16).view(16, 32)
        restored_dt = _cpu_dtensor(restored_values)
        assert not restored_dt.to_local().is_pinned()

        key = object()
        opt.state[key] = {"momentum_buffer": restored_dt}
        orig_super_load = cpu_offload_muon.DistMuon.load_state_dict
        cpu_offload_muon.DistMuon.load_state_dict = lambda self, _sd: None
        try:
            opt.load_state_dict({})
        finally:
            cpu_offload_muon.DistMuon.load_state_dict = orig_super_load

        repinned = opt.state[key]["momentum_buffer"]
        assert isinstance(repinned, DTensor)
        assert repinned.to_local().is_pinned()
        assert torch.equal(repinned.to_local(), restored_values)
        assert _storage_layout_signature(repinned) == _storage_layout_signature(restored_dt)
    finally:
        staging.close()


class _RecordingDeviceTensor:
    def __init__(self, name: str, device_type: str = "npu") -> None:
        self.name = name
        self.device = torch.device(device_type)
        self.recorded_streams: list[object] = []

    def record_stream(self, stream) -> None:
        self.recorded_streams.append(stream)


def _make_fake_handle(caller_stream: _FakeStream, active: list[object] | None = None):
    class _Handle:
        Event = _FakeEvent

        def current_stream(self, _device):
            return caller_stream

        def stream(self, s):
            class _Ctx:
                def __enter__(self):
                    if active is not None:
                        active.append(s)

                def __exit__(self, *exc):
                    return False

            return _Ctx()

    return _Handle()


def test_deferred_parameter_prefetch_order_across_buckets_and_local_items(monkeypatch) -> None:
    from torchtitan.distributed.flex_shard import _optimizer_reshard_runtime as upstream_rt

    created: list[_FakeStream] = []
    monkeypatch.setattr(
        cpu_offload_muon.torch_npu.npu,
        "Stream",
        lambda *, device: created.append(_FakeStream(f"s{len(created)}")) or created[-1],
    )
    caller = _FakeStream("caller")
    transfer = _FakeStream("transfer")
    local_stream = _FakeStream("local")
    handle = _make_fake_handle(caller)

    runtime = cpu_offload_muon.LocalPrefetchRuntime(torch.device("npu:0"), local_stream=local_stream)

    def _make_slot():
        bufs = SimpleNamespace(
            communication_buffers=lambda _plan: (torch.empty(1), torch.empty(1)),
            record_compute_stream=lambda _s: None,
            compute_buffer=lambda shape, *, dtype, device: torch.empty(shape, dtype=dtype),
        )
        return SimpleNamespace(
            buffers=bufs,
            compute_input_ready=_FakeEvent(),
            compute_done=_FakeEvent(),
            done=_FakeEvent(),
        )

    context = SimpleNamespace(device_handle=handle, transfer_stream=transfer, slots=(_make_slot(), _make_slot()))
    runtime._context = context
    runtime._ensure_events(context, compute_stream=caller)
    for lslot in runtime._local_slots:
        lslot.buffers = SimpleNamespace(
            compute_buffer=lambda shape, *, dtype, device: torch.empty(shape, dtype=dtype),
            record_compute_stream=lambda _s: None,
        )

    events: list[tuple[str, str]] = []
    muon = object.__new__(cpu_offload_muon.CpuOffloadDistributedMuon)
    muon._staging = SimpleNamespace(stream=_FakeStream("staging"))
    muon._offload_states = True
    muon._clip_channel = None
    muon._prefetched_parameters = {}
    muon._prefetched_momenta = {}
    muon._pending_parameter_prefetch = []
    muon._pending_d2h = []

    def fake_prefetch_momenta(items, *, stream):
        for it in items:
            events.append(("mom", it.fqn))

    def fake_prefetch_parameters(items, *, stream, bucket=None):
        for it in items:
            events.append(("weight", it.fqn))
            muon._prefetched_parameters[id(it)] = (torch.empty(1), bucket)

    from dataclasses import dataclass

    @dataclass
    class _FakePlan:
        unredistributed_items: tuple[object, ...]
        redistributed_items: tuple[object, ...]
        storage_to_compute_schedule: object
        compute_to_storage_schedule: object

    def fake_prepare(_self, it, _buf):
        if it.is_local:
            events.append(("mom", it.fqn))

    def fake_finalize(_self, it, _buf):
        assert id(it) in muon._prefetched_parameters, f"{it.fqn} weights missing at finalize"
        muon._prefetched_parameters.pop(id(it))

    muon._prefetch_bucket_momenta = fake_prefetch_momenta
    muon._prefetch_parameters = fake_prefetch_parameters
    muon._flush_parameter_d2h = lambda: None
    muon._prepare_local = fake_prepare.__get__(muon, cpu_offload_muon.CpuOffloadDistributedMuon)
    muon._apply_update = fake_finalize.__get__(muon, cpu_offload_muon.CpuOffloadDistributedMuon)

    monkeypatch.setattr(cpu_offload_muon, "_execute_packed_all_to_all", lambda *_a, **_kw: None)
    monkeypatch.setattr(cpu_offload_muon, "_prepare_redistributed", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        cpu_offload_muon,
        "_finalize_redistributed",
        lambda work, _bufs, *, finalize: [finalize(it, torch.empty(1)) for it in work.plan.redistributed_items],
    )
    monkeypatch.setattr(upstream_rt, "_compute_redistributed", lambda *_a, **_kw: None)

    # 1) 4 redistributed buckets: each B_{k+1} momentum H2D must precede B_k weight H2D.
    buckets = [
        _FakePlan(
            unredistributed_items=(),
            redistributed_items=(SimpleNamespace(fqn=f"B{i}", is_local=False),),
            storage_to_compute_schedule=object(),
            compute_to_storage_schedule=object(),
        )
        for i in range(4)
    ]
    runtime.run(
        buckets,
        local_tensor_spec=lambda _it: (torch.Size((1,)), torch.float32, torch.device("cpu")),
        prepare=muon._prepare_local,
        compute=lambda *_a: None,
        finalize=muon._apply_update,
    )
    assert events == [
        ("mom", "B0"),
        ("mom", "B1"),
        ("weight", "B0"),
        ("mom", "B2"),
        ("weight", "B1"),
        ("mom", "B3"),
        ("weight", "B2"),
        ("weight", "B3"),
    ]
    assert not muon._pending_parameter_prefetch

    # 2) Single redistributed bucket still flushes its deferred weights before finalize.
    events.clear()
    runtime.run(
        buckets[:1],
        local_tensor_spec=lambda _it: (torch.Size((1,)), torch.float32, torch.device("cpu")),
        prepare=muon._prepare_local,
        compute=lambda *_a: None,
        finalize=muon._apply_update,
    )
    assert events == [("mom", "B0"), ("weight", "B0")]
    assert not muon._pending_parameter_prefetch

    # 3) 4 rolling local items: I_{k+1} momentum H2D must precede I_k weight H2D.
    events.clear()
    local_items = tuple(SimpleNamespace(fqn=f"I{i}", is_local=True) for i in range(4))
    runtime._defer_parameter_prefetch_enabled = True
    try:
        runtime._run_local_items(
            local_items,
            context,
            caller,
            local_tensor_spec=lambda _it: (torch.Size((1,)), torch.float32, torch.device("cpu")),
            prepare=muon._prepare_local,
            compute=lambda *_a: None,
            finalize=muon._apply_update,
        )
    finally:
        runtime._defer_parameter_prefetch_enabled = False
    assert events == [
        ("mom", "I0"),
        ("mom", "I1"),
        ("weight", "I0"),
        ("mom", "I2"),
        ("weight", "I1"),
        ("mom", "I3"),
        ("weight", "I2"),
        ("weight", "I3"),
    ]
    assert not muon._pending_parameter_prefetch


def test_step_exception_waits_staging_and_clears_all_pending_state(monkeypatch) -> None:
    wait_calls = 0

    class _FakeStaging:
        stream = _FakeStream("staging")

        def wait(self) -> None:
            nonlocal wait_calls
            wait_calls += 1

    monkeypatch.setattr(cpu_offload_muon.torch_npu.npu, "current_stream", lambda _d: _FakeStream("caller"))
    monkeypatch.setattr(
        cpu_offload_muon.DistMuon,
        "step",
        lambda self, closure=None: (_ for _ in ()).throw(RuntimeError("step boom")),
    )

    opt = object.__new__(cpu_offload_muon.CpuOffloadDistributedMuon)
    opt._staging = _FakeStaging()
    opt._compute_device = torch.device("npu:0")
    opt._prefetched_parameters = {1: (torch.empty(1), object())}
    opt._prefetched_momenta = {1: (torch.empty(1), torch.empty(1))}
    opt._pending_parameter_prefetch = [cpu_offload_muon._WeightPrefetchBucket(())]
    opt._pending_d2h = [(torch.empty(1), torch.empty(1), object())]

    with pytest.raises(RuntimeError, match="step boom"):
        opt.step()

    assert wait_calls == 1
    assert not opt._prefetched_parameters
    assert not opt._prefetched_momenta
    assert not opt._pending_parameter_prefetch
    assert not opt._pending_d2h


def test_reserve_buffers_records_storage_streams_and_finalize_done_event(monkeypatch) -> None:
    created: list[_FakeStream] = []
    monkeypatch.setattr(
        cpu_offload_muon.torch_npu.npu,
        "Stream",
        lambda *, device: created.append(_FakeStream(f"s{len(created)}")) or created[-1],
    )
    caller = _FakeStream("caller")
    transfer = _FakeStream("transfer")
    local_stream = _FakeStream("local")
    handle = _make_fake_handle(caller)

    storage_ex = _RecordingDeviceTensor("storage_exchange")
    storage_sc = _RecordingDeviceTensor("storage_scratch")
    compute_ex = _RecordingDeviceTensor("compute_exchange")
    compute_sc = _RecordingDeviceTensor("compute_scratch")
    reserved = SimpleNamespace(
        storage_exchange=storage_ex,
        storage_scratch=storage_sc,
        compute_exchange=compute_ex,
        compute_scratch=compute_sc,
    )
    slot = SimpleNamespace(
        buffers=SimpleNamespace(
            buffers={(torch.device("npu:0"), torch.float32): reserved},
            record_compute_stream=lambda s: compute_sc.record_stream(s),
        ),
        compute_input_ready=_FakeEvent(),
        compute_done=_FakeEvent(),
        done=_FakeEvent(),
    )
    context = SimpleNamespace(device_handle=handle, transfer_stream=transfer, slots=(slot,))

    def fake_super_reserve(self, remote_plans, *, local_tensor_spec):
        if self._context is None and remote_plans:
            self._context = context
            slot.compute_input_ready.record(transfer)
            slot.compute_done.record(caller)
            slot.done.record(transfer)

    monkeypatch.setattr(cpu_offload_muon._BucketedRedistributionRuntime, "reserve_buffers", fake_super_reserve)

    runtime = cpu_offload_muon.LocalPrefetchRuntime(torch.device("npu:0"), local_stream=local_stream)
    remote_plan = object.__new__(cpu_offload_muon._RedistributionBucketPlan)
    monkeypatch.setattr(cpu_offload_muon, "replace", lambda p, **_kw: p)
    remote_plan.unredistributed_items = ()

    runtime.reserve_buffers(
        [remote_plan], local_tensor_spec=lambda _it: (torch.Size((1,)), torch.float32, torch.device("cpu"))
    )

    assert slot.done.recorded_on == [transfer, runtime._finalize_stream]
    assert storage_ex.recorded_streams == [runtime._prep_stream, runtime._finalize_stream]
    assert storage_sc.recorded_streams == [runtime._prep_stream, runtime._finalize_stream]
    assert compute_ex.recorded_streams == []
    assert compute_sc.recorded_streams == []

    # Second reserve_buffers (replan) must not overwrite live slot.done.
    runtime.reserve_buffers(
        [remote_plan], local_tensor_spec=lambda _it: (torch.Size((1,)), torch.float32, torch.device("cpu"))
    )
    assert slot.done.recorded_on == [transfer, runtime._finalize_stream]
