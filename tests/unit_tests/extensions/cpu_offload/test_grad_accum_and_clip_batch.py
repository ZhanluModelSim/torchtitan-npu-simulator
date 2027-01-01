# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Regression tests for batched grad_clip H2D and dual-stream grad_accum."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch_npu
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor.placement_types import Shard

from torchtitan_npu.extensions.cpu_offload.staging import TransferHandle
from torchtitan_npu.extensions.distributed import grad_accum, grad_clip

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

    def wait_event(self, event) -> None:
        self.waited_events.append(event)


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
        mesh=cast("Any", mesh),
        placements=(Shard(0),),
        tensor_meta=TensorMeta(shape=global_shape, stride=local.stride(), dtype=local.dtype),
    )
    return DTensor(local, spec, requires_grad=False)


@pytest.mark.cpu
def test_grad_clip_cached_batches_uses_submit_h2d_batch_and_splits_boundaries(monkeypatch) -> None:
    calls: list[dict[str, object]] = []
    staging_stream = _FakeStream("clip-h2d")

    single_calls: list[dict[str, object]] = []

    class _FakeStaging:
        stream = staging_stream

        def submit_h2d(self, source, destination, *, stream=None, track=True):
            single_calls.append(
                {
                    "dtype": source.dtype,
                    "bytes": source.numel() * source.element_size(),
                    "stream": stream,
                    "track": track,
                }
            )
            return TransferHandle(_FakeEvent())

        def submit_h2d_batch(self, sources, destinations, *, stream=None, track=True, assume_pinned=False):
            calls.append(
                {
                    "count": len(sources),
                    "dtype": sources[0].dtype,
                    "bytes": sum(s.numel() * s.element_size() for s in sources),
                    "stream": stream,
                    "track": track,
                    "assume_pinned": assume_pinned,
                }
            )
            return TransferHandle(_FakeEvent())

    pipeline = SimpleNamespace(device=torch.device("cpu"), staging=_FakeStaging())

    pinned_ptrs: set[int] = set()
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self, device=None: self.data_ptr() in pinned_ptrs)
    monkeypatch.setattr(grad_clip, "_CHUNK_BYTES", 32)
    monkeypatch.setattr(grad_clip, "_CLIP_BATCH_BYTES", 64)
    monkeypatch.setattr(grad_clip, "_CLIP_BATCH_MAX_TENSORS", 2)

    p1 = torch.ones((4,), dtype=torch.bfloat16)
    p2 = torch.ones((4,), dtype=torch.bfloat16)
    p3 = torch.ones((4,), dtype=torch.bfloat16)
    p4 = torch.ones((4,), dtype=torch.float32)
    p4_pageable = torch.ones((2,), dtype=torch.float32)
    p5 = torch.ones((20,), dtype=torch.float32)
    for t in (p1, p2, p3, p4):
        pinned_ptrs.add(t.data_ptr())

    param_grads = [(torch.nn.Parameter(torch.empty(1)), _cpu_dtensor(t)) for t in (p1, p2, p3, p4, p4_pageable, p5)]
    cache_entries: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    handles = list(grad_clip._cached_batches(cast("Any", param_grads), cast("Any", pipeline), cache_entries))

    assert len(cache_entries) == 6
    assert len(handles) == len(calls) + len(single_calls) == 7
    assert calls == [
        {
            "count": 2,
            "dtype": torch.bfloat16,
            "bytes": 16,
            "stream": staging_stream,
            "track": False,
            "assume_pinned": True,
        },
        {
            "count": 1,
            "dtype": torch.bfloat16,
            "bytes": 8,
            "stream": staging_stream,
            "track": False,
            "assume_pinned": True,
        },
        {
            "count": 1,
            "dtype": torch.float32,
            "bytes": 16,
            "stream": staging_stream,
            "track": False,
            "assume_pinned": True,
        },
        {
            "count": 1,
            "dtype": torch.float32,
            "bytes": 8,
            "stream": staging_stream,
            "track": True,
            "assume_pinned": False,
        },
    ]
    assert [c["bytes"] for c in single_calls] == [32, 32, 16]
    assert all(c["track"] is True and c["stream"] is staging_stream for c in single_calls)


@pytest.mark.cpu
def test_grad_accum_splits_h2d_and_d2h_streams_and_batches_up_to_256m(monkeypatch) -> None:
    h2d_stream = _FakeStream("accum-h2d")
    compute_stream = _FakeStream("accum-compute")
    d2h_stream = _FakeStream("accum-d2h")
    caller_stream = _FakeStream("caller")

    h2d_calls: list[dict[str, object]] = []
    d2h_calls: list[dict[str, object]] = []

    class _FakeStaging:
        stream = h2d_stream

        def submit_h2d_batch(self, sources, destinations, *, stream=None, track=True, assume_pinned=False):
            h2d_calls.append({"count": len(sources), "stream": stream, "track": track, "assume_pinned": assume_pinned})
            for s, d in zip(sources, destinations, strict=True):
                d.copy_(s)
            return TransferHandle(_FakeEvent())

        def submit_d2h_batch(
            self, sources, destinations, *, producer_stream=None, stream=None, track=True, assume_pinned=False
        ):
            d2h_calls.append(
                {
                    "count": len(sources),
                    "producer_stream": producer_stream,
                    "stream": stream,
                    "track": track,
                    "assume_pinned": assume_pinned,
                }
            )
            for s, d in zip(sources, destinations, strict=True):
                d.copy_(s)
            return TransferHandle(_FakeEvent())

    class _FakePipeline:
        @property
        def device(self) -> torch.device:
            return torch.device("cpu")

        def __init__(self) -> None:
            self.staging = _FakeStaging()
            self.compute_stream = compute_stream
            self.d2h_stream = d2h_stream
            self._slot = grad_accum._AccumSlot(torch.empty(0, dtype=torch.bfloat16))

        def batch_slot(self, dtype: torch.dtype, numel: int):
            if self._slot.buffer.numel() < numel:
                self._slot.buffer = torch.empty(numel, dtype=dtype)
            return self._slot

    fake_pipeline = _FakePipeline()
    monkeypatch.setattr(grad_accum, "_pipeline_for", lambda _dev: fake_pipeline)
    monkeypatch.setattr(grad_accum.torch_npu.npu, "Event", _FakeEvent)
    monkeypatch.setattr(grad_accum.torch_npu.npu, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self, device=None: True)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, _s: None)
    monkeypatch.setattr(grad_accum, "_CHUNK_BYTES", 64)
    monkeypatch.setattr(grad_accum, "_BATCH_ACCUM_CHUNK_BYTES", 256)

    grad_accum.clear()
    c1 = torch.full((48,), 1.0, dtype=torch.bfloat16)
    c2 = torch.full((48,), 2.0, dtype=torch.bfloat16)
    g1 = torch.full((48,), 0.5, dtype=torch.bfloat16)
    g2 = torch.full((48,), 1.5, dtype=torch.bfloat16)
    p1 = SimpleNamespace(sharded_param=SimpleNamespace(grad=c1))
    p2 = SimpleNamespace(sharded_param=SimpleNamespace(grad=c2))

    try:
        grad_accum.accumulate_cpu_grads([(p1, g1), (p2, g2)], torch.device("cpu"), stream=caller_stream)
    finally:
        grad_accum.clear()

    assert len(h2d_calls) == 1
    assert len(d2h_calls) == 1
    assert h2d_calls[0] == {"count": 2, "stream": h2d_stream, "track": False, "assume_pinned": True}
    assert d2h_calls[0] == {
        "count": 2,
        "producer_stream": compute_stream,
        "stream": d2h_stream,
        "track": False,
        "assume_pinned": True,
    }
    assert h2d_calls[0]["stream"] is not d2h_calls[0]["stream"]
    assert torch.equal(c1, torch.full((48,), 1.5, dtype=torch.bfloat16))
    assert torch.equal(c2, torch.full((48,), 3.5, dtype=torch.bfloat16))
    assert p1.grad_offload_event is p2.grad_offload_event


@requires_npu
def test_grad_accum_dual_stream_roundtrip_on_npu() -> None:
    device = torch.device("npu", torch_npu.npu.current_device())
    grad_accum.clear()
    try:
        c1 = torch.zeros((4096,), dtype=torch.bfloat16).pin_memory()
        c2 = torch.zeros((8192,), dtype=torch.bfloat16).pin_memory()
        p1 = SimpleNamespace(sharded_param=SimpleNamespace(grad=c1))
        p2 = SimpleNamespace(sharded_param=SimpleNamespace(grad=c2))
        stream = torch_npu.npu.current_stream(device)

        expected1 = torch.zeros_like(c1)
        expected2 = torch.zeros_like(c2)
        for step in range(4):
            g1 = torch.full((4096,), float(step + 1), dtype=torch.bfloat16, device=device)
            g2 = torch.full((8192,), float((step + 1) * 0.5), dtype=torch.bfloat16, device=device)
            expected1.add_(g1.cpu())
            expected2.add_(g2.cpu())
            grad_accum.accumulate_cpu_grads([(p1, g1), (p2, g2)], device, stream=stream)

        p1.grad_offload_event.synchronize()
        p2.grad_offload_event.synchronize()
        assert torch.equal(c1, expected1)
        assert torch.equal(c2, expected2)
    finally:
        grad_accum.clear()


@pytest.mark.cpu
def test_cached_local_norm_waits_staging_on_exception(monkeypatch) -> None:
    waited = 0

    class _FakeStaging:
        def wait(self) -> None:
            nonlocal waited
            waited += 1

    fake_pipeline = SimpleNamespace(device=torch.device("cpu"), staging=_FakeStaging())
    monkeypatch.setattr(grad_clip, "_pipeline", lambda _dev: fake_pipeline)
    monkeypatch.setattr(grad_clip.torch_npu.npu, "current_stream", lambda _dev: _FakeStream("caller"))

    def _boom(*_args, **_kwargs):
        yield TransferHandle(_FakeEvent())
        raise RuntimeError("norm boom")

    monkeypatch.setattr(grad_clip, "_cached_batches", _boom)
    with pytest.raises(RuntimeError, match="norm boom"):
        grad_clip._cached_local_norm([], torch.device("cpu"), 2.0, None)
    assert waited == 1


@pytest.mark.cpu
def test_batched_d2h_groups_by_dtype_and_skips_zero_numel(monkeypatch) -> None:
    dispatches: list[tuple[torch.dtype, int]] = []
    orig_foreach = torch._foreach_copy_

    def _spy(dsts, srcs, non_blocking=False):
        assert non_blocking is True
        assert len({t.dtype for t in srcs}) == 1
        dispatches.append((srcs[0].dtype, len(srcs)))
        return orig_foreach(dsts, srcs, non_blocking)

    monkeypatch.setattr(torch, "_foreach_copy_", _spy)
    bf_srcs = [torch.arange(4, dtype=torch.bfloat16) + i for i in range(3)]
    bf_dsts = [torch.zeros(4, dtype=torch.bfloat16) for _ in range(3)]
    d_zero, s_zero = torch.zeros(0, dtype=torch.bfloat16), torch.empty(0, dtype=torch.bfloat16)
    d_fp32, s_fp32 = torch.zeros(3, dtype=torch.float32), torch.arange(3, dtype=torch.float32)
    grad_accum._batched_d2h([*bf_srcs, s_zero, s_fp32], [*bf_dsts, d_zero, d_fp32])

    assert dispatches == [(torch.bfloat16, 3)]
    for d, s in zip(bf_dsts, bf_srcs, strict=True):
        assert torch.equal(d, s)
    assert torch.equal(d_fp32, s_fp32)


@pytest.mark.cpu
def test_accumulate_cpu_grads_chunks_waits_previous_and_validates_grad(monkeypatch) -> None:
    h2d_stream = _FakeStream("h2d")
    compute_stream = _FakeStream("compute")
    d2h_stream = _FakeStream("d2h")
    caller_stream = _FakeStream("caller")
    chunks: list[int] = []

    class _FakeStaging:
        stream = h2d_stream

        def submit_h2d_batch(self, sources, destinations, **_kwargs):
            chunks.append(sum(s.numel() for s in sources))
            for s, d in zip(sources, destinations, strict=True):
                d.copy_(s)
            return TransferHandle(_FakeEvent())

        def submit_d2h_batch(self, sources, destinations, **_kwargs):
            for s, d in zip(sources, destinations, strict=True):
                d.copy_(s)
            return TransferHandle(_FakeEvent())

    class _FakePipeline:
        @property
        def device(self) -> torch.device:
            return torch.device("cpu")

        def __init__(self) -> None:
            self.staging = _FakeStaging()
            self.compute_stream = compute_stream
            self.d2h_stream = d2h_stream
            self._slot = grad_accum._AccumSlot(torch.empty(0, dtype=torch.float32))

        def batch_slot(self, dtype: torch.dtype, numel: int):
            if self._slot.buffer.numel() < numel:
                self._slot.buffer = torch.empty(numel, dtype=dtype)
            return self._slot

    monkeypatch.setattr(grad_accum, "_pipeline_for", lambda _dev: _FakePipeline())
    monkeypatch.setattr(grad_accum.torch_npu.npu, "Event", _FakeEvent)
    monkeypatch.setattr(grad_accum.torch_npu.npu, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, _s: None)
    monkeypatch.setattr(grad_accum, "_BATCH_ACCUM_CHUNK_BYTES", 16)

    missing_param = SimpleNamespace(sharded_param=SimpleNamespace(grad=None))
    with pytest.raises(RuntimeError, match="canonical CPU gradient"):
        grad_accum.accumulate_cpu_grads([(missing_param, torch.ones(2))], torch.device("cpu"), stream=caller_stream)

    grad_accum.clear()
    prev_event = _FakeEvent()
    c_pinned = torch.ones((6,), dtype=torch.float32)
    c_pinned_2 = torch.full((2,), 5.0, dtype=torch.float32)
    c_pageable = torch.full((3,), 2.0, dtype=torch.float32)
    pinned_ptrs = {c_pinned.data_ptr(), c_pinned_2.data_ptr()}
    is_pinned_calls = 0

    def _spy_is_pinned(self, device=None):
        nonlocal is_pinned_calls
        is_pinned_calls += 1
        return self.data_ptr() in pinned_ptrs

    monkeypatch.setattr(torch.Tensor, "is_pinned", _spy_is_pinned)
    p_pinned = SimpleNamespace(sharded_param=SimpleNamespace(grad=c_pinned), grad_offload_event=prev_event)
    p_pinned_2 = SimpleNamespace(sharded_param=SimpleNamespace(grad=c_pinned_2), grad_offload_event=prev_event)
    p_pageable = SimpleNamespace(sharded_param=SimpleNamespace(grad=c_pageable), grad_offload_event=None)

    try:
        grad_accum.accumulate_cpu_grads(
            [
                (p_pinned, torch.full((6,), 3.0)),
                (p_pinned_2, torch.full((2,), 1.0)),
                (p_pageable, torch.full((3,), 4.0)),
            ],
            torch.device("cpu"),
            stream=caller_stream,
        )
        assert h2d_stream.waited_events == [prev_event]
        assert chunks == [4, 4]
        assert torch.equal(c_pinned, torch.full((6,), 4.0))
        assert torch.equal(c_pinned_2, torch.full((2,), 6.0))
        assert torch.equal(c_pageable, torch.full((3,), 6.0))
        first_calls = is_pinned_calls
        grad_accum.accumulate_cpu_grads(
            [(p_pinned, torch.ones((6,))), (p_pinned_2, torch.ones((2,)))],
            torch.device("cpu"),
            stream=caller_stream,
        )
        assert is_pinned_calls == first_calls
    finally:
        grad_accum.clear()


@pytest.mark.cpu
def test_accum_pipeline_close_cleans_staging_and_slabs_on_wait_error() -> None:
    closed = 0

    class _FakeStaging:
        def close(self) -> None:
            nonlocal closed
            closed += 1

    class _FailingRelease:
        def wait(self) -> None:
            raise RuntimeError("sticky stream error")

    pipeline = grad_accum._AccumPipeline.__new__(grad_accum._AccumPipeline)
    pipeline.staging = cast("Any", _FakeStaging())
    pipeline._slots = {}
    pipeline._next_slot = {}
    pipeline._batch_slots = {
        torch.float32: [grad_accum._AccumSlot(torch.empty(4), release=cast("Any", _FailingRelease()))]
    }
    pipeline._batch_next = {torch.float32: 1}

    with pytest.raises(RuntimeError, match="sticky stream error"):
        pipeline.close()
    assert closed == 1
    assert pipeline._batch_slots == {}
    assert pipeline._batch_next == {}


@pytest.mark.cpu
def test_finish_norm_records_ready_event_on_caller_stream(monkeypatch) -> None:
    compute_stream = _FakeStream("clip-compute")
    caller_stream = _FakeStream("caller")
    entered_streams: list[object] = []

    def _fake_stream_ctx(stream):
        entered_streams.append(stream)
        return nullcontext()

    monkeypatch.setattr(grad_clip.torch_npu.npu, "Event", _FakeEvent)
    monkeypatch.setattr(grad_clip.torch_npu.npu, "current_stream", lambda _dev: caller_stream)
    monkeypatch.setattr(grad_clip.torch_npu.npu, "stream", _fake_stream_ctx)
    monkeypatch.setattr(grad_clip.dist, "is_initialized", lambda: False)

    groups = {
        (0, ()): grad_clip._NormGroup(
            mesh=None,
            reduce_dims=(),
            value=torch.tensor(9.0, dtype=torch.float32),
        )
    }
    total, ready = grad_clip._finish_norm(groups, torch.device("cpu"), 2.0, None, compute_stream)

    assert total.item() == pytest.approx(3.0)
    assert entered_streams == [caller_stream]
    assert len(caller_stream.waited_events) == 1
    assert caller_stream.waited_events[0].recorded_on == [compute_stream]
    assert ready.recorded_on == [caller_stream]
