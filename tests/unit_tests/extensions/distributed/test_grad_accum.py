# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.fsdp._fully_shard._fsdp_param import ShardedState

from torchtitan_npu.extensions.distributed import grad_accum

pytestmark = pytest.mark.cpu


class _RecordingAllGatherComm:
    """CPU fake for the allocation surface used by the copy-in planner."""

    def __init__(self) -> None:
        self.request: tuple[tuple[int, ...], torch.dtype, torch.device] | None = None

    def allocate(self, shape: tuple[int, ...], *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        self.request = (shape, dtype, device)
        return torch.empty(shape, dtype=dtype, device=device)


def test_copy_in_plan_uses_element_splits_for_uniform_dtype() -> None:
    sources = [torch.empty(2, dtype=torch.float32), torch.empty(3, dtype=torch.float16)]

    plan = grad_accum._build_all_gather_copy_in_plan(sources, [[torch.bfloat16], [torch.bfloat16]], [[2], [3]])

    assert plan.sources is sources
    assert plan.destination_dtypes == [torch.bfloat16, torch.bfloat16]
    assert plan.element_numels == [2, 3]
    assert plan.buffer_dtype == torch.bfloat16
    assert plan.input_split_sizes == [2, 3]
    assert plan.local_numel == 5


def test_copy_in_plan_uses_byte_splits_for_mixed_dtype() -> None:
    sources = [torch.empty(2, dtype=torch.float32), torch.empty(1, dtype=torch.float64)]

    plan = grad_accum._build_all_gather_copy_in_plan(sources, [[torch.bfloat16], [torch.float32]], [[2], [1]])

    assert plan.destination_dtypes == [torch.bfloat16, torch.float32]
    assert plan.element_numels == [2, 1]
    assert plan.buffer_dtype == torch.uint8
    assert plan.input_split_sizes == [4, 4]
    assert plan.local_numel == 8


def test_allocate_and_stage_uses_rank_slice_and_plan_metadata(monkeypatch) -> None:
    sources = [torch.empty(2, dtype=torch.float32), torch.empty(3, dtype=torch.float16)]
    plan = grad_accum._build_all_gather_copy_in_plan(sources, [[torch.bfloat16], [torch.bfloat16]], [[2], [3]])
    comm = _RecordingAllGatherComm()
    staged: dict[str, object] = {}
    copy_in_stream = object()

    def record_batched_h2d(actual_sources, destination, split_sizes, destination_dtypes, *, copy_in_stream) -> None:
        staged.update(
            sources=actual_sources,
            destination=destination,
            split_sizes=split_sizes,
            destination_dtypes=destination_dtypes,
            copy_in_stream=copy_in_stream,
        )

    monkeypatch.setattr(grad_accum, "_batched_h2d", record_batched_h2d)

    output, local_input = grad_accum._allocate_and_stage_all_gather_input(
        plan, comm, torch.device("cpu"), world_size=4, rank=2, copy_in_stream=copy_in_stream
    )

    assert comm.request == ((20,), torch.bfloat16, torch.device("cpu"))
    assert output.shape == (20,)
    assert local_input.shape == (5,)
    assert local_input.storage_offset() == 10
    assert staged["sources"] is sources
    assert staged["destination"] is local_input
    assert staged["split_sizes"] == [2, 3]
    assert staged["destination_dtypes"] == [torch.bfloat16, torch.bfloat16]
    assert staged["copy_in_stream"] is copy_in_stream


def test_cast_scratch_views_align_mixed_item_sizes() -> None:
    grad_accum.clear()
    stream = object()
    try:
        views = grad_accum._cast_scratch_views(
            torch.device("cpu"), [(1, torch.float16), (1, torch.float32), (1, torch.float64)], stream
        )
        base_pointer = views[0].data_ptr()
        assert [view.dtype for view in views] == [torch.float16, torch.float32, torch.float64]
        assert [view.data_ptr() - base_pointer for view in views] == [0, 4, 8]
    finally:
        grad_accum.clear()


@dataclass(frozen=True)
class _FakeStream:
    """CPU stand-in for stream wrappers with native-handle equality/hash."""

    handle: int


def test_cast_scratch_isolates_streams_and_reuses_equivalent_wrappers(monkeypatch) -> None:
    monkeypatch.setattr(grad_accum, "_CAST_SCRATCH", {})
    device = torch.device("cpu")
    stream = _FakeStream(1)
    first = grad_accum._cast_scratch_views(device, [(3, torch.float32)], stream)[0]
    first.fill_(1.5)
    second = grad_accum._cast_scratch_views(device, [(3, torch.float32)], _FakeStream(2))[0]
    second.fill_(-2.5)
    alias = _FakeStream(1)
    reused = grad_accum._cast_scratch_views(device, [(3, torch.float32)], alias)[0]

    assert alias is not stream
    assert reused.data_ptr() == first.data_ptr()
    torch.testing.assert_close(reused, torch.full((3,), 1.5))
    torch.testing.assert_close(second, torch.full((3,), -2.5))


def test_batched_h2d_uniform_direct_and_cast_uses_single_d2d_cast(monkeypatch) -> None:
    grad_accum.clear()
    stream = object()
    direct = torch.tensor([2], dtype=torch.bfloat16)
    cast = torch.tensor([1.5], dtype=torch.float32)
    destination = torch.empty(2, dtype=torch.bfloat16)
    dispatches = 0
    foreach_copy = torch._foreach_copy_

    def record_foreach_copy(*args, **kwargs):
        nonlocal dispatches
        dispatches += 1
        return foreach_copy(*args, **kwargs)

    monkeypatch.setattr(torch, "_foreach_copy_", record_foreach_copy)
    try:
        grad_accum._batched_h2d(
            [direct, cast], destination, [1, 1], [torch.bfloat16, torch.bfloat16], copy_in_stream=stream
        )
        assert dispatches == 1
        torch.testing.assert_close(destination, torch.tensor([2, 1.5], dtype=torch.bfloat16))
    finally:
        grad_accum.clear()


def test_batched_h2d_packs_unaligned_mixed_dtype_output(monkeypatch) -> None:
    grad_accum.clear()
    stream = object()
    direct_uint8 = torch.tensor([7], dtype=torch.uint8)
    cast_float = torch.tensor([1.5], dtype=torch.float16)
    direct_int = torch.tensor([2, -3, 4], dtype=torch.int16)
    destination = torch.empty(11, dtype=torch.uint8)
    dispatches = 0
    foreach_copy = torch._foreach_copy_

    def record_foreach_copy(*args, **kwargs):
        nonlocal dispatches
        dispatches += 1
        return foreach_copy(*args, **kwargs)

    monkeypatch.setattr(torch, "_foreach_copy_", record_foreach_copy)
    try:
        grad_accum._batched_h2d(
            [direct_uint8, cast_float, direct_int],
            destination,
            [1, 1, 3],
            [torch.uint8, torch.float32, torch.int16],
            copy_in_stream=stream,
        )

        expected = torch.cat(
            [
                direct_uint8.view(torch.uint8),
                cast_float.to(torch.float32).view(torch.uint8),
                direct_int.view(torch.uint8),
            ]
        )
        assert dispatches == 2
        assert torch.equal(destination, expected)
        # Aligned mixed-dtype cast writes directly into destination with 1 D2D cast and no byte-pack.
        dispatches = 0
        aligned_dst = torch.empty(8, dtype=torch.uint8)
        grad_accum._batched_h2d(
            [torch.tensor([1.5], dtype=torch.float16), torch.tensor([2, -3], dtype=torch.int16)],
            aligned_dst,
            [1, 2],
            [torch.float32, torch.int16],
            copy_in_stream=stream,
        )
        assert dispatches == 1
    finally:
        grad_accum.clear()


def test_clear_resets_copy_in_diagnostics() -> None:
    grad_accum._BATCHED_COPY_IN_LOGGED = True
    grad_accum._DECLINE_LOGGED = 3
    grad_accum._CAST_SCRATCH[(torch.device("cpu"), object())] = torch.empty(1, dtype=torch.uint8)
    probe = torch.empty(2)
    assert grad_accum._is_pinned(probe) is False
    assert id(probe) in grad_accum._PINNED_CACHE

    grad_accum.clear()

    assert not grad_accum._BATCHED_COPY_IN_LOGGED
    assert grad_accum._DECLINE_LOGGED == 0
    assert not grad_accum._PINNED_CACHE
    assert not grad_accum._CAST_SCRATCH


class _TensorSubclass(torch.Tensor):
    pass


def _make_fsdp_param(data: torch.Tensor | None, **kw) -> SimpleNamespace:
    local = SimpleNamespace(fsdp_pre_all_gather=lambda *_a: None) if kw.pop("pre_all_gather", False) else None
    defaults = dict(
        offload_to_cpu=True,
        _sharded_local_tensor=local,
        sharded_state=ShardedState.SHARDED,
        _sharded_param_data=data,
        param_dtype=None,
        _param_fqn="layer.weight",
    )
    return SimpleNamespace(**(defaults | kw))


def test_collect_cpu_ag_inputs_accepts_pinned_and_declines_invalid_cases(monkeypatch) -> None:
    grad_accum.clear()
    try:
        monkeypatch.setattr(grad_accum, "_is_pinned", lambda _t: True)
        p_direct = _make_fsdp_param(torch.arange(4, dtype=torch.bfloat16), param_dtype=torch.bfloat16)
        p_cast = _make_fsdp_param(torch.arange(2, dtype=torch.float32), param_dtype=torch.bfloat16)
        plan = grad_accum._collect_cpu_ag_inputs([p_direct, p_cast])
        assert plan is not None
        assert plan.buffer_dtype == torch.bfloat16
        assert plan.input_split_sizes == [4, 2]

        non_contig = torch.arange(6, dtype=torch.float32).view(2, 3).t()
        bad_groups = [
            [_make_fsdp_param(torch.empty(2), offload_to_cpu=False)],
            [_make_fsdp_param(torch.empty(2), pre_all_gather=True)],
            [_make_fsdp_param(torch.empty(2), sharded_state=ShardedState.SHARDED_POST_FORWARD)],
            [_make_fsdp_param(None)],
            [_make_fsdp_param(_TensorSubclass(torch.empty(2, dtype=torch.float32)))],
            [_make_fsdp_param(non_contig)],
            [],
        ]
        for group in bad_groups:
            assert grad_accum._collect_cpu_ag_inputs(group) is None

        # Unpinned (pageable) CPU storage must also decline instead of issuing async batched H2D.
        monkeypatch.setattr(grad_accum, "_is_pinned", lambda _t: False)
        assert grad_accum._collect_cpu_ag_inputs([p_direct]) is None
    finally:
        grad_accum.clear()


def test_collect_cpu_ag_inputs_accepts_declared_empty_singleton_wrapper_payload(monkeypatch) -> None:
    monkeypatch.setattr(grad_accum, "_is_pinned", lambda _t: True)
    source = torch.arange(6, dtype=torch.float32)
    padded_size = torch.Size((2, 3))
    mesh = SimpleNamespace(size=lambda: 1)
    local_tensor = SimpleNamespace(
        fsdp_pre_all_gather=lambda *args: None,
        fsdp_singleton_payload_is_empty=lambda candidate: candidate is mesh,
    )
    extensions_data = SimpleNamespace(all_gather_metadata=("stale",), all_gather_input_sizes=[torch.Size((0,))])
    fsdp_param = SimpleNamespace(
        offload_to_cpu=True,
        _sharded_local_tensor=local_tensor,
        mesh_info=SimpleNamespace(mesh=mesh),
        _extensions_data=extensions_data,
        sharded_state=grad_accum.ShardedState.SHARDED,
        _sharded_param_data=source,
        padded_sharded_param_size=padded_size,
        param_dtype=torch.bfloat16,
    )
    plan = grad_accum._collect_cpu_ag_inputs([fsdp_param])
    assert plan is not None
    assert len(plan.sources) == 1
    assert plan.sources[0].data_ptr() == source.data_ptr()
    assert plan.destination_dtypes == [source.dtype]
    assert extensions_data.all_gather_metadata == {"_singleton_batch_full_weight": True}
    assert extensions_data.all_gather_input_sizes == [padded_size]


def test_collect_cpu_ag_inputs_accepts_qualified_source_subclass_on_singleton(monkeypatch) -> None:
    monkeypatch.setattr(grad_accum, "_is_pinned", lambda _t: True)
    source = _TensorSubclass(torch.arange(6, dtype=torch.float32))
    mesh = SimpleNamespace(size=lambda: 1)
    local_tensor = SimpleNamespace(
        fsdp_pre_all_gather=lambda *args: None,
        fsdp_singleton_payload_is_empty=lambda candidate: candidate is mesh,
    )
    extensions_data = SimpleNamespace(all_gather_metadata=None, all_gather_input_sizes=[])
    fsdp_param = SimpleNamespace(
        offload_to_cpu=True,
        _sharded_local_tensor=local_tensor,
        shard_mesh_from_root=mesh,
        mesh_info=SimpleNamespace(mesh=mesh),
        _extensions_data=extensions_data,
        sharded_state=grad_accum.ShardedState.SHARDED,
        _sharded_param_data=source,
        padded_sharded_param_size=torch.Size((2, 3)),
        param_dtype=torch.bfloat16,
    )
    plan = grad_accum._collect_cpu_ag_inputs([fsdp_param])
    assert plan is not None
    assert plan.destination_dtypes == [source.dtype]
    assert extensions_data.all_gather_input_sizes == [torch.Size((2, 3))]


def test_collect_cpu_ag_inputs_prefers_shard_mesh_from_root(monkeypatch) -> None:
    monkeypatch.setattr(grad_accum, "_is_pinned", lambda _t: True)
    source = torch.arange(6, dtype=torch.float32)
    padded_size = torch.Size((2, 3))
    shard_mesh = SimpleNamespace(size=lambda: 1)
    full_mesh = SimpleNamespace(size=lambda: 2)
    local_tensor = SimpleNamespace(
        fsdp_pre_all_gather=lambda *args: None,
        fsdp_singleton_payload_is_empty=lambda candidate: candidate is shard_mesh,
    )
    extensions_data = SimpleNamespace(all_gather_metadata=None, all_gather_input_sizes=[])
    fsdp_param = SimpleNamespace(
        offload_to_cpu=True,
        _sharded_local_tensor=local_tensor,
        shard_mesh_from_root=shard_mesh,
        mesh_info=SimpleNamespace(mesh=full_mesh),
        _extensions_data=extensions_data,
        sharded_state=grad_accum.ShardedState.SHARDED,
        _sharded_param_data=source,
        padded_sharded_param_size=padded_size,
        param_dtype=torch.bfloat16,
    )
    plan = grad_accum._collect_cpu_ag_inputs([fsdp_param])
    assert plan is not None
    assert plan.destination_dtypes == [source.dtype]
    assert extensions_data.all_gather_metadata == {"_singleton_batch_full_weight": True}
    assert extensions_data.all_gather_input_sizes == [padded_size]


@pytest.mark.parametrize(
    ("mesh_size", "declare_empty_payload", "has_extension_metadata"),
    [(2, True, True), (1, False, True), (1, True, False)],
    ids=("multi-rank", "undeclared-wrapper", "missing-extension-metadata"),
)
def test_collect_cpu_ag_inputs_declines_unsupported_wrapper_payload(
    mesh_size: int, declare_empty_payload: bool, has_extension_metadata: bool, monkeypatch
) -> None:
    monkeypatch.setattr(grad_accum, "_is_pinned", lambda _t: True)
    source = torch.arange(6, dtype=torch.float32)
    mesh = SimpleNamespace(size=lambda: mesh_size)
    local_tensor_fields = {"fsdp_pre_all_gather": lambda *args: None}
    if declare_empty_payload:
        local_tensor_fields["fsdp_singleton_payload_is_empty"] = lambda candidate: candidate.size() == 1
    local_tensor = SimpleNamespace(**local_tensor_fields)
    extensions_data = (
        SimpleNamespace(all_gather_metadata=None, all_gather_input_sizes=[])
        if has_extension_metadata
        else SimpleNamespace()
    )
    fsdp_param = SimpleNamespace(
        offload_to_cpu=True,
        _sharded_local_tensor=local_tensor,
        mesh_info=SimpleNamespace(mesh=mesh),
        _extensions_data=extensions_data,
        sharded_state=grad_accum.ShardedState.SHARDED,
        _sharded_param_data=source,
        padded_sharded_param_size=torch.Size((2, 3)),
        param_dtype=torch.bfloat16,
    )
    assert grad_accum._collect_cpu_ag_inputs([fsdp_param]) is None


def test_collect_cpu_ag_inputs_decline_does_not_mutate_extension_metadata(monkeypatch) -> None:
    monkeypatch.setattr(grad_accum, "_is_pinned", lambda _t: True)
    source = torch.arange(6, dtype=torch.float32)
    mesh = SimpleNamespace(size=lambda: 1)
    local_tensor = SimpleNamespace(
        fsdp_pre_all_gather=lambda *args: None,
        fsdp_singleton_payload_is_empty=lambda candidate: candidate is mesh,
    )
    extensions_data = SimpleNamespace(all_gather_metadata=("stale",), all_gather_input_sizes=[torch.Size((0,))])
    valid_param = SimpleNamespace(
        offload_to_cpu=True,
        _sharded_local_tensor=local_tensor,
        mesh_info=SimpleNamespace(mesh=mesh),
        _extensions_data=extensions_data,
        sharded_state=grad_accum.ShardedState.SHARDED,
        _sharded_param_data=source,
        padded_sharded_param_size=torch.Size((2, 3)),
        param_dtype=torch.bfloat16,
    )
    declined_param = SimpleNamespace(
        offload_to_cpu=False,
        _sharded_local_tensor=None,
        mesh_info=SimpleNamespace(mesh=mesh),
        _extensions_data=SimpleNamespace(all_gather_metadata=None, all_gather_input_sizes=[]),
        sharded_state=grad_accum.ShardedState.SHARDED,
        _sharded_param_data=source,
        padded_sharded_param_size=torch.Size((2, 3)),
        param_dtype=torch.bfloat16,
    )
    assert grad_accum._collect_cpu_ag_inputs([valid_param, declined_param]) is None
    assert extensions_data.all_gather_metadata == ("stale",)
    assert extensions_data.all_gather_input_sizes == [torch.Size((0,))]


def test_batched_h2d_groups_heterogeneous_cast_dtypes_and_skips_zero_numel(monkeypatch) -> None:
    grad_accum.clear()
    stream = _FakeStream(7)
    s_fp32 = torch.tensor([1.5, -2.0], dtype=torch.float32)
    s_fp16 = torch.tensor([3.0], dtype=torch.float16)
    s_empty = torch.empty(0, dtype=torch.float32)
    destination = torch.empty(3, dtype=torch.bfloat16)
    seen_groups: list[tuple[set[torch.dtype], set[torch.dtype]]] = []
    orig_foreach = torch._foreach_copy_

    def spy_foreach(dsts, srcs, non_blocking=False):
        seen_groups.append(({d.dtype for d in dsts}, {s.dtype for s in srcs}))
        return orig_foreach(dsts, srcs, non_blocking)

    monkeypatch.setattr(torch, "_foreach_copy_", spy_foreach)
    try:
        grad_accum._batched_h2d(
            [s_fp32, s_empty, s_fp16],
            destination,
            [2, 0, 1],
            [torch.bfloat16, torch.bfloat16, torch.bfloat16],
            copy_in_stream=stream,
        )
        # Every D2D cast foreach call must be homogeneous in both dst.dtype and src.dtype.
        assert len(seen_groups) == 2
        assert all(len(dst_dtypes) == 1 and len(src_dtypes) == 1 for dst_dtypes, src_dtypes in seen_groups)
        torch.testing.assert_close(destination, torch.tensor([1.5, -2.0, 3.0], dtype=torch.bfloat16))
    finally:
        grad_accum.clear()


def test_patched_foreach_all_gather_routes_and_orders_streams(monkeypatch) -> None:
    grad_accum.clear()
    fallback_calls: list[object] = []
    monkeypatch.setattr(grad_accum, "_ORIGINAL_FOREACH_ALL_GATHER", lambda *a, **kw: fallback_calls.append(a) or "orig")
    monkeypatch.setattr(grad_accum, "_is_pinned", lambda _t: True)

    class _TrackingStream:
        def __init__(self, handle_id: int) -> None:
            self.npu_stream = handle_id
            self.waited: list[object] = []

        def wait_stream(self, other) -> None:
            self.waited.append(other)

        def record_event(self) -> str:
            return f"evt-{self.npu_stream}"

    copy_stream, ag_stream = _TrackingStream(11), _TrackingStream(22)
    group = SimpleNamespace(size=lambda: 2, rank=lambda: 1)
    p = _make_fsdp_param(torch.tensor([1.0, 2.0], dtype=torch.float32), param_dtype=torch.bfloat16)

    call_ag = grad_accum._patched_foreach_all_gather
    grad_accum.unregister_cpu_offload_hooks()
    assert call_ag([p], group, False, copy_stream, ag_stream, torch.device("npu:0"), None) == "orig"
    grad_accum.register_cpu_offload_hooks()
    try:
        assert call_ag([p], group, False, copy_stream, ag_stream, torch.device("cpu"), None) == "orig"
        assert len(fallback_calls) == 2

        # Active NPU path: stages rank-1 slice, orders ag_stream after copy_stream, and invokes comm.
        comm_calls: list[dict[str, object]] = []

        class _FakeComm(_RecordingAllGatherComm):
            def allocate(self, shape, *, dtype, device):
                return super().allocate(shape, dtype=dtype, device=torch.device("cpu"))

            def __call__(self, *, output_tensor, input_tensor, group, async_op):
                comm_calls.append({"output": output_tensor, "input": input_tensor, "async_op": async_op})
                return "work"

        monkeypatch.setattr(
            grad_accum, "_get_device_handle", lambda _t: SimpleNamespace(stream=lambda _s: nullcontext())
        )
        comm = _FakeComm()
        result = grad_accum._patched_foreach_all_gather(
            [p], group, True, copy_stream, ag_stream, torch.device("npu:0"), comm
        )
        assert ag_stream.waited == [copy_stream]
        assert result.all_gather_event == "evt-22"
        assert result.all_gather_work == "work"
        assert result.all_gather_input_split_sizes == [2]
        assert comm_calls[0]["async_op"] is True
        torch.testing.assert_close(comm_calls[0]["input"], torch.tensor([1.0, 2.0], dtype=torch.bfloat16))
        # Verify stream-handle keying does not pin distinct Stream wrapper instances.
        assert (torch.device("cpu"), 11) in grad_accum._CAST_SCRATCH
    finally:
        grad_accum.unregister_cpu_offload_hooks()
        grad_accum.clear()


def test_install_repairs_missing_param_group_foreach_all_gather_binding(monkeypatch) -> None:
    sentinel = object()
    monkeypatch.setattr(grad_accum.foreach_reduce_owner, "is_layer_active", lambda _name: True)
    monkeypatch.setattr(grad_accum._param_group.FSDPParamGroup, "unshard", grad_accum._patched_unshard)
    monkeypatch.setattr(
        grad_accum._param_group.FSDPParamGroup, "wait_for_unshard", grad_accum._patched_wait_for_unshard
    )
    monkeypatch.setattr(grad_accum._collectives, "foreach_all_gather", grad_accum._patched_foreach_all_gather)
    monkeypatch.setattr(grad_accum._param_group, "foreach_all_gather", sentinel)
    grad_accum.install()
    assert grad_accum._param_group.foreach_all_gather is grad_accum._patched_foreach_all_gather


def test_install_skips_foreach_all_gather_on_signature_mismatch(monkeypatch, caplog) -> None:
    col_sentinel, pg_sentinel, layers = object(), object(), []
    monkeypatch.setattr(grad_accum, "_validate_upstream_signatures", lambda: None)
    monkeypatch.setattr(grad_accum, "_ORIGINAL_FOREACH_ALL_GATHER", lambda fsdp_params, extra=None: None)
    monkeypatch.setattr(grad_accum.foreach_reduce_owner, "is_layer_active", lambda _name: False)
    monkeypatch.setattr(grad_accum.foreach_reduce_owner, "set_layer", lambda name, fn: layers.append(name))
    monkeypatch.setattr(grad_accum._param_group.FSDPParamGroup, "unshard", object())
    monkeypatch.setattr(grad_accum._param_group.FSDPParamGroup, "wait_for_unshard", object())
    monkeypatch.setattr(grad_accum._collectives, "foreach_all_gather", col_sentinel)
    monkeypatch.setattr(grad_accum._param_group, "foreach_all_gather", pg_sentinel)
    with caplog.at_level("WARNING", logger=grad_accum._LOGGER.name):
        grad_accum.install()
    assert layers == ["cpu_offload"]
    assert grad_accum._param_group.FSDPParamGroup.unshard is grad_accum._patched_unshard
    assert grad_accum._param_group.FSDPParamGroup.wait_for_unshard is grad_accum._patched_wait_for_unshard
    assert grad_accum._collectives.foreach_all_gather is col_sentinel
    assert grad_accum._param_group.foreach_all_gather is pg_sentinel
    assert "Unsupported PyTorch FSDP foreach_all_gather signature" in caplog.text


def test_wait_for_unshard_delegates_multi_rank_sync_all_gather(monkeypatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(grad_accum, "_cpu_offload_enabled", lambda: True)
    monkeypatch.setattr(grad_accum, "_ORIGINAL_WAIT_FOR_UNSHARD", lambda _g: seen.append("orig"))
    monkeypatch.setattr(grad_accum, "_wait_for_copy_only_unshard", lambda _g: seen.append("copy_only"))
    mesh, ps = object.__new__(grad_accum.FSDPMeshInfo), [_make_fsdp_param(None)]
    res = SimpleNamespace(all_gather_work=None, all_gather_input_split_sizes=[4])
    for ws in (2, 1):
        pg = SimpleNamespace(size=lambda n=ws: n)
        grp = SimpleNamespace(mesh_info=mesh, _all_gather_process_group=pg, fsdp_params=ps, _all_gather_result=res)
        grad_accum._patched_wait_for_unshard(grp)
    assert seen == ["orig", "copy_only"]
