# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from dataclasses import replace
from importlib import metadata

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torchtitan_simulator.capture.comm_events import observe_collectives
from torchtitan_simulator.capture.dispatch_capture import OpDispatchCapture
from torchtitan_simulator.compat.cp_exchange import observe_deepseek_v4_cp_exchange
from torchtitan_simulator.compat.patches import PatchScope
from torchtitan_simulator.metadata import to_meta_metadata


@pytest.fixture
def cp_mesh(tmp_path):
    dist.init_process_group("fake", init_method=f"file://{tmp_path / 'group'}", rank=0, world_size=3)
    try:
        yield DeviceMesh.from_group(dist.group.WORLD, "meta")
    finally:
        dist.destroy_process_group()


def test_native_doc_chunk_restore_preserves_forward_and_reverse_full_group_geometry(cp_mesh):
    from torchtitan_npu.models.deepseek_v4 import cp_attention
    from torchtitan_npu.models.deepseek_v4 import metadata as dsv4_metadata

    # Three CP ranks with slab_len=4 over packed documents of lengths [6, 3, 3].
    # Forward ``to_slab`` moves doc-chunk -> slab: input splits are ``recv_split``,
    # output splits are ``send_split``.
    cu_seqlens = torch.tensor([0, 6, 9, 12], dtype=torch.int32)
    sends = [[2, 1, 1], [2, 1, 1], [0, 2, 2]]
    receives = [[2, 2, 0], [1, 1, 2], [1, 1, 2]]
    original_plan = cp_attention.chunk_plan
    original_meta_plan = dsv4_metadata.chunk_plan
    original_to_slab = cp_attention.to_slab
    with PatchScope() as scope:
        host_splits = observe_deepseek_v4_cp_exchange(scope)
        native = dsv4_metadata.chunk_plan(cu_seqlens, cp_size=3, rank=0, slab_len=4)
        copied_plan = replace(native, send_split=list(native.send_split), recv_split=list(native.recv_split))
        # Traverse nested aliases before either the dataclass or familiar field names.
        lifted = to_meta_metadata(
            {
                "aliases": [(native.send_split, {"receive": native.recv_split})],
                "copied": copied_plan,
                "plan": native,
            },
            host_splits=host_splits,
        )
        plan = lifted["plan"]
        first_send, first_receive = lifted["aliases"][0]
        assert first_send is plan.send_split is native.send_split
        assert first_receive["receive"] is plan.recv_split is native.recv_split
        assert lifted["copied"].send_split is not first_send
        assert lifted["copied"].recv_split is not plan.recv_split
        assert plan.send_index.device.type == "meta"
        capture = OpDispatchCapture()
        x = torch.empty(1, 4, 8, device="meta", requires_grad=True)
        with observe_collectives() as recorder, capture:
            result = cp_attention.to_slab(x, plan, group=cp_mesh)
            result.sum().backward()
            cp_attention.to_slab(x.detach(), lifted["copied"], group=cp_mesh)
        nodes = capture.build_nodes()
        forward, backward, unproven = [nodes[event.op_id] for event in recorder.events]
        assert all(
            n.annotations["raw_op_type"] == "_c10d_functional.all_to_all_single.default"
            for n in (forward, backward, unproven)
        )
        for node, send, recv in ((forward, sends, receives), (backward, receives, sends)):
            facts = node.attrs["collective_facts"]
            assert facts["capture_rank"] == 0
            assert list(facts["ordered_group"]) == [0, 1, 2]
            assert [list(row) for row in facts["send_rows"]] == send
            assert [list(row) for row in facts["recv_rows"]] == recv
            assert [list(shape) for shape in facts["rank_input_shapes"]] == [[sum(row), 8] for row in send]
            assert [list(shape) for shape in facts["rank_output_shapes"]] == [[sum(row), 8] for row in recv]
            assert facts["buffer_relation"] == "distinct"
        unproven_facts = unproven.attrs["collective_facts"]
        assert unproven_facts["unresolved_fields"] == ["a2a_full_group_split_facts"]
        assert "send_rows" not in unproven_facts and "recv_rows" not in unproven_facts
    assert cp_attention.chunk_plan is original_plan
    assert dsv4_metadata.chunk_plan is original_meta_plan
    assert cp_attention.to_slab is original_to_slab


@pytest.mark.parametrize("rank", [0, 2], ids=["rank0", "last-rank"])
def test_native_carry_exchange_preserves_forward_and_reverse_ring_geometry(tmp_path, rank):
    from torchtitan_npu.models.deepseek_v4 import cp_compressor

    sends = [[0, 4, 0], [0, 0, 4], [0, 0, 0]]
    receives = [[0, 0, 0], [4, 0, 0], [0, 4, 0]]
    original = cp_compressor.CarryExchange._exchange
    carry = cp_compressor.CarryExchange(cp_compressor.CarryExchange.Config(ratio=4))
    dist.init_process_group("fake", init_method=f"file://{tmp_path / f'ring-{rank}'}", rank=rank, world_size=3)
    try:
        mesh = DeviceMesh.from_group(dist.group.WORLD, "meta")
        with PatchScope() as scope:
            observe_deepseek_v4_cp_exchange(scope)
            capture = OpDispatchCapture()
            x = torch.empty(1, 8, 16, device="meta", requires_grad=True)
            with observe_collectives() as recorder, capture:
                result = carry._exchange(x, group=mesh, send_split=sends[rank], recv_split=receives[rank])
                result.sum().backward()
            nodes = capture.build_nodes()
            forward, backward = [nodes[event.op_id] for event in recorder.events]
            for node, send, recv in ((forward, sends, receives), (backward, receives, sends)):
                assert node.annotations["raw_op_type"] == "_c10d_functional.all_to_all_single.default"
                facts = node.attrs["collective_facts"]
                assert facts["capture_rank"] == rank
                assert list(facts["ordered_group"]) == [0, 1, 2]
                assert [list(row) for row in facts["send_rows"]] == send
                assert [list(row) for row in facts["recv_rows"]] == recv
                assert [list(shape) for shape in facts["rank_input_shapes"]] == [[sum(row), 16] for row in send]
                assert [list(shape) for shape in facts["rank_output_shapes"]] == [[sum(row), 16] for row in recv]
                assert facts["buffer_relation"] == "distinct"
    finally:
        dist.destroy_process_group()
    assert cp_compressor.CarryExchange._exchange is original


def test_unknown_cp_backward_warns_once_with_wheel_and_node_without_guessing(cp_mesh, monkeypatch, caplog):
    from torchtitan_npu.models.deepseek_v4 import cp_attention

    original_a2a = cp_attention.all_to_all_single

    class RenamedFunctionalA2A(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, output_split_sizes, input_split_sizes, group):
            ctx.input_split_sizes = input_split_sizes
            ctx.output_split_sizes = output_split_sizes
            ctx.group = group
            with torch.no_grad():
                return original_a2a(
                    x,
                    output_split_sizes=output_split_sizes,
                    input_split_sizes=input_split_sizes,
                    group=group,
                )

        @staticmethod
        def backward(ctx, grad_output):
            grad = original_a2a(
                grad_output.contiguous(),
                output_split_sizes=ctx.input_split_sizes,
                input_split_sizes=ctx.output_split_sizes,
                group=ctx.group,
            )
            return grad, None, None, None

    monkeypatch.setattr(
        cp_attention,
        "all_to_all_single",
        lambda x, output_split_sizes, input_split_sizes, group: RenamedFunctionalA2A.apply(
            x, output_split_sizes, input_split_sizes, group
        ),
    )
    observer = "torchtitan_simulator.compat.cp_exchange"
    cu_seqlens = torch.tensor([0, 6, 9, 12], dtype=torch.int32)
    with PatchScope() as scope:
        host_splits = observe_deepseek_v4_cp_exchange(scope)
        native = cp_attention.chunk_plan(cu_seqlens, cp_size=3, rank=0, slab_len=4)
        plan = to_meta_metadata(native, host_splits=host_splits)
        copied = to_meta_metadata(
            replace(native, send_split=list(native.send_split), recv_split=list(native.recv_split))
        )
        x = torch.empty(1, 4, 8, device="meta", requires_grad=True)
        with torch.no_grad():
            cp_attention.to_slab(x, plan, group=cp_mesh)
        cp_attention.to_slab(x.detach(), plan, group=cp_mesh)
        cp_attention.to_slab(x, copied, group=cp_mesh)
        assert not any(record.name == observer for record in caplog.records)
        capture = OpDispatchCapture()
        with observe_collectives() as recorder, capture:
            for _ in range(2):
                cp_attention.to_slab(x, plan, group=cp_mesh).sum().backward()
        nodes = capture.build_nodes()
        events = [nodes[event.op_id] for event in recorder.events]
        assert len(events) == 4
        for forward, backward in zip(events[::2], events[1::2], strict=True):
            assert forward.attrs["collective_facts"]["source"] == "deepseek_v4_cp_routing_geometry_v1"
            assert backward.annotations["raw_op_type"] == "_c10d_functional.all_to_all_single.default"
            backward_facts = backward.attrs["collective_facts"]
            assert backward_facts["unresolved_fields"] == ["a2a_full_group_split_facts"]
            assert "send_rows" not in backward_facts and "recv_rows" not in backward_facts
        (record,) = [record for record in caplog.records if record.name == observer]
        assert record.levelno == logging.WARNING
        warning = record.getMessage()
        assert "RenamedFunctionalA2ABackward" in warning
        for package in ("torchtitan-npu", "spmd-types", "torch"):
            assert f"{package}={metadata.version(package)}" in warning
