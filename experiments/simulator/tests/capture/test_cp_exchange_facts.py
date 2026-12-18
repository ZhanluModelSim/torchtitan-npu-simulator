# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

from torchtitan_simulator.capture.comm_events import observe_collectives
from torchtitan_simulator.capture.dispatch_capture import OpDispatchCapture
from torchtitan_simulator.compat.cp_exchange import (
    _flatten_counts,
    _window_counts,
    observe_deepseek_v4_cp_exchange,
)
from torchtitan_simulator.compat.patches import PatchScope
from torchtitan_simulator.metadata import to_meta_metadata


@pytest.fixture
def cp_mesh(tmp_path):
    dist.init_process_group(
        "fake", init_method=f"file://{tmp_path / 'group'}", rank=0, world_size=3
    )
    try:
        yield DeviceMesh.from_group(dist.group.WORLD, "meta")
    finally:
        dist.destroy_process_group()


def _native_metadata(rank: int):
    from torchtitan_npu.models.deepseek_v4.cp_layout import DocChunkCPLoadBalancer
    from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata

    positions = torch.tensor([[*range(12), *range(12)]])
    metadata = DeepSeekV4Metadata.from_positions(positions, ratio=4)
    permutation = DocChunkCPLoadBalancer(
        DocChunkCPLoadBalancer.Config(), seq_len=24, cp_size=3, attention_metadata=metadata
    ).generate_permutation()
    return metadata.per_doc_cp_metadata(
        permutation=permutation,
        cp_size=3,
        cp_rank=rank,
        window_size=4,
    )


def test_cp_exchange_counts_match_the_native_planner_for_every_rank():
    permutation = _native_permutation()
    flat = _flatten_counts(permutation, 3)
    window = _window_counts(permutation, _native_metadata(0), window_size=4, cp_size=3)
    for rank in range(3):
        metadata = _native_metadata(rank)
        assert flat[:, rank].tolist() == metadata.xchg.cmp.send_split_sizes()
        assert flat[rank].tolist() == metadata.xchg.cmp.recv_split_sizes()
        assert window[:, rank].tolist() == metadata.xchg.swa.send_split_sizes()
        assert window[rank].tolist() == metadata.xchg.swa.recv_split_sizes()


def test_native_cp_attention_retains_full_group_forward_and_backward_facts(cp_mesh):
    from torchtitan_npu.models.deepseek_v4.context_parallel import CPAttention

    class Inner(torch.nn.Module):
        _sharding_config = None
        attention_metadata_key = "test"
        window_size = 4

        def forward(self, q, keys, sink, *, attention_metadata, **kwargs):
            return keys.sum()

    original_forward = CPAttention.forward
    original_window = CPAttention._exchange_window
    metadata = _native_metadata(0)
    lifted = to_meta_metadata(metadata)
    q = torch.empty(1, 8, 8, device="meta")
    keys = torch.empty(1, 8, 8, device="meta", requires_grad=True)
    with PatchScope() as scope:
        bind = observe_deepseek_v4_cp_exchange(scope)
        bind(_native_permutation())
        attention = CPAttention(Inner())
        attention.group = cp_mesh
        capture = OpDispatchCapture()
        with observe_collectives() as recorder, capture:
            attention(q, keys, None, lifted).sum().backward()
        nodes = capture.build_nodes()
        forward, backward = [nodes[event.op_id] for event in recorder.events]
        forward_facts = forward.attrs["collective_facts"]
        backward_facts = backward.attrs["collective_facts"]
        assert forward_facts["source"] == "deepseek_v4_cp_routing_geometry_v2"
        assert "unresolved_fields" not in forward_facts
        assert "unresolved_fields" not in backward_facts
        assert list(forward_facts["send_rows"][0]) == metadata.xchg.swa.send_split_sizes()
        assert list(forward_facts["recv_rows"][0]) == metadata.xchg.swa.recv_split_sizes()
        assert backward_facts["send_rows"] == [
            list(row) for row in zip(*forward_facts["send_rows"], strict=True)
        ]
        assert backward_facts["recv_rows"] == [
            list(row) for row in zip(*forward_facts["recv_rows"], strict=True)
        ]
    assert CPAttention.forward is original_forward
    assert CPAttention._exchange_window is original_window


def test_cp_observer_restores_native_methods_after_an_error():
    from torchtitan_npu.models.deepseek_v4.context_parallel import (
        CPAttention,
        ContextParallelCompressor,
        ContextParallelCompressorMixin,
    )

    original = (
        CPAttention.forward,
        CPAttention._exchange_window,
        ContextParallelCompressorMixin._restore_flat_input,
        ContextParallelCompressor._prepend_carry,
    )
    with pytest.raises(RuntimeError, match="abort capture"):
        with PatchScope() as scope:
            observe_deepseek_v4_cp_exchange(scope)
            raise RuntimeError("abort capture")
    assert original == (
        CPAttention.forward,
        CPAttention._exchange_window,
        ContextParallelCompressorMixin._restore_flat_input,
        ContextParallelCompressor._prepend_carry,
    )


def _native_permutation():
    from torchtitan_npu.models.deepseek_v4.cp_layout import DocChunkCPLoadBalancer
    from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata

    positions = torch.tensor([[*range(12), *range(12)]])
    metadata = DeepSeekV4Metadata.from_positions(positions, ratio=4)
    return DocChunkCPLoadBalancer(
        DocChunkCPLoadBalancer.Config(), seq_len=24, cp_size=3, attention_metadata=metadata
    ).generate_permutation()
