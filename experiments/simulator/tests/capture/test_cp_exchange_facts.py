# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections import Counter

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


def _native_metadata(
    rank: int,
    *,
    lengths=(12, 12),
    cp_size=3,
    window_size=4,
    ratio=4,
    zigzag=False,
):
    from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata

    positions = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
    metadata = DeepSeekV4Metadata.from_positions(positions, ratio=ratio)
    permutation = _native_permutation(lengths=lengths, cp_size=cp_size, ratio=ratio, zigzag=zigzag)
    return metadata.per_doc_cp_metadata(
        permutation=permutation,
        cp_size=cp_size,
        cp_rank=rank,
        window_size=window_size,
        zigzag=zigzag,
    )


def _dependency_indexes(graph):
    order = {op_id: index for index, op_id in enumerate(graph)}
    return [sorted(order[parent] for parent in node.predecessors) for node in graph.values()]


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


@pytest.mark.parametrize(
    "lengths,cp_size,window_size,ratio,zigzag",
    [
        ((20, 28, 16), 4, 6, 4, False),
        ((4, 8), 4, 4, 4, False),
        ((32, 48, 16), 4, 7, 1, True),
    ],
    ids=["chunk-crosses-compression-block", "chunk-empty-splits", "zigzag-asymmetric-windows"],
)
def test_cp_exchange_counts_match_native_boundaries_for_every_rank(
    lengths, cp_size, window_size, ratio, zigzag
):
    options = dict(lengths=lengths, cp_size=cp_size, window_size=window_size, ratio=ratio, zigzag=zigzag)
    permutation = _native_permutation(lengths=lengths, cp_size=cp_size, ratio=ratio, zigzag=zigzag)
    flat = _flatten_counts(permutation, cp_size)
    window = _window_counts(
        permutation, _native_metadata(0, **options), window_size=window_size, cp_size=cp_size
    )

    for rank in range(cp_size):
        metadata = _native_metadata(rank, **options)
        assert flat[:, rank].tolist() == metadata.xchg.cmp.send_split_sizes()
        assert flat[rank].tolist() == metadata.xchg.cmp.recv_split_sizes()
        assert window[:, rank].tolist() == metadata.xchg.swa.send_split_sizes()
        assert window[rank].tolist() == metadata.xchg.swa.recv_split_sizes()

    if lengths == (20, 28, 16):
        # Rank 1 restores global [16, 32), then prepends [12, 16). The document
        # boundary at global token 20 is therefore local compressed boundary 8.
        metadata = _native_metadata(1, **options)
        assert metadata.xchg.compressor_cu_seqlens.tolist() == [0, 8, 20]
    if lengths == (4, 8):
        assert torch.any(window == 0)
    if zigzag:
        assert not torch.equal(window, window.t())


def test_cp_metadata_preserves_token_coverage_and_indexer_causal_ownership():
    from torchtitan_npu.models.deepseek_v4.context_parallel import CPIndexer
    from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata

    class Inner(torch.nn.Module):
        _sharding_config = None
        attention_metadata_key = "test"

        def forward(self, idx_q, idx_k, idx_w, attention_metadata, **kwargs):
            self.received = (idx_q, idx_k, idx_w, attention_metadata)
            return idx_q

    lengths = (32, 48)
    ratio = 4
    cp_size = 2
    window_size = 8
    positions = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
    single = DeepSeekV4Metadata.from_positions(positions, ratio=ratio)
    permutation = _native_permutation(lengths=lengths, cp_size=cp_size, ratio=ratio)
    rows = permutation.reshape(cp_size, -1)
    assert torch.equal(rows.flatten().sort().values, torch.arange(sum(lengths)))
    assert single.q.seqused.tolist() == list(lengths)

    for rank in range(cp_size):
        local = single.per_doc_cp_metadata(
            permutation=permutation,
            cp_size=cp_size,
            cp_rank=rank,
            window_size=window_size,
        )
        chunks = torch.tensor(lengths, dtype=torch.int32) // cp_size
        reach = (rank + 1) * chunks
        assert torch.equal(local.q.seqused, chunks)
        assert torch.equal(local.cmp_k.seqused, reach // ratio)
        assert torch.equal(local.swa_k.seqused, torch.minimum(reach, chunks + window_size - 1))
        assert torch.equal(local.xchg.local_position_k, single.position_k.index_select(1, rows[rank]))

        inner = Inner()
        indexer = CPIndexer(inner)
        idx_q = torch.empty(1, rows.shape[1], 2, 4, device="meta")
        idx_k = torch.empty(1, int(single.cmp_k.cu_seqlens[-1]), 4, device="meta")
        idx_w = torch.empty(1, rows.shape[1], 2, device="meta")
        indexer(idx_q, idx_k, idx_w, local)
        received_q, received_k, received_w, received_metadata = inner.received
        assert received_q is idx_q and received_w is idx_w
        assert received_k is idx_k
        assert received_metadata is local
        assert received_k.shape[1] == int(single.cmp_k.seqused.sum())
        assert int(local.cmp_k.seqused.sum()) <= received_k.shape[1]


def test_native_cp_attention_retains_full_group_forward_and_backward_facts(cp_mesh):
    from torch.distributed._functional_collectives import all_to_all_single
    from torchtitan_npu.models.deepseek_v4.context_parallel import CPAttention

    class Inner(torch.nn.Module):
        _sharding_config = None
        attention_metadata_key = "test"
        window_size = 4

        def forward(self, q, keys, sink, *, attention_metadata, **kwargs):
            exchanged = all_to_all_single(
                q.squeeze(0),
                output_split_sizes=[3, 3, 2],
                input_split_sizes=[3, 3, 2],
                group=self._cp_group,
            )
            return keys.sum() + exchanged.sum()

    original_forward = CPAttention.forward
    original_window = CPAttention._exchange_window
    metadata = _native_metadata(0)
    lifted = to_meta_metadata(metadata)
    q = torch.empty(1, 8, 8, device="meta", requires_grad=True)
    keys = torch.empty(1, 8, 8, device="meta", requires_grad=True)
    with PatchScope() as scope:
        bind = observe_deepseek_v4_cp_exchange(scope)
        bind(_native_permutation())
        attention = CPAttention(Inner())
        attention.group = cp_mesh
        attention.inner._cp_group = cp_mesh
        capture = OpDispatchCapture()
        with observe_collectives() as recorder, capture:
            attention(q, keys, None, lifted).sum().backward()
        nodes = capture.build_nodes()
        forward, backward = [
            nodes[event.op_id]
            for event in recorder.events
            if nodes[event.op_id].attrs.get("collective_facts", {}).get("source")
            == "deepseek_v4_cp_routing_geometry_v2"
        ]
        inner_exchanges = [
            nodes[event.op_id]
            for event in recorder.events
            if nodes[event.op_id].annotations["raw_op_type"] == "_c10d_functional.all_to_all_single.default"
            and nodes[event.op_id].attrs.get("collective_facts", {}).get("source")
            != "deepseek_v4_cp_routing_geometry_v2"
        ]
        forward_facts = forward.attrs["collective_facts"]
        backward_facts = backward.attrs["collective_facts"]
        assert len(inner_exchanges) == 2
        assert all(
            node.attrs["collective_facts"]["unresolved_fields"] == ["a2a_full_group_split_facts"]
            for node in inner_exchanges
        )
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
        observed_ops = [node.annotations["raw_op_type"] for node in nodes.values()]
    assert CPAttention.forward is original_forward
    assert CPAttention._exchange_window is original_window

    native_attention = CPAttention(Inner())
    native_attention.group = cp_mesh
    native_attention.inner._cp_group = cp_mesh
    native_q = torch.empty(1, 8, 8, device="meta", requires_grad=True)
    native_keys = torch.empty(1, 8, 8, device="meta", requires_grad=True)
    native_capture = OpDispatchCapture()
    with observe_collectives(), native_capture:
        native_attention(native_q, native_keys, None, lifted).sum().backward()
    native_nodes = native_capture.build_nodes()
    native_ops = [node.annotations["raw_op_type"] for node in native_nodes.values()]
    assert observed_ops == native_ops, {
        "observer_only": Counter(observed_ops) - Counter(native_ops),
        "native_only": Counter(native_ops) - Counter(observed_ops),
        "lengths": (len(observed_ops), len(native_ops)),
    }

    assert _dependency_indexes(nodes) == _dependency_indexes(native_nodes)


def test_cp_window_observer_rebinds_permutation_within_one_scope(cp_mesh):
    from torchtitan_npu.models.deepseek_v4.context_parallel import CPAttention
    from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata

    class Inner(torch.nn.Module):
        _sharding_config = None
        attention_metadata_key = "test"
        window_size = 4

        def forward(self, q, keys, sink, *, attention_metadata, **kwargs):
            return keys.sum()

    permutations = (_native_permutation(), _native_permutation().reshape(3, -1).flip(0).reshape(1, -1).clone())
    native_metadata = []
    for permutation in permutations:
        row = DeepSeekV4Metadata.from_positions(torch.tensor([[*range(12), *range(12)]]), ratio=4)
        local = row.per_doc_cp_metadata(permutation=permutation, cp_size=3, cp_rank=0, window_size=4)
        native_metadata.append(local)
    native_groups = [_native_group_splits(permutation, "swa") for permutation in permutations]
    assert native_groups[0] != native_groups[1]
    lifted = [to_meta_metadata(local) for local in native_metadata]

    with PatchScope() as scope:
        bind = observe_deepseek_v4_cp_exchange(scope)
        attention = CPAttention(Inner())
        attention.group = cp_mesh
        capture = OpDispatchCapture()
        with capture:
            outputs = []
            for permutation, plan in zip(permutations, lifted, strict=True):
                bind(permutation)
                keys = torch.empty(1, 8, 8, device="meta", requires_grad=True)
                outputs.append(attention(torch.empty(1, 8, 8, device="meta"), keys, None, plan))
            (outputs[0].sum() + outputs[1].sum()).backward()

    exchanges = [
        node
        for node in capture.build_nodes().values()
        if node.annotations["raw_op_type"] == "_c10d_functional.all_to_all_single.default"
    ]
    assert len(exchanges) == 4
    for node, expected in zip(exchanges[:2], native_groups, strict=True):
        facts = node.attrs["collective_facts"]
        assert facts["source"] == "deepseek_v4_cp_routing_geometry_v2"
        assert facts["send_rows"] == expected["send_rows"]
        assert facts["recv_rows"] == expected["recv_rows"]
    assert all("unresolved_fields" not in node.attrs["collective_facts"] for node in exchanges)


def test_cp_compressor_observers_rebind_permutation_without_changing_native_graph(cp_mesh):
    from torchtitan_npu.models.deepseek_v4.context_parallel import ContextParallelCompressor
    from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata

    permutations = (_native_permutation(), _native_permutation().reshape(3, -1).flip(0).reshape(1, -1).clone())
    native_metadata = []
    for permutation in permutations:
        row = DeepSeekV4Metadata.from_positions(torch.tensor([[*range(12), *range(12)]]), ratio=4)
        local = row.per_doc_cp_metadata(permutation=permutation, cp_size=3, cp_rank=0, window_size=4)
        native_metadata.append(local.xchg.cmp)
    native_groups = [_native_group_splits(permutation, "cmp") for permutation in permutations]
    assert native_groups[0] != native_groups[1]
    metadata = [to_meta_metadata(plan) for plan in native_metadata]

    def run(observed):
        with PatchScope() as scope:
            bind = observe_deepseek_v4_cp_exchange(scope) if observed else None
            compressor = object.__new__(ContextParallelCompressor)
            torch.nn.Module.__init__(compressor)
            compressor.group = cp_mesh
            compressor.compress_ratio = 4
            flat_inputs = [torch.empty(1, 8, 4, device="meta", requires_grad=True) for _ in metadata]
            carry_input = torch.empty(1, 8, 4, device="meta", requires_grad=True)
            positions = torch.empty(1, 8, dtype=torch.int64, device="meta")
            capture = OpDispatchCapture()
            with capture:
                flat_outputs = []
                for permutation, plan, value in zip(permutations, metadata, flat_inputs, strict=True):
                    if bind is not None:
                        bind(permutation)
                    flat_outputs.append(compressor._restore_flat_input(value, plan))
                carried = compressor._prepend_carry(carry_input, positions)
                (flat_outputs[0].sum() + flat_outputs[1].sum() + carried[0].sum()).backward()
            return capture.build_nodes()

    observed_nodes = run(observed=True)
    native_nodes = run(observed=False)
    observed_ops = [node.annotations["raw_op_type"] for node in observed_nodes.values()]
    native_ops = [node.annotations["raw_op_type"] for node in native_nodes.values()]
    assert observed_ops == native_ops
    assert _dependency_indexes(observed_nodes) == _dependency_indexes(native_nodes)

    exchanges = [
        node
        for node in observed_nodes.values()
        if node.annotations["raw_op_type"] == "_c10d_functional.all_to_all_single.default"
    ]
    assert len(exchanges) == 6
    forward, backward = exchanges[:3], exchanges[3:]
    for node, expected in zip(forward[:2], native_groups, strict=True):
        facts = node.attrs["collective_facts"]
        assert facts["send_rows"] == expected["send_rows"]
        assert facts["recv_rows"] == expected["recv_rows"]
    carry_facts = forward[2].attrs["collective_facts"]
    assert carry_facts["send_rows"][0] == (0, 4, 0)
    assert carry_facts["recv_rows"][0] == (0, 0, 0)
    for initial, grad in zip(forward, reversed(backward), strict=True):
        initial_facts = initial.attrs["collective_facts"]
        grad_facts = grad.attrs["collective_facts"]
        assert grad_facts["send_rows"] == [
            list(row) for row in zip(*initial_facts["send_rows"], strict=True)
        ]
        assert grad_facts["recv_rows"] == [
            list(row) for row in zip(*initial_facts["recv_rows"], strict=True)
        ]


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


def _native_permutation(*, lengths=(12, 12), cp_size=3, ratio=4, zigzag=False):
    from torchtitan_npu.models.deepseek_v4.cp_layout import DocChunkCPLoadBalancer, DocZigZagCPLoadBalancer
    from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata

    positions = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
    metadata = DeepSeekV4Metadata.from_positions(positions, ratio=ratio)
    balancer = DocZigZagCPLoadBalancer if zigzag else DocChunkCPLoadBalancer
    return balancer(
        balancer.Config(), seq_len=sum(lengths), cp_size=cp_size, attention_metadata=metadata
    ).generate_permutation()


def _native_group_splits(permutation, exchange):
    from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata

    row = DeepSeekV4Metadata.from_positions(torch.tensor([[*range(12), *range(12)]]), ratio=4)
    plans = [
        getattr(
            row.per_doc_cp_metadata(
                permutation=permutation, cp_size=3, cp_rank=rank, window_size=4
            ).xchg,
            exchange,
        )
        for rank in range(3)
    ]
    return {
        "send_rows": tuple(tuple(plan.send_split_sizes()) for plan in plans),
        "recv_rows": tuple(tuple(plan.recv_split_sizes()) for plan in plans),
    }
