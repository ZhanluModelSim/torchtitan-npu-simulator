# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""ZigZag KV restoration, gather and adjoints on real two-rank Gloo."""

import pytest
import torch
import torch.distributed as dist


def _gather_worker(rank, rendezvous, kind):
    from types import SimpleNamespace
    from unittest.mock import patch

    import spmd_types as spmd
    from torch.distributed.device_mesh import DeviceMesh
    from torchtitan.distributed.parallel_dims import MeshAxisName
    from torchtitan.distributed.spmd_types import set_current_spmd_mesh
    from torchtitan.protocols import module as framework
    from torchtitan.protocols.module import Module
    from torchtitan.protocols.sharding import ShardingConfig, SpmdLayout

    from torchtitan_npu.models.deepseek_v4.context_parallel import (
        ContextParallelCompressorMixin,
        CPAttention,
        CPIndexer,
    )
    from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata, FlattenMetadata
    from torchtitan_npu.patches.torchtitan.distributed.context_parallel import build_load_balancer

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        mesh = DeviceMesh("cpu", torch.arange(2), mesh_dim_names=("cp",))
        held = torch.tensor([0, 4, 3, 7] if rank == 0 else [1, 5, 2, 6], dtype=torch.float32)
        q = held.reshape(1, 4, 1, 1).clone().requires_grad_()
        source = (held + 1).reshape(1, 4, 1).requires_grad_()
        row = DeepSeekV4Metadata.from_positions(torch.arange(4).repeat(2).unsqueeze(0), 1)
        permutation = build_load_balancer(
            "doc_zigzag", seq_len=8, cp_size=2, attention_metadata=row
        ).generate_permutation()
        plan = FlattenMetadata.build(permutation, cp_size=2, cp_rank=rank)
        compressor = ContextParallelCompressorMixin()
        compressor.group = dist.group.WORLD
        key = compressor._restore_flat_input(source, plan)
        torch.testing.assert_close(key.flatten(), torch.arange(rank * 4 + 1, rank * 4 + 5).float())
        weights = torch.ones(1, 4, 1, requires_grad=True)
        seen = []

        class PackedAttentionOracle(Module):
            def forward(self, q, swa_k, attn_sink, attention_metadata, **kwargs):
                expected_keys = (([1, 5], [2, 3, 4, 6, 7, 8]) if rank == 0 else ([1, 2, 5, 6], [1, 2, 3, 5, 6, 7]))[
                    0 if attention_metadata.factor == 1 else 1
                ]
                torch.testing.assert_close(swa_k.flatten(), torch.tensor(expected_keys).float())
                length = len(expected_keys) // 2
                assert attention_metadata.swa_k.cu_seqlens.tolist() == [0, length, 2 * length]
                swa_k = kwargs["cmp_k"]
                seen.append(swa_k)
                torch.testing.assert_close(kwargs["topk_indices"], q[..., 0].int())
                torch.testing.assert_close(kwargs["topk_scores"], q[..., 0])
                return q * (swa_k.square().sum() / 2) * attention_metadata.factor + kwargs["topk_scores"].unsqueeze(-1)

        class PackedIndexerOracle(Module):
            def forward(self, idx_q_BLHiDi, idx_k_BNDi, idx_w_BLHi, *, attention_metadata, candidates_BL1C):
                seen.append(idx_k_BNDi)
                scores = (
                    idx_q_BLHiDi[..., 0] * (idx_k_BNDi.square().sum() / 2) + idx_w_BLHi
                ) * attention_metadata.factor
                torch.testing.assert_close(candidates_BL1C, idx_q_BLHiDi.int())
                return idx_q_BLHiDi[..., 0].int(), scores, candidates_BL1C

        inner = PackedAttentionOracle() if kind == "attention" else PackedIndexerOracle()
        key_name = "cmp_k" if kind == "attention" else "idx_k_BNDi"
        inner._sharding_config = ShardingConfig(
            in_src_shardings={key_name: SpmdLayout({MeshAxisName.CP: spmd.S(1)})},
            in_dst_shardings={key_name: SpmdLayout({MeshAxisName.CP: spmd.R})},
        )
        module = CPAttention(inner) if kind == "attention" else CPIndexer(inner)
        module.parallelize(SimpleNamespace(spmd_backend="spmd_types", get_optional_mesh=lambda name: mesh))
        frames = row.per_doc_cp_metadata(
            permutation=permutation,
            cp_size=2,
            cp_rank=rank,
            window_size=3,
            zigzag=True,
        )
        metadata = SimpleNamespace(
            head=SimpleNamespace(factor=1, swa_k=frames.head.swa_k),
            tail=SimpleNamespace(factor=3, swa_k=frames.tail.swa_k),
            xchg=frames.xchg,
        )
        real_redistribute = framework.spmd_redistribute_per_axis
        with (
            set_current_spmd_mesh(mesh),
            patch.object(framework, "spmd_redistribute_per_axis", wraps=real_redistribute) as redistribution,
        ):
            if kind == "attention":
                scores = held.reshape(1, 4, 1).clone().requires_grad_()
                output = module(
                    q,
                    source,
                    torch.zeros(1),
                    attention_metadata=metadata,
                    cmp_k=key,
                    topk_indices=scores.detach().int(),
                    topk_scores=scores,
                )
            else:
                candidates = q.detach().int()
                indices, output, returned = module(
                    q, key, weights, attention_metadata=metadata, candidates_BL1C=candidates
                )
                assert returned is candidates
                torch.testing.assert_close(indices, held.reshape(1, 4, 1).int())
            assert redistribution.call_count == 1
            upstream = (held + 1).reshape_as(output)
            output.backward(upstream)

        factor = torch.tensor([1, 1, 3, 3], dtype=torch.float32).reshape_as(output)
        expected = (held.reshape_as(output) * 102 + (1 if kind == "indexer" else 0)) * factor
        if kind == "attention":
            expected = expected + held.reshape_as(output)
            torch.testing.assert_close(scores.grad, upstream.reshape_as(scores), rtol=0, atol=0)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        assert len(seen) == 2 and seen[0].data_ptr() == seen[1].data_ptr()
        for gathered in seen:
            torch.testing.assert_close(gathered.flatten(), torch.arange(1, 9).float(), rtol=0, atol=0)
        torch.testing.assert_close(q.grad, (102 * factor * upstream).reshape_as(q), rtol=0, atol=0)
        # Head contributions sum to 52; tail contributions sum to 3 * 116.
        torch.testing.assert_close(source.grad.flatten(), 400 * (held + 1), rtol=0, atol=0)
        if kind == "indexer":
            torch.testing.assert_close(weights.grad, factor * upstream, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo required")
@pytest.mark.parametrize("kind", ["attention", "indexer"])
def test_cp_dispatch_gathers_once_before_both_halves_and_reduces_shared_gradient(tmp_path, kind):
    torch.multiprocessing.start_processes(
        _gather_worker,
        args=(f"file://{tmp_path / 'rendezvous'}", kind),
        nprocs=2,
        join=True,
        start_method="spawn",
    )


_WINDOW_CASES = {
    "doc_chunk": ([8, 4], 2, 3, [([0, 1, 2, 3, 8, 9], None), ([2, 3, 4, 5, 6, 7, 8, 9, 10, 11], None)]),
    "doc_zigzag": (
        [12, 6],
        3,
        5,
        [
            ([0, 1, 12], [6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]),
            ([0, 1, 2, 3, 12, 13], [4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16]),
            ([0, 1, 2, 3, 4, 5, 12, 13, 14], [2, 3, 4, 5, 6, 7, 12, 13, 14, 15]),
        ],
    ),
}


def _window_worker(rank, rendezvous, layout):
    from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata
    from torchtitan_npu.patches.torchtitan.distributed.context_parallel import build_load_balancer

    lengths, degree, window, expected = _WINDOW_CASES[layout]
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=degree)
    try:
        positions = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
        row = DeepSeekV4Metadata.from_positions(positions, 1)
        permutation = build_load_balancer(
            layout, seq_len=sum(lengths), cp_size=degree, attention_metadata=row
        ).generate_permutation()
        metadata = row.per_doc_cp_metadata(
            permutation=permutation,
            cp_size=degree,
            cp_rank=rank,
            window_size=window,
            zigzag=layout == "doc_zigzag",
        )
        held = permutation.flatten().chunk(degree)[rank]
        keys = (held + 1).double().reshape(1, -1, 1).requires_grad_()
        from torchtitan.protocols.module import Module

        from torchtitan_npu.models.deepseek_v4.context_parallel import CPAttention

        attention = CPAttention(Module())
        attention.group = dist.group.WORLD
        plan = metadata.xchg.swa
        # A rank without a remote halo must still participate in compiled checkpoint replay.
        assert sum(plan.send_split_sizes()) > 0 and sum(plan.recv_split_sizes()) > 0
        head, tail = attention._exchange_window(keys, plan)
        loss = head.square().sum() * (rank + 1)
        if tail is not None:
            loss = loss + tail.square().sum() * (rank + 4)
        loss.backward()

        torch.testing.assert_close(head.flatten(), torch.tensor(expected[rank][0]).double() + 1)
        if tail is not None:
            torch.testing.assert_close(tail.flatten(), torch.tensor(expected[rank][1]).double() + 1)
        weights = torch.zeros(sum(lengths), dtype=torch.float64)
        for peer, (front, back) in enumerate(expected):
            weights[front] += peer + 1
            if back is not None:
                weights[back] += peer + 4
        torch.testing.assert_close(keys.grad.flatten(), 2 * (held + 1) * weights[held], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo required")
@pytest.mark.parametrize("layout", ["doc_chunk", "doc_zigzag"])
def test_swa_windows_exchange_prefixes_and_accumulate_owner_gradients(tmp_path, layout):
    torch.multiprocessing.start_processes(
        _window_worker,
        args=(f"file://{tmp_path / 'window'}", layout),
        nprocs=_WINDOW_CASES[layout][1],
        join=True,
        start_method="spawn",
    )
