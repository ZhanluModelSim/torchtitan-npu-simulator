# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
from types import SimpleNamespace

import pytest
import torch
from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss

from torchtitan_npu.override.deepseek_v4_1.sparse_attn.a3_csa import A3CompressedAttention


def _frame(lengths, visible, residual=None):
    return SimpleNamespace(
        cu_seqlens=torch.tensor([0, *lengths]).cumsum(0),
        seqused=torch.tensor(visible),
        residual=None if residual is None else torch.tensor(residual),
    )


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_cp_queries_match_dense_attention_and_teacher(ratio, dtype):
    # Each document has its own CP prefix. Padding and invalid picks cannot cross that boundary.
    torch.manual_seed(17)
    lengths = (3, 32)
    window_lengths = (5, 32)
    pool_lengths = (4, 35)
    residuals = (ratio - 1, 0)
    metadata = SimpleNamespace(
        aicpu_metadata=SimpleNamespace(geometry=SimpleNamespace(a3_query_tile=16 if ratio == 1 else 32)),
        q=_frame(lengths, (2, 32)),
        swa_k=_frame(window_lengths, window_lengths),
        cmp_k=_frame(pool_lengths, pool_lengths, residuals),
    )
    n = sum(lengths)
    q, win, pool, sink = (
        torch.randn(shape).to(dtype if len(shape) > 1 else torch.float32).requires_grad_()
        for shape in ((n, 2, 4), (37, 1, 4), (39, 1, 4), (2,))
    )
    ids = torch.tensor([0, 1, -1, 7000]).repeat(n, 1, 1)
    padding_mask = torch.arange(n) % 5 == 0
    scores = torch.randn(n, 1, 4, requires_grad=True)
    loss = SparseIndexerLoss.Config(
        coeff=0.5, softmax_scale=0.5, num_heads=2, compress_ratio=ratio, mass_weighted=True
    ).build()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        result, lse = A3CompressedAttention.apply(
            q,
            win,
            pool,
            ids,
            sink,
            metadata,
            {"cmp_ratio": ratio, "ori_win_left": 2},
            0.5,
            scores,
            loss,
            torch.tensor(7.0),
            padding_mask,
        )
    dense_inputs = tuple(t.detach().float().requires_grad_() for t in (q, win, pool, sink))
    q_ref, win_ref, pool_ref, sink_ref = dense_inputs
    expected, normalizers, teachers = [], [], []
    for i in range(n):
        doc = int(i >= 3)
        row = i - (3 if doc else 0)
        used = 32 if doc else 2
        window_end = window_lengths[doc] - used + row
        compressed_end = (ratio * pool_lengths[doc] + residuals[doc] - used + row + 1) // ratio
        window_ids = list(range(max(0, window_end - 2), window_end + 1)) if row < used else []
        picks = [(slot, j) for slot, j in enumerate(ids[i, 0].tolist()) if row < used and 0 <= j < compressed_end]
        keys = [win_ref[(5 if doc else 0) + j, 0] for j in window_ids]
        keys += [pool_ref[(4 if doc else 0) + j, 0] for _, j in picks]
        keys.append(torch.zeros_like(win_ref[0, 0]))
        values = torch.stack(keys)
        logits = torch.cat((q_ref[i] @ values[:-1].T * 0.5, sink_ref[:, None]), dim=-1)
        weights = logits.softmax(-1)
        expected.append(weights @ values)
        normalizers.append(logits.logsumexp(-1))
        teacher = torch.zeros(4)
        for j, (slot, _) in enumerate(picks):
            teacher[slot] = weights[:, len(window_ids) + j].mean().detach()
        teachers.append(teacher)
    expected = torch.stack(expected)
    upstream = torch.randn_like(result)
    actual_grads = torch.autograd.grad(result, (q, win, pool, sink, scores), upstream)
    reference_grads = torch.autograd.grad(expected, dense_inputs, upstream.float())
    torch.testing.assert_close(result, expected.to(dtype))
    torch.testing.assert_close(lse.squeeze(0), torch.stack(normalizers))
    for got, want in zip(actual_grads[:-1], reference_grads, strict=True):
        torch.testing.assert_close(got, want.to(got.dtype))
    expected_teacher = torch.stack(teachers).masked_fill(padding_mask[:, None], 0.0) * (0.5 / 7)
    torch.testing.assert_close(actual_grads[-1][:, 0], expected_teacher)


def test_empty_local_pool_without_teacher():
    metadata = SimpleNamespace(q=_frame([2], [1]), swa_k=_frame([1], [1]), cmp_k=_frame([0], [0], [1]))
    metadata.aicpu_metadata = SimpleNamespace(geometry=SimpleNamespace(a3_query_tile=128))
    q = torch.zeros((2, 1, 2), requires_grad=True)
    win = torch.tensor([[[2.0, 4.0]]], requires_grad=True)
    pool = torch.empty((0, 1, 2), requires_grad=True)
    ids = torch.full((2, 1, 1), -1)
    sink = torch.zeros(1, requires_grad=True)
    out, _ = A3CompressedAttention.apply(
        q, win, pool, ids, sink, metadata, {"cmp_ratio": 2, "ori_win_left": 3}, 1.0, None, None, None, None
    )
    torch.testing.assert_close(out.detach(), torch.tensor([[[1.0, 2.0]], [[0.0, 0.0]]]))
    out.sum().backward()
    torch.testing.assert_close(win.grad, torch.full_like(win, 0.5))
    assert pool.grad.shape == pool.shape


@pytest.mark.parametrize(
    ("ratio", "is_a5", "expected"), [(0, False, False), (1, False, True), (2, False, True), (2, True, False)]
)
def test_a3_csa_opt_in_preserves_other_geometries(monkeypatch, ratio, is_a5, expected):
    from torchtitan_npu.models.deepseek_v4_1.attention import CompressedSparseInnerAttention2
    from torchtitan_npu.override.deepseek_v4_1.sparse_attn import asc, ascendc

    monkeypatch.setattr(ascendc, "_IS_A5", is_a5)
    reference = CompressedSparseInnerAttention2.Config(window_size=2, softmax_scale=0.5, compress_ratio=ratio)
    default = asc(reference)
    enabled = asc(reference, a3_csa_reference=True, a3_query_tile=128)
    assert enabled.geometry.a3_query_tile == 128
    with pytest.raises(ValueError, match="a3_query_tile"):
        asc(reference, a3_csa_reference=True, a3_query_tile=0)
    assert not default.geometry.use_a3_csa_reference
    assert enabled.geometry.use_a3_csa_reference is expected
    assert (enabled.attention_metadata_key != default.attention_metadata_key) is (
        expected or (not is_a5 and ratio == 0)
    )


@pytest.mark.parametrize("visible,expected_rows", [([1, 2], [0, 2, 3]), ([0, 0], [])])
def test_a3_window_uses_compact_cumulative_lengths_and_restores_query_gradients(monkeypatch, visible, expected_rows):
    from torchtitan_npu.models.common.metadata import KernelFrame
    from torchtitan_npu.models.deepseek_v4_1.attention import CompressedSparseInnerAttention2
    from torchtitan_npu.override.a3_workaround import A3KeyWorkaround
    from torchtitan_npu.override.deepseek_v4.sparse_attn.ascendc import _SparseMLA
    from torchtitan_npu.override.deepseek_v4_1.sparse_attn import asc, ascendc

    monkeypatch.setattr(ascendc, "_IS_A5", False)
    base = CompressedSparseInnerAttention2.Config(window_size=3, softmax_scale=0.5, compress_ratio=0)
    config = asc(base, a3_csa_reference=True)
    qframe = KernelFrame(cu_seqlens=torch.tensor([0, 2, 4]), seqused=torch.tensor(visible))
    kframe = KernelFrame(cu_seqlens=torch.tensor([0, 3, 6]), seqused=torch.tensor([3, 3]))
    expected_cu = torch.tensor([0, visible[0], sum(visible)], dtype=torch.int32)
    metadata_calls = []

    def metadata_probe(*args, **options):
        assert options["seqused_q"] is None and options["seqused_ori_kv"] is None
        torch.testing.assert_close(options["cu_seqlens_q"], expected_cu)
        metadata_calls.append(1)
        return torch.tensor(1)

    ops = torch.ops.cann_ops_transformer
    for name in ("sparse_flash_mla_metadata", "sparse_flash_mla_grad_metadata"):
        monkeypatch.setattr(ops, name, metadata_probe, raising=False)
    record = ascendc.build_aicpu_metadata(ratio=0, q=qframe, swa_k=kframe, cmp_k=None, geometry=config.geometry)
    meta = SimpleNamespace(q=qframe, swa_k=kframe, cmp_k=None, aicpu_metadata=record, a3_workaround=A3KeyWorkaround())
    q = torch.randn(4, 2, 3, requires_grad=True)
    keys = torch.randn(6, 3, requires_grad=True)
    sink = torch.ones(2, requires_grad=True)
    calls = []

    def native_probe(query, window, pool, indices, sinks, metadata, options, *args):
        torch.testing.assert_close(query, q[expected_rows])
        torch.testing.assert_close(options["cu_seqlens_q"], expected_cu)
        assert options["seqused_q"] is None and options["seqused_ori_kv"] is None
        calls.append(1)
        return query * 2, None

    monkeypatch.setattr(_SparseMLA, "apply", native_probe)
    output = config.build()(q, keys, sink, meta)
    output.sum().backward()
    expected = torch.zeros_like(q)
    expected[expected_rows] = q.detach()[expected_rows] * 2
    torch.testing.assert_close(output, expected)
    expected_grad = torch.zeros_like(q)
    expected_grad[expected_rows] = 2
    torch.testing.assert_close(q.grad, expected_grad)
    assert len(calls) == int(bool(expected_rows))
    assert len(metadata_calls) == 2 * len(calls)


@pytest.mark.parametrize("head_tail", [False, True], ids=["contiguous", "head-tail"])
def test_eight_document_cp_shards_match_unsharded_forward_and_backward(monkeypatch, head_tail):
    from torchtitan_npu.models.deepseek_v4_1.attention import CompressedSparseInnerAttention2
    from torchtitan_npu.override.deepseek_v4 import context_parallel as cp
    from torchtitan_npu.override.deepseek_v4.cp_metadata import DocumentCPLoadBalancer, DocumentCPPlan
    from torchtitan_npu.override.deepseek_v4_1.metadata import AscLightningIndexerMetadata
    from torchtitan_npu.override.deepseek_v4_1.sparse_attn import asc, ascendc

    monkeypatch.setattr(ascendc, "_IS_A5", False)
    monkeypatch.setattr(
        ascendc, "build_indexer_metadata", lambda **kwargs: AscLightningIndexerMetadata(fwd=None, bwd=None)
    )
    config = asc(
        CompressedSparseInnerAttention2.Config(window_size=3, compress_ratio=2, softmax_scale=0.5),
        a3_csa_reference=True,
    )
    attention = config.build()
    metadata = config.build_attention_metadata(torch.arange(32).repeat(2))
    cp_size = 8
    torch.manual_seed(77)
    shapes = ((64, 2, 4), (64, 4), (32, 4), (2,))
    query, window, pool, sink = (torch.randn(shape, requires_grad=True) for shape in shapes)
    selected = torch.arange(16).expand(64, 16)
    full = attention(query, window, sink, metadata, cmp_k=pool, topk_indices=selected)
    sharded = torch.zeros_like(full)
    wrapper_config = cp.CPAttention.Config(kernel=config, head_tail=head_tail)
    wrapper = wrapper_config.build()
    packed = wrapper_config.build_attention_metadata(torch.arange(32).repeat(2))
    permutation = (
        DocumentCPLoadBalancer.Config(head_tail=head_tail)
        .build(seq_len=query.size(0), cp_size=cp_size, attention_metadata=packed)
        .generate_permutation()
    )
    rows = permutation.reshape(cp_size, -1)
    shards = []
    for rank in range(cp_size):
        plan = DocumentCPPlan.build(
            permutation, packed.row.q.cu_seqlens, cp_size=cp_size, cp_rank=rank, head_tail=head_tail
        )
        shards.append(wrapper.prepare_cp_metadata(packed, permutation=permutation, plan=plan))

    # Emulate only transport: send buffers and splits come from the real plans.
    sends = [
        window[owned][shard.window.send_index].split(shard.window.send_split)
        for owned, shard in zip(rows, shards, strict=True)
    ]
    monkeypatch.setattr(cp, "gather", lambda local, dtype: pool)
    for rank, (owned, shard) in enumerate(zip(rows, shards, strict=True)):
        incoming = torch.cat([peer[rank] for peer in sends])
        monkeypatch.setattr(cp, "exchange", lambda data, send, recv, received=incoming: received)
        output = wrapper(query[owned], window[owned], sink, shard, cmp_k=pool, topk_indices=selected[owned])
        sharded = sharded.index_copy(0, owned, output)
    torch.testing.assert_close(sharded, full)
    upstream = torch.randn_like(full)
    operands = (query, window, pool, sink)
    expected = torch.autograd.grad(full, operands, upstream)
    actual = torch.autograd.grad(sharded, operands, upstream)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want)
