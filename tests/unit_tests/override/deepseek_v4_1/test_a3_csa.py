# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import math
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss

from torchtitan_npu.ops.pypto.compressed_sparse_attention import compressed_sparse_attention as pypto_ops
from torchtitan_npu.ops.pypto.compressed_sparse_attention.compressed_sparse_attention import (
    _prepare_csa_inputs,
    _run_pypto_compressed_sparse_attention_bwd,
    _run_pypto_compressed_sparse_attention_fwd,
)
from torchtitan_npu.override.deepseek_v4_1.sparse_attn.a3_csa import A3CompressedAttention
from torchtitan_npu.override.deepseek_v4_1.sparse_attn.pypto import _cached_layout, _PyPTOCompressedAttention


def _frame(lengths, visible, residual=None):
    return SimpleNamespace(
        cu_seqlens=torch.tensor([0, *lengths]).cumsum(0),
        seqused=torch.tensor(visible),
        residual=None if residual is None else torch.tensor(residual),
    )


def _metadata(q=4, window=4, pool=2, *, tile=2, used=None, residual=None):
    return SimpleNamespace(
        aicpu_metadata=SimpleNamespace(geometry=SimpleNamespace(a3_query_tile=tile)),
        q=_frame([q], [q if used is None else used]),
        swa_k=_frame([window], [window]),
        cmp_k=_frame([pool], [pool], residual),
    )


def test_layout_separates_ratios_and_replaced_frames():
    metadata = _metadata(pool=4)
    layout = _cached_layout(metadata, 4, 2)
    torch.testing.assert_close(layout[:, 3], torch.tensor([2, 3, 3, 4], dtype=torch.int32))
    torch.testing.assert_close(_cached_layout(metadata, 4, 1)[:, 3], torch.tensor([1, 2, 3, 4], dtype=torch.int32))
    assert _cached_layout(metadata, 4, 2) is layout
    metadata.q = _frame([4], [4])
    assert _cached_layout(metadata, 4, 2) is not layout

    metadata.cmp_k.residual = torch.tensor([1])
    torch.testing.assert_close(_cached_layout(metadata, 4, 2)[:, 3], torch.tensor([3, 3, 4, 4], dtype=torch.int32))
    metadata.swa_k = _frame([6], [6])
    torch.testing.assert_close(_cached_layout(metadata, 4, 2)[:, 1], torch.tensor([2, 3, 4, 5], dtype=torch.int32))


def test_masked_reads_are_spread_without_changing_gradient_destinations():
    layout = torch.tensor([[0, 1, 0, 2, 1]], dtype=torch.int32)
    indices = torch.tensor([[[1, 2, 0, -1]]], dtype=torch.int32)
    window, pool = torch.zeros(4, 1, 8), torch.zeros(3, 1, 8)
    keys, rows, scatter, valid, _ = _prepare_csa_inputs(layout, indices, 4, window, pool, include_scatter=True)
    torch.testing.assert_close(valid, torch.tensor([[True, True, False, False, True, False, True, False]]))
    torch.testing.assert_close(rows[valid], torch.tensor([1, 0, 5, 4], dtype=torch.int32))
    assert rows[~valid].unique().numel() > 1
    assert ((rows >= 0) & (rows < keys.size(0))).all()
    assert scatter is not None
    torch.testing.assert_close(scatter, torch.tensor([[1, 0, 0, 0, 5, 4, 4, 4]]))


def test_layout_expires_with_aliased_query_boundaries():
    metadata = _metadata(residual=[0])
    metadata.swa_k = metadata.q
    layout = weakref.ref(_cached_layout(metadata, 4, 2))
    assert layout() is not None
    del metadata
    assert layout() is None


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


@pytest.mark.parametrize("ratio,is_a5,fused", [(1, False, True), (2, False, True), (0, False, False), (2, True, False)])
def test_packed_recipe_selects_pypto_only_on_a3_csa(monkeypatch, ratio, is_a5, fused):
    from torchtitan.config.override import OverrideConfig, apply_overrides

    from torchtitan_npu.models.deepseek_v4_1.attention import CompressedSparseInnerAttention2
    from torchtitan_npu.override.deepseek_v4.context_parallel import CPAttention
    from torchtitan_npu.override.deepseek_v4_1.sparse_attn import ascendc
    from torchtitan_npu_recipes.models.deepseek_v4_1_packed_64k import _MODEL_OVERRIDES

    monkeypatch.setattr(ascendc, "_IS_A5", is_a5)
    base = CompressedSparseInnerAttention2.Config(window_size=128, compress_ratio=ratio, softmax_scale=0.5)
    default = CPAttention.Config(kernel=base)
    candidate = CPAttention.Config(kernel=base)
    module = "torchtitan_npu.override.deepseek_v4_1.sparse_attn"
    original = [item for item in _MODEL_OVERRIDES if isinstance(item, tuple) and item[0] == f"{module}.asc"]
    apply_overrides(OverrideConfig(imports=original), default)
    apply_overrides(OverrideConfig(imports=[f"{module}.pypto"]), candidate)
    assert candidate.kernel.geometry == default.kernel.geometry
    assert (candidate.attention_metadata_key != default.attention_metadata_key) is fused
    if not fused:
        assert type(candidate.kernel) is type(default.kernel)
        return

    meta = _metadata()
    meta.aicpu_metadata.geometry = candidate.kernel.geometry
    meta.aicpu_metadata.sparse_attn = SimpleNamespace(window_query_rows=None, window_query=None)
    meta.a3_workaround = SimpleNamespace(swa_k_gather=None, cmp_k_gather=None)
    attention = candidate.kernel.build()
    q = torch.zeros(4, 1, 2)
    ids = torch.zeros(4, 1, dtype=torch.int32)
    monkeypatch.setattr(A3CompressedAttention, "apply", lambda *args: (q, None))
    monkeypatch.setattr(_PyPTOCompressedAttention, "apply", lambda *args: (q + 1, None))

    def run(layer):
        return layer(q, q[:, 0], torch.zeros(1), meta, cmp_k=q[:2, 0], topk_indices=ids)

    monkeypatch.setattr(pypto_ops, "is_available", lambda: True)
    torch.testing.assert_close(run(attention), q)
    meta.q.cu_seqlens = SimpleNamespace(device=SimpleNamespace(type="npu"))
    torch.testing.assert_close(run(default.kernel.build()), q)
    torch.testing.assert_close(run(attention), q + 1)
    monkeypatch.setattr(pypto_ops, "is_available", lambda: False)
    with pytest.warns(UserWarning, match="PyPTO unavailable"):
        torch.testing.assert_close(run(attention), q)


def test_layout_reuse_tracks_compact_frames_and_microbatch_lifetime():
    meta = _metadata(2, 2, 1, used=1, residual=[1])
    layout = _cached_layout(meta, 2, 2)
    assert layout is _cached_layout(meta, 2, 2)
    assert layout.tolist() == [[0, 1, 0, 1, 1], [0, 2, 0, 2, 0]]
    meta.swa_k = _frame([3], [3])
    assert _cached_layout(meta, 2, 2).tolist() == [[0, 2, 0, 1, 1], [0, 3, 0, 2, 0]]
    meta.cmp_k.residual = None
    updated = _cached_layout(meta, 2, 2)
    assert updated.tolist() == [[0, 2, 0, 1, 1], [0, 3, 0, 1, 0]]
    ref = weakref.ref(updated)
    del updated, meta
    assert ref() is None


def _operands(lengths, heads, dim, *, dtype=torch.bfloat16, make=torch.randn, device="cpu"):
    q, win, pool = (
        make(n, h, dim, dtype=dtype, device=device, requires_grad=True)
        for n, h in zip(lengths, (heads, 1, 1), strict=True)
    )
    sink = torch.zeros if make is torch.randn else make
    return q, win, pool, sink(heads, dtype=torch.float32, device=device, requires_grad=True)


def _apply(fn, inputs, ids, meta, window, scale, ratio=2, aux=(None, None, None, None)):
    q, win, pool, sink = inputs
    return fn.apply(q, win, pool, ids, sink, meta, {"cmp_ratio": ratio, "ori_win_left": window - 1}, scale, *aux)


@pytest.fixture
def supported_pypto(monkeypatch):
    monkeypatch.setattr(pypto_ops, "supports", lambda *args: True)


@pytest.mark.parametrize("score_grad", [True, False, None], ids=["trainable", "frozen", "no_scores"])
def test_pypto_autograd_logs_kl_and_scales_teacher(supported_pypto, score_grad):
    with_carrier = score_grad is not None
    inputs = _operands((2, 2, 2), 2, 4)
    ids = torch.tensor([[[0, 1, -1]], [[1, 0, -1]]])
    scores = loss = denominator = padding = None
    if with_carrier:
        scores = torch.zeros(2, 1, 3, requires_grad=score_grad)
        loss = SparseIndexerLoss.Config(
            coeff=0.5, softmax_scale=0.5, num_heads=2, compress_ratio=1, mass_weighted=True
        ).build()
        denominator, padding = torch.tensor(2.0), torch.tensor([False, True])

    expected_out, expected_lse = torch.randn_like(inputs[0]), torch.randn(1, 2, 2, dtype=torch.float32)
    grads = tuple(torch.randn_like(x) for x in inputs)
    raw_teacher = torch.tensor([[[0.4, 0.1, 0.2]], [[0.3, 0.2, 0.1]]], dtype=torch.float32)

    def fake_fwd(q, win, pool, ids, sink, layout, window_size, scale, teacher_edge):
        assert (teacher_edge is not None) == with_carrier
        assert window_size == 3 and scale == 0.5 and layout.shape == (2, 5)
        return expected_out.clone(), expected_lse.clone()

    def fake_bwd(grad, q, win, pool, ids, sink, layout, window_size, scale):
        assert window_size == 3 and scale == 0.5
        return tuple(x.clone() for x in (*grads, raw_teacher))

    library = torch.library.Library("torchtitan_npu", "IMPL", "CPU")
    library.impl("pypto_compressed_sparse_attention_fwd", fake_fwd)
    library.impl("pypto_compressed_sparse_attention_bwd", fake_bwd)
    aux = scores, loss, denominator, padding
    out, lse = _apply(_PyPTOCompressedAttention, inputs, ids, _metadata(2, 2, 2, tile=128), 3, 0.5, 1, aux)
    assert not lse.requires_grad
    torch.testing.assert_close((out, lse), (expected_out, expected_lse))
    out.sum().backward()
    torch.testing.assert_close(tuple(x.grad for x in inputs), grads)
    if with_carrier:
        assert scores is not None and loss is not None and denominator is not None and padding is not None
        # Only row 0 contributes. Its valid teacher mass is 0.5 and the student is uniform.
        expected_kl = (0.4 * math.log(1.6) + 0.1 * math.log(0.4)) / 2
        assert loss.instance_acc.item() == pytest.approx(expected_kl)
        if score_grad:
            expected_teacher = torch.tensor([[[0.1, 0.025, 0.0]], [[0.0, 0.0, 0.0]]])
            torch.testing.assert_close(scores.grad, expected_teacher)
        else:
            assert scores.grad is None


@pytest.mark.parametrize("dtype,h,d,w,k", [(torch.float32, 8, 64, 3, 2), (torch.bfloat16, 64, 512, 16, 0)])
def test_pypto_autograd_falls_back_to_eager_for_unsupported_inputs(dtype, h, d, w, k):
    inputs = _operands((4, 4, 2), h, d, dtype=dtype)
    refs = tuple(x.detach().requires_grad_() for x in inputs)
    args = torch.zeros(4, 1, k, dtype=torch.int32), _metadata(), w, 0.25
    ref_out, ref_lse = _apply(A3CompressedAttention, refs, *args)
    got_out, got_lse = _apply(_PyPTOCompressedAttention, inputs, *args)
    torch.testing.assert_close((got_out, got_lse), (ref_out, ref_lse))
    grad = torch.randn_like(inputs[0])
    ref_out.backward(grad)
    got_out.backward(grad)
    torch.testing.assert_close(tuple(x.grad for x in inputs), tuple(x.grad for x in refs))


def test_pypto_empty_query_shard_needs_no_device_launch(supported_pypto, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Empty PyPTO shards must not fall back or launch a kernel")

    monkeypatch.setattr(A3CompressedAttention, "apply", unexpected)
    monkeypatch.setattr(pypto_ops, "_device", unexpected)
    library = torch.library.Library("torchtitan_npu", "IMPL", "CPU")
    forward = Mock(wraps=_run_pypto_compressed_sparse_attention_fwd)
    backward = Mock(wraps=_run_pypto_compressed_sparse_attention_bwd)
    library.impl("pypto_compressed_sparse_attention_fwd", forward)
    library.impl("pypto_compressed_sparse_attention_bwd", backward)
    inputs = _operands((0, 2, 1), 64, 512, make=torch.ones)
    ids = torch.empty(0, 1, 512, dtype=torch.int32)
    out, lse = _apply(_PyPTOCompressedAttention, inputs, ids, _metadata(0, 2, 1, tile=128), 128, 0.125)
    assert out.shape == inputs[0].shape and lse.shape == (1, 0, 64)
    out.sum().backward()
    forward.assert_called_once()
    backward.assert_called_once()
    for tensor in inputs:
        torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor))


def test_pypto_custom_op_fake_and_autograd():
    assert hasattr(torch.ops.torchtitan_npu, "pypto_compressed_sparse_attention_fwd")
    assert "pypto_compressed_sparse_attention_bwd" not in pypto_ops.__all__
    with FakeTensorMode():
        q, win, pool, sink = inputs = _operands((4, 4, 2), 64, 512, make=torch.empty, device="meta")
        ids = torch.empty(4, 1, 512, dtype=torch.int32, device="meta")
        layout = torch.empty(4, 5, dtype=torch.int32, device="meta")
        out, lse = pypto_ops.pypto_compressed_sparse_attention_fwd(q, win, pool, ids, sink, layout, 128, 0.04419417)
        assert out.requires_grad and not lse.requires_grad
        assert out.shape == (4, 64, 512) and out.dtype == torch.bfloat16
        assert lse.shape == (1, 4, 64) and lse.dtype == torch.float32
        grads = torch.autograd.grad(out.float().sum(), inputs)
        assert all(got.shape == ref.shape and got.dtype == ref.dtype for got, ref in zip(grads, inputs, strict=True))
