# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The V4.1 context-parallel layout: the plan, the permutation, the frames, their invariants.

The layout is one packed row's coordinate change, so every property worth pinning is
checkable without a device and without a process group: which rows a rank ends up holding,
that the shard's permutation lands on exactly those rows, that the movement is a permutation
of the slab, that the receive side's closed form agrees with the row-by-row derivation, and
that the frames say the queries are the chunks while the KV streams stay the row.

The per-layer restore's collective is emulated in process, from the plan's own tables -- the
same tables the forward hands to ``all_to_all_single``.
"""

from itertools import pairwise

import pytest
import torch

from torchtitan_npu.models.deepseek_v4.context_parallel import ContextParallelCompressorMixin
from torchtitan_npu.models.deepseek_v4.cp_layout import DocChunkCPLoadBalancer
from torchtitan_npu.models.deepseek_v4.metadata import FlattenMetadata
from torchtitan_npu.models.deepseek_v4_1.attention import CompressedSparseInnerAttention2
from torchtitan_npu.models.deepseek_v4_1.model import (
    DeepSeekV41Metadata,
    DeepSeekV41Model,
)
from torchtitan_npu.override import _IS_A5
from torchtitan_npu.override.deepseek_v4.asc_metadata import AicpuGeometry
from torchtitan_npu.override.deepseek_v4_1.sparse_attn.ascendc import AscV41Metadata

# One geometry per entry, so the frame tests state the ratio they exercise; the alignment the
# launcher pads to is ``cp_size * this ratio`` per entry (the stack-wide lcm is the dataloader's).
_RATIO = 2


def _positions(*documents: int) -> torch.Tensor:
    """One packed row whose documents have the given lengths, positions resetting."""
    flat: list[int] = []
    for length in documents:
        flat += list(range(length))
    return torch.tensor([flat])


def _bounds(cu: list[int]) -> torch.Tensor:
    return torch.tensor(cu, dtype=torch.int32)


# The port's record geometry, at the widths these CPU tests run.  Only the frames are read
# here, but a build always produces the records, so the numbers are stated rather than omitted.
_GEOMETRY = AicpuGeometry(window_size=8, num_heads=2, head_dim=4, index_topk=4, index_num_heads=4, index_head_dim=4)


def _row(positions: torch.Tensor, *, ratio: int = _RATIO) -> DeepSeekV41Metadata:
    """The row's own metadata, from the builder every V4.1 attention backend calls.

    ``cmp_k`` is the backend's own ratio applied to the row's boundaries, so the row is built
    at the ratio of the entry that consumes it -- the fold happens once, where the ratio is known,
    and no consumer divides a boundary set it was handed.
    """
    config = CompressedSparseInnerAttention2.Config(window_size=8, softmax_scale=0.5, compress_ratio=ratio)
    return config.build_attention_metadata(positions)


def _permalink(cu: list[int], cp_size: int) -> torch.Tensor:
    """The token order the shard applies for this row, stated by the layout itself."""
    row = _row(_positions(*[end - start for start, end in pairwise(cu)]))
    return (
        DocChunkCPLoadBalancer.Config()
        .build(seq_len=cu[-1], cp_size=cp_size, attention_metadata=row)
        .generate_permutation()
    )


def _plans(cu: list[int], cp_size: int) -> list[FlattenMetadata]:
    """Each rank's movement, derived from that one permutation."""
    permutation = _permalink(cu, cp_size)
    return [FlattenMetadata.build(permutation, cp_size=cp_size, cp_rank=rank) for rank in range(cp_size)]


def _prefix(lengths: torch.Tensor) -> torch.Tensor:
    """The frame of a per-document prefix: the running sum of the reach, from zero."""
    return torch.cat([torch.zeros(1, dtype=torch.int32), torch.cumsum(lengths, 0).to(torch.int32)])


def _masks(positions: torch.Tensor, cp_size: int = 1, cp_rank: int = 0) -> DeepSeekV41Metadata:
    """The row's frames, or this rank's after the backend's CP transform.

    ``seq_len`` is the **slab** width, which is what the framework hands every rank; the
    transform is given the pre-shard row because that is the geometry it derives the slab
    from.
    """
    # The records a build always produces are incidental here -- these tests read the frames --
    # so the geometry is a stated small layer rather than an omitted one.
    row = _row(positions)
    if cp_size > 1:
        permutation = (
            DocChunkCPLoadBalancer.Config()
            .build(seq_len=positions.numel(), cp_size=cp_size, attention_metadata=row)
            .generate_permutation()
        )
        row = row.per_doc_cp_metadata(permutation=permutation, cp_size=cp_size, cp_rank=cp_rank, window_size=128)
    return AscV41Metadata.build_aicpu_metadata(row, geometry=_GEOMETRY)


def _oracle_splits(cu: list[int], cp_size: int, seq_len: int) -> torch.Tensor:
    """``M[source][dest]`` by counting every slab row's destination, the slow obvious way."""
    columns = []
    bounds = _bounds(cu)
    chunk = (bounds[1:] - bounds[:-1]) // cp_size
    for source in range(cp_size):
        rows = torch.arange(source * seq_len, (source + 1) * seq_len)
        document = torch.bucketize(rows, bounds, right=True) - 1
        columns.append(torch.bincount((rows - bounds[document]) // chunk[document], minlength=cp_size))
    return torch.stack(columns)


def _oracle_held_rows(cu: list[int], cp_size: int, rank: int) -> list[int]:
    """Rank ``rank``'s rows: chunk ``rank`` of every document, in document order."""
    rows: list[int] = []
    for start, end in pairwise(cu):
        chunk = (end - start) // cp_size
        rows += range(start + rank * chunk, start + (rank + 1) * chunk)
    return rows


def _oracle_flatten_positions(cu: list[int], cp_size: int, rank: int) -> list[int]:
    """Rank ``rank``'s window positions, counted row by row: its document start subtracted."""
    bounds = _bounds(cu)
    slab = cu[-1] // cp_size
    rows = torch.arange(rank * slab, (rank + 1) * slab)
    document = torch.bucketize(rows, bounds, right=True) - 1
    return (rows - bounds[document]).tolist()


_CASES = [
    ((0, 8, 24), 2),
    ((0, 16, 48), 4),
    ((0, 8, 24, 48), 2),
    ((0, 64), 8),
    ((0, 8, 32, 40), 4),
    ((0, 16, 48, 80), 8),
    ((0, 32, 64, 96), 4),
    ((0, 8, 16, 24, 32), 4),
    ((0, 4096, 8192, 12288), 8),
]


def test_the_bounds_are_read_off_the_row():
    """The boundaries come from the position resets, which is where every frame starts."""
    for cu, _ in _CASES:
        row = _row(_positions(*[e - s for s, e in pairwise(cu)]))
        assert row.swa_k.cu_seqlens.tolist() == list(cu)
        # The pool grid is this backend's ratio applied once, and it is the compressed frame.
        assert row.cmp_k.cu_seqlens.tolist() == [bound // _RATIO for bound in cu]


@pytest.mark.parametrize("cu, cp_size", _CASES)
def test_the_plan_matches_the_row(cu, cp_size):
    """The oracle matrix counts flat-owner -> query-owner; restoration reverses it."""
    cu = list(cu)
    seq_len = cu[-1] // cp_size
    matrix = _oracle_splits(cu, cp_size, seq_len)
    assert matrix.sum().item() == cu[-1], "the splits must partition the row"
    for rank, plan in enumerate(_plans(cu, cp_size)):
        assert plan.send_split_sizes() == matrix[:, rank].tolist()
        assert plan.recv_split_sizes() == matrix[rank].tolist()


@pytest.mark.parametrize("cu, cp_size", _CASES)
def test_the_permutation_is_the_layout(cu, cp_size):
    """The permutation the CP shard applies *is* this layout, window for window.

    The shard permutes the replicated row and slices it evenly, so rank ``r`` receives positions
    ``[r·C, (r+1)·C)`` of the permutation, and the layout says those rows are chunk ``r`` of
    every document in document order.  The plan's tables say the same from the other side; the
    two are pinned against one oracle here, because a drift between them would put the frames on
    rows the tensors do not hold -- silently, since every shape still fits.
    """
    cu = list(cu)
    row = cu[-1]
    slab = row // cp_size
    perm = _permalink(list(cu), cp_size)
    assert perm.shape == (1, row) and perm.dtype == torch.int64
    assert sorted(perm.reshape(-1).tolist()) == list(range(row))
    for rank in range(cp_size):
        window = perm[0, rank * slab : (rank + 1) * slab]
        assert window.tolist() == _oracle_held_rows(cu, cp_size, rank)
    inverse = torch.argsort(perm, dim=-1)
    torch.testing.assert_close(perm[0, inverse[0]], torch.arange(row))


@pytest.mark.parametrize("cu, cp_size", _CASES)
def test_the_movement_is_a_permutation_of_the_slab(cu, cp_size):
    cu = list(cu)
    seq_len = cu[-1] // cp_size
    chunk = (torch.tensor(cu[1:]) - torch.tensor(cu[:-1])) // cp_size
    for rank, plan in enumerate(_plans(cu, cp_size)):
        assert sorted(plan.recv_index.tolist()) == list(range(seq_len))
        assert sum(plan.send_split_sizes()) == seq_len
        assert sum(plan.recv_split_sizes()) == seq_len
        # A document's chunk is one interval and spans at most two slabs; the closed form
        # leans on that, so the property is pinned rather than assumed.
        start = torch.tensor(cu[:-1]) + rank * chunk
        span = (start + chunk - 1) // seq_len - start // seq_len + 1
        assert int(span.max()) <= 2


def test_the_restore_is_the_identity_without_a_plan():
    """No plan means no movement, so the same call serves the unsharded forward.

    The early return is what keeps the call sites branch-free and lets ``cp = 1`` run without a
    process group at all; an unwired restore with a plan is still an error rather than a silent
    fall back onto the default group.
    """
    tensor = torch.arange(12, dtype=torch.float32).reshape(1, -1, 1)
    assert ContextParallelCompressorMixin()._restore_flat_input(tensor, None) is tensor
    with pytest.raises(RuntimeError, match="process group"):
        ContextParallelCompressorMixin()._restore_flat_input(tensor, _plans([0, 8, 24], 2)[0])


@pytest.mark.parametrize("cu, cp_size", _CASES)
def test_the_movement_round_trips_the_whole_row(cu, cp_size):
    cu = list(cu)
    seq_len = cu[-1] // cp_size
    plans = _plans(cu, cp_size)
    slabs = [torch.arange(r * seq_len, (r + 1) * seq_len, dtype=torch.float32).reshape(-1, 1) for r in range(cp_size)]
    held = _emulate(slabs, plans)
    for rank in range(cp_size):
        assert held[rank].reshape(-1).tolist() == [float(row) for row in _oracle_held_rows(cu, cp_size, rank)]
    back = _emulate(held, plans, inverse=True)
    for rank in range(cp_size):
        torch.testing.assert_close(back[rank], slabs[rank])


def _emulate(tensors: list[torch.Tensor], plans: list[FlattenMetadata], *, inverse: bool = False):
    """Run the pair of collectives over every rank, in process."""
    size = len(tensors)
    presents = [
        t if inverse and p.send_index is None else t[p.send_index] if inverse else t[torch.argsort(p.recv_index)]
        for t, p in zip(tensors, plans, strict=True)
    ]
    counts = [p.send_split_sizes() if inverse else p.recv_split_sizes() for p in plans]
    offsets = []
    for plan_counts in counts:
        running, rows = [0], 0
        for value in plan_counts:
            rows += value
            running.append(rows)
        offsets.append(running)
    outs = []
    for rank in range(size):
        received = torch.cat(
            [presents[source][offsets[source][rank] : offsets[source][rank + 1]] for source in range(size)]
        )
        plan = plans[rank]
        out = received[plan.recv_index] if inverse else received
        if not inverse and plan.send_index is not None:
            out = out[torch.argsort(plan.send_index)]
        outs.append(out)
    return outs


def test_the_frames_say_the_queries_are_the_chunks_and_the_kv_streams_are_the_row():
    """The three frames under CP: chunk queries, the row's boundaries, and the reach in ``seqused``.

    The row the KV tensors are gathered from is the entry's ``swa_k`` / ``cmp_k``; the key
    frames are the reach ``K_d = (cp_rank + 1) · Q_d`` written as a frame of its own, because this
    SoC's kernels anchor their mask at the frame's end instead of reading ``seqused``.
    """
    for cu, cp_size in _CASES:
        chunk = (torch.tensor(cu[1:]) - torch.tensor(cu[:-1])) // cp_size
        for rank in range(cp_size):
            masks = _masks(_positions(*[e - s for s, e in pairwise(cu)]), cp_size, rank)
            assert masks.xchg is not None
            assert masks.q.cu_seqlens.tolist() == (torch.tensor(cu) // cp_size).tolist()
            assert masks.q.seqused.tolist() == chunk.tolist()
            reach = (rank + 1) * chunk
            # The key frames are the ones the kernels read: the row itself where they honour
            # ``seqused``, the reach where they anchor their mask at the frame's end.
            window = chunk + (rank * chunk).clamp(max=127)
            window_grid = _prefix(window).tolist()
            assert masks.cu_seqlens.tolist() == list(cu)
            assert masks.swa_k.cu_seqlens.tolist() == window_grid
            assert masks.swa_k.seqused.tolist() == window.tolist()
            frame = masks.cmp_k
            assert frame is not None and masks.ratio == _RATIO
            pool_grid = (torch.tensor(cu) // _RATIO).tolist() if _IS_A5 else _prefix(reach // _RATIO).tolist()
            assert frame.cu_seqlens.tolist() == pool_grid
            assert frame.seqused.tolist() == ((rank + 1) * chunk // _RATIO).tolist()
            assert frame.residual.tolist() == [0] * (len(cu) - 1)
            # ``position_k`` is the key stream's, one row per restored slot of this rank's window.
            assert masks.position_k.reshape(-1).tolist() == _oracle_flatten_positions(list(cu), cp_size, rank)


def test_the_unsharded_forward_is_unchanged():
    """CP=1 keeps every frame the row, for every stack.

    The grid's arithmetic degenerates on its own at ``cp_size == 1`` -- one chunk per document
    *is* the document -- so the unsharded path is the same derivation rather than a branch, and
    the metadata it builds is the one geometry both the torch-native and the fused paths read.
    """
    masks = _masks(_positions(8, 16))
    assert masks.xchg is None
    torch.testing.assert_close(masks.position_k, _positions(8, 16))
    assert masks.q.cu_seqlens.tolist() == [0, 8, 24]
    assert masks.q.seqused.tolist() == [8, 16]
    assert masks.swa_k.cu_seqlens.tolist() == [0, 8, 24]
    assert masks.swa_k.seqused.tolist() == [8, 16]
    assert masks.cmp_k is not None and masks.ratio == _RATIO
    assert masks.cmp_k.seqused.tolist() == [4, 8]
    assert masks.cmp_k.cu_seqlens.tolist() == [0, 4, 12]


def test_the_cp_transform_carries_the_plan_and_recuts_the_frames():
    """The transform is handed the **global** row and returns this rank's chunks.

    The plan cannot be derived from the slab and the frames cannot either, so this is the one
    place both the whole row and the rank meet: the split vectors say where this rank's rows
    go, and the frames address the chunks those rows become.  The input slice itself is the
    framework's -- one even ``Shard(1)`` slab per rank when no load balancer is configured --
    which is why the transform is handed the shard *width* rather than the tensor.
    """
    row = _positions(8, 16)
    for cp_size in (2, 4):
        for cp_rank in range(cp_size):
            slab = row.numel() // cp_size
            masks = _masks(row, cp_size, cp_rank)
            plan = masks.xchg.cmp
            assert plan is not None
            expected = _oracle_splits([0, 8, 24], cp_size, slab)[cp_rank].tolist()
            assert plan.recv_split_sizes() == expected
            assert sum(plan.recv_split_sizes()) == slab
            assert sorted(plan.recv_index.tolist()) == list(range(slab))
            # The key stream's positions are this rank's window, counted row by row.
            assert masks.position_k.reshape(-1).tolist() == _oracle_flatten_positions([0, 8, 24], cp_size, cp_rank)
            assert masks.q.seqused.tolist() == [8 // cp_size, 16 // cp_size]
            assert masks.swa_k.seqused.tolist() == [(cp_rank + 1) * 8 // cp_size, (cp_rank + 1) * 16 // cp_size]


def test_the_model_takes_a_context_parallel_degree():
    """The text stack admits CP; the layout above is what it was waiting for."""
    assert DeepSeekV41Model.Config.accepts_context_parallel is True


def test_from_positions_caches_boundaries_within_microbatch_and_resets_across_batches(monkeypatch):
    """CP=1 keeps device unique_consecutive once per microbatch; CP>1 uses CPU once; no cross-batch reuse."""
    from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata
    from torchtitan_npu.patches.torchtitan.models.common.attention_metadata import (
        attention_metadata_build_context_set,
    )

    batch_a = _positions(8, 8, 8, 8)
    batch_b = _positions(4, 12, 16)
    assert batch_a.shape == batch_b.shape

    baseline = {
        "a": {r: DeepSeekV4Metadata.from_positions(batch_a, r) for r in (0, 2, 1)},
        "b": {r: DeepSeekV4Metadata.from_positions(batch_b, r) for r in (0, 2, 1)},
    }

    uniq_calls = 0
    real_unique = torch.unique_consecutive

    def counting_unique(*args, **kwargs):
        nonlocal uniq_calls
        uniq_calls += 1
        return real_unique(*args, **kwargs)

    monkeypatch.setattr(torch, "unique_consecutive", counting_unique)

    # Reuse the same tensor buffer across consecutive batches to verify cache is cleared on exit.
    pos_buf = batch_a.clone()
    for use_cpu in (False, True):
        for name, expected_src in (("a", batch_a), ("b", batch_b)):
            pos_buf.copy_(expected_src)
            uniq_calls = 0
            with attention_metadata_build_context_set(use_cpu_doc_boundaries=use_cpu):
                built = {r: DeepSeekV4Metadata.from_positions(pos_buf, r) for r in (0, 2, 1)}
            assert uniq_calls == (0 if use_cpu else 1)
            for r in (0, 2, 1):
                ref = baseline[name][r]
                got = built[r]
                torch.testing.assert_close(got.cu_seqlens, ref.cu_seqlens)
                torch.testing.assert_close(got.q.seqused, ref.q.seqused)
                if r == 0:
                    assert got.cmp_k is None
                else:
                    assert got.cmp_k is not None and ref.cmp_k is not None
                    torch.testing.assert_close(got.cmp_k.cu_seqlens, ref.cmp_k.cu_seqlens)
                    torch.testing.assert_close(got.cmp_k.seqused, ref.cmp_k.seqused)
                    if ref.cmp_k.residual is None:
                        assert got.cmp_k.residual is None
                    else:
                        assert got.cmp_k.residual is not None
                        torch.testing.assert_close(got.cmp_k.residual, ref.cmp_k.residual)


def _make_cp_compressor_and_indexer(ratio: int, cp_size: int):
    from types import SimpleNamespace

    from torchtitan_npu.models.deepseek_v4.context_parallel import (
        ContextParallelCompressor41,
        ContextParallelIndexer41,
    )

    class _DummyCompressor(ContextParallelCompressor41):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.is_source = True
            self.compress_ratio = ratio
            self.group = SimpleNamespace(size=lambda: cp_size)
            self.restore_calls = 0

        def _restore_flat_input(self, x_BLD, plan):
            self.restore_calls += 1
            return x_BLD

        def forward(self, x_BLD, positions_BL, cmp_k=None, *, attention_metadata=None):
            return ContextParallelCompressor41.forward(
                self, x_BLD, positions_BL, cmp_k, attention_metadata=attention_metadata
            )

    def _base_compressor_forward(self, x_BLD, positions_BL, cmp_k=None, *, attention_metadata=None):
        del cmp_k, attention_metadata
        pooled = x_BLD[:, :: self.compress_ratio, :]
        # Encode the position used so tests verify local_position_k vs global position_k.
        pos_enc = positions_BL[:, :: self.compress_ratio].to(x_BLD.dtype).unsqueeze(-1)
        return pooled + pos_enc * 0.01, pooled

    class _DummyIndexer(ContextParallelIndexer41):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.compress_ratio = ratio
            self.group = SimpleNamespace(size=lambda: cp_size)
            self.wk = torch.nn.Identity()
            self.k_norm = torch.nn.Identity()
            self.seen_positions: list[torch.Tensor] = []

        def rope(self, x, *, positions):
            if not torch.compiler.is_compiling():
                self.seen_positions.append(positions.clone())
            return x + positions.to(x.dtype).unsqueeze(-1).unsqueeze(-1) * 0.01

    return _DummyCompressor(), _base_compressor_forward, _DummyIndexer()


def _cp_row_for(lengths: tuple[int, ...], *, ratio: int, cp_size: int, zigzag: bool = False):
    from torchtitan_npu.models.deepseek_v4.cp_layout import DocZigZagCPLoadBalancer

    pos = _positions(*lengths)
    row = _row(pos, ratio=ratio)
    lb_cls = DocZigZagCPLoadBalancer if zigzag else DocChunkCPLoadBalancer
    perm = lb_cls.Config().build(seq_len=pos.numel(), cp_size=cp_size, attention_metadata=row).generate_permutation()
    return (
        pos,
        perm,
        row.per_doc_cp_metadata(permutation=perm, cp_size=cp_size, cp_rank=0, window_size=8, zigzag=zigzag),
    )


@pytest.mark.parametrize("ratio", [1, 2])
def test_cp_identity_permutation_reuses_gather_storage_and_skips_index_select(monkeypatch, ratio):
    """Single-doc doc_chunk keeps local pooling + single gather and reuses gather storage directly."""
    import torchtitan_npu.models.deepseek_v4.context_parallel as cp_mod
    from torchtitan_npu.models.deepseek_v4_1.compressor import Compressor as Compressor41

    cp_size = 2
    pos, perm, local_meta = _cp_row_for((16,), ratio=ratio, cp_size=cp_size, zigzag=False)
    xchg = local_meta.xchg
    assert xchg is not None
    assert xchg.local_position_k is not None
    assert xchg.cmp_gather_is_identity is True

    comp, base_fwd, indexer = _make_cp_compressor_and_indexer(ratio, cp_size)
    monkeypatch.setattr(Compressor41, "forward", base_fwd)

    gathered_tensors: list[torch.Tensor] = []

    def fake_gather(t, group):
        out = torch.cat([t, t + 100.0], dim=1)
        gathered_tensors.append(out)
        return out

    monkeypatch.setattr(cp_mod, "_gather_cp_replicated", fake_gather)

    slab = pos.numel() // cp_size
    x_local = torch.arange(slab * 4, dtype=torch.float32).reshape(1, slab, 4)
    local_pos = pos.index_select(1, perm.flatten()[:slab])
    cmp_k, latent = comp(x_local, local_meta.position_k, attention_metadata=local_meta)
    assert comp.restore_calls == 0
    assert cmp_k is gathered_tensors[0]
    assert cmp_k.data_ptr() == gathered_tensors[0].data_ptr()

    idx_k = indexer._project_index_keys(latent, local_pos, local_meta)
    assert idx_k is gathered_tensors[1]
    assert idx_k.data_ptr() == gathered_tensors[1].data_ptr()
    torch.testing.assert_close(indexer.seen_positions[0], local_pos[..., ::ratio])


@pytest.mark.parametrize(
    ("lengths", "zigzag", "ratio"),
    [((8, 8), False, 1), ((8, 8), False, 2), ((16,), True, 1), ((16,), True, 2)],
)
def test_cp_multidoc_and_zigzag_still_reorder_after_gather(monkeypatch, lengths, zigzag, ratio):
    """Multi-doc doc_chunk and single-doc doc_zigzag are non-identity and reorder gathered keys."""
    import torchtitan_npu.models.deepseek_v4.context_parallel as cp_mod
    from torchtitan_npu.models.deepseek_v4_1.compressor import Compressor as Compressor41

    cp_size = 2
    pos, perm, local_meta = _cp_row_for(lengths, ratio=ratio, cp_size=cp_size, zigzag=zigzag)
    xchg = local_meta.xchg
    assert xchg is not None
    assert xchg.local_position_k is not None
    assert xchg.cmp_gather_to_flat is not None
    assert xchg.cmp_gather_is_identity is False

    comp, base_fwd, indexer = _make_cp_compressor_and_indexer(ratio, cp_size)
    monkeypatch.setattr(Compressor41, "forward", base_fwd)

    gathered_tensors: list[torch.Tensor] = []

    def fake_gather(t, group):
        out = torch.cat([t, t + 100.0], dim=1)
        gathered_tensors.append(out)
        return out

    monkeypatch.setattr(cp_mod, "_gather_cp_replicated", fake_gather)

    slab = pos.numel() // cp_size
    x_local = torch.arange(slab * 4, dtype=torch.float32).reshape(1, slab, 4)
    local_pos = pos.index_select(1, perm.flatten()[:slab])
    cmp_k, latent = comp(x_local, local_meta.position_k, attention_metadata=local_meta)
    assert comp.restore_calls == 0
    assert cmp_k.data_ptr() != gathered_tensors[0].data_ptr()
    torch.testing.assert_close(cmp_k, gathered_tensors[0].index_select(1, xchg.cmp_gather_to_flat))

    idx_k = indexer._project_index_keys(latent, local_pos, local_meta)
    assert idx_k.data_ptr() != gathered_tensors[1].data_ptr()
    torch.testing.assert_close(idx_k, gathered_tensors[1].index_select(1, xchg.cmp_gather_to_flat))


def test_cp_unaligned_documents_fall_back_to_all_to_all(monkeypatch):
    """Documents not divisible by num_chunks * ratio fall back to _restore_flat_input and global position_k."""
    import torchtitan_npu.models.deepseek_v4.context_parallel as cp_mod
    from torchtitan_npu.models.deepseek_v4_1.compressor import Compressor as Compressor41

    cp_size, ratio = 2, 2
    pos, perm, local_meta = _cp_row_for((6, 6), ratio=ratio, cp_size=cp_size, zigzag=False)
    xchg = local_meta.xchg
    assert xchg is not None
    assert xchg.local_position_k is None
    assert xchg.cmp_gather_to_flat is None
    assert xchg.cmp_gather_is_identity is False

    comp, base_fwd, indexer = _make_cp_compressor_and_indexer(ratio, cp_size)
    monkeypatch.setattr(Compressor41, "forward", base_fwd)
    monkeypatch.setattr(cp_mod, "_gather_cp_replicated", lambda t, g: torch.cat([t, t], dim=1))

    slab = pos.numel() // cp_size
    x_local = torch.arange(slab * 4, dtype=torch.float32).reshape(1, slab, 4)
    local_pos = pos.index_select(1, perm.flatten()[:slab])
    _, latent = comp(x_local, local_meta.position_k, attention_metadata=local_meta)
    assert comp.restore_calls == 1

    indexer._project_index_keys(latent, local_pos, local_meta)
    torch.testing.assert_close(indexer.seen_positions[0], local_meta.position_k[..., ::ratio])


def test_cp_compiled_alternating_single_and_multidoc_adds_no_recompile(monkeypatch):
    """Alternating single-doc (identity) and multi-doc batches under torch.compile + AC compiles once."""
    from torch._dynamo import lookup_backend
    from torch.utils.checkpoint import checkpoint

    import torchtitan_npu.models.deepseek_v4.context_parallel as cp_mod
    from torchtitan_npu.models.deepseek_v4_1.compressor import Compressor as Compressor41

    cp_size, ratio = 2, 2
    pos_single, perm_single, meta_single = _cp_row_for((16,), ratio=ratio, cp_size=cp_size, zigzag=False)
    pos_multi, perm_multi, meta_multi = _cp_row_for((8, 8), ratio=ratio, cp_size=cp_size, zigzag=False)
    assert meta_single.xchg is not None and meta_single.xchg.cmp_gather_is_identity is True
    assert meta_multi.xchg is not None and meta_multi.xchg.cmp_gather_is_identity is False

    comp, base_fwd, indexer = _make_cp_compressor_and_indexer(ratio, cp_size)
    monkeypatch.setattr(Compressor41, "forward", base_fwd)
    monkeypatch.setattr(cp_mod, "_gather_cp_replicated", lambda t, g: torch.cat([t, t + 1.0], dim=1))

    def step_fn(x_in, local_pos, meta):
        def body(x_arg, pos_arg, meta_arg):
            cmp_k, latent = comp(x_arg, meta_arg.position_k, attention_metadata=meta_arg)
            idx_k = indexer._project_index_keys(latent, pos_arg, meta_arg)
            return cmp_k + idx_k

        return checkpoint(body, x_in, local_pos, meta, use_reentrant=False)

    torch._dynamo.reset()
    graphs = []

    def counting_aot_eager(graph, inputs):
        graphs.append(graph)
        return lookup_backend("aot_eager")(graph, inputs)

    compiled_step = torch.compile(step_fn, backend=counting_aot_eager, fullgraph=True)

    slab = pos_single.numel() // cp_size
    local_pos_single = pos_single.index_select(1, perm_single.flatten()[:slab])
    local_pos_multi = pos_multi.index_select(1, perm_multi.flatten()[:slab])
    batches = [
        (local_pos_single, meta_single),
        (local_pos_multi, meta_multi),
        (local_pos_single, meta_single),
        (local_pos_multi, meta_multi),
    ]
    for idx, (lpos, meta) in enumerate(batches):
        x_in = torch.randn(1, slab, 4, requires_grad=True)
        out_compiled = compiled_step(x_in, lpos, meta)
        out_compiled.sum().backward()
        if idx == 0:
            assert len(graphs) == 1
        with torch.no_grad():
            out_eager = step_fn(x_in.detach(), lpos, meta)
        torch.testing.assert_close(out_compiled.detach(), out_eager)
    assert len(graphs) == 1
