# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Verify the causal visibility encoded in rank-local varlen CP metadata."""

from dataclasses import FrozenInstanceError
from itertools import accumulate, chain
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.tensor.experimental._attention import _HeadTailLoadBalancer
from torchtitan.models.common.attention import VarlenMetadata

from torchtitan_npu.patches.torchtitan.distributed.varlen_cp import CPVarlenMetadata

pytestmark = pytest.mark.cpu


def _mesh(degree, rank, *, ndim=1):
    return SimpleNamespace(ndim=ndim, size=lambda: degree, get_local_rank=lambda: rank)


def _metadata(rows, dtype):
    lengths = list(chain.from_iterable(rows))
    offsets = torch.tensor([0, *accumulate(lengths)], dtype=dtype)
    return VarlenMetadata(offsets, offsets, max(lengths), max(lengths))


class _Permutation:
    def __init__(self, indices):
        self.indices = indices

    def _generate_indices(self, restore=False):
        assert not restore
        return self.indices


def _row_orders(layout, batch, seq_len, degree):
    identity = list(range(seq_len))
    if layout == "contiguous":
        return None, [identity] * batch
    if layout == "headtail":
        half = seq_len // (2 * degree)
        chunks = [identity[slice(i, i + half)] for i in range(0, seq_len, half)]
        expected = [
            token
            for rank in range(degree)
            for chunk in (chunks[rank], chunks[-rank - 1])
            for token in chunk
        ]
        return _HeadTailLoadBalancer(seq_len, degree, "cpu"), [expected] * batch
    if layout == "shared-reverse":
        order = identity[::-1]
        return _Permutation(torch.tensor([order])), [order] * batch
    orders = [identity[start:] + identity[:start] for start in range(1, batch + 1)]
    return _Permutation(torch.tensor(orders)), orders


def _packed_orders(row_orders, seq_len, degree, rank):
    """Describe the global token IDs in gathered K and in the local Q buffer."""
    per_rank = seq_len // degree
    gathered = [
        row * seq_len + token
        for row, order in enumerate(row_orders)
        for token in order
    ]
    shard = slice(rank * per_rank, (rank + 1) * per_rank)
    queries = [
        row * seq_len + token
        for row, order in enumerate(row_orders)
        for token in order[shard]
    ]
    return gathered, queries


def _visible_keys(rows):
    """Enumerate each token's causal prefix within its original document."""
    visible = {}
    start = 0
    for row in rows:
        for length in row:
            for token in range(start, start + length):
                visible[token] = list(range(start, token + 1))
            start += length
    return visible


def _decode_visibility(metadata, gathered, queries):
    """Interpret compact K and the bottom-right causal alignment of varlen attention."""
    compact_k = [gathered[index] for index in metadata.k_global_gather_indices.tolist()]
    visible = {}
    q_lengths = []
    k_lengths = []
    for q0, q1, k0, k1 in zip(
        metadata.cu_seq_q[:-1].tolist(),
        metadata.cu_seq_q[1:].tolist(),
        metadata.cu_seq_k[:-1].tolist(),
        metadata.cu_seq_k[1:].tolist(),
        strict=True,
    ):
        q_lengths.append(q1 - q0)
        k_lengths.append(k1 - k0)
        assert k1 - k0 >= q1 - q0 > 0
        for offset, token in enumerate(queries[q0:q1]):
            last = k1 - (q1 - q0) + offset
            visible[token] = compact_k[slice(k0, last + 1)]
    assert metadata.max_q == max(q_lengths)
    assert metadata.max_k == max(k_lengths)
    return visible


# Each row's total is 16. Document boundaries deliberately cross CP shard
# edges, alternate between ragged rows, and include one-token documents.
_PACKED_ROWS = (
    pytest.param(((16,),), id="one-document"),
    pytest.param(((3, 1, 9, 3),), id="ragged-documents"),
    pytest.param(((3, 1, 9, 3), (1, 6, 8, 1)), id="different-rows"),
    pytest.param(((1,) * 16, (8, 8)), id="single-token-and-aligned"),
)


@pytest.mark.parametrize("rows", _PACKED_ROWS)
@pytest.mark.parametrize("degree", [1, 2, 4, 8])
@pytest.mark.parametrize("layout", ["contiguous", "headtail", "shared-reverse", "row-rotation"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_every_query_sees_exactly_its_document_prefix(rows, degree, layout, dtype):
    seq_len = sum(rows[0])
    global_metadata = _metadata(rows, dtype)
    expected_visibility = _visible_keys(rows)
    balancer, orders = _row_orders(layout, len(rows), seq_len, degree)
    seen = []

    for rank in range(degree):
        metadata = CPVarlenMetadata.from_global(
            global_metadata,
            _mesh(degree, rank),
            len(rows),
            seq_len,
            load_balancer=balancer,
        )
        gathered, queries = _packed_orders(orders, seq_len, degree, rank)
        seen.extend(queries)
        assert metadata.cu_seq_q.dtype == metadata.cu_seq_k.dtype == dtype
        assert metadata.k_global_gather_indices.dtype == torch.long
        assert metadata.cu_seq_q.device == global_metadata.cu_seq_q.device
        assert metadata.cu_seq_q[0].item() == metadata.cu_seq_k[0].item() == 0
        assert metadata.cu_seq_q[-1].item() == len(queries)
        assert metadata.cu_seq_k[-1].item() == metadata.k_global_gather_indices.numel()
        observed = _decode_visibility(metadata, gathered, queries)
        assert observed == {query: expected_visibility[query] for query in queries}

    assert sorted(seen) == list(range(len(rows) * seq_len))
    assert global_metadata.cu_seq_q is global_metadata.cu_seq_k
    assert global_metadata.cu_seq_q.tolist() == [0, *accumulate(chain.from_iterable(rows))]


@pytest.mark.parametrize("layout", ["contiguous", "headtail", "row-rotation"])
@pytest.mark.parametrize("degree", [2, 8])
def test_varlen_compaction_preserves_attention_output_and_input_gradients(layout, degree):
    rows = ((5, 11), (3, 1, 12))
    seq_len = 16
    global_metadata = _metadata(rows, torch.int32)
    balancer, orders = _row_orders(layout, len(rows), seq_len, degree)
    generator = torch.Generator().manual_seed(431)
    q, k, v = (
        torch.randn(len(rows) * seq_len, 3, generator=generator, dtype=torch.float64, requires_grad=True)
        for _ in range(3)
    )
    cotangent = torch.randn(q.shape, generator=generator, dtype=q.dtype)
    standalone = []
    for token, prefix in _visible_keys(rows).items():
        weights = (q[token] @ k[prefix].T / q.shape[-1] ** 0.5).softmax(-1)
        standalone.append(weights @ v[prefix])
    expected = torch.stack(standalone)
    expected_grads = torch.autograd.grad((expected * cotangent).sum(), (q, k, v))

    outputs = []
    token_ids = []
    for rank in range(degree):
        gathered, queries = _packed_orders(orders, seq_len, degree, rank)
        local = CPVarlenMetadata.from_global(global_metadata, _mesh(degree, rank), len(rows), seq_len, balancer)
        local_q = q[queries]
        gathered_k = k[gathered].index_select(0, local.k_global_gather_indices)
        gathered_v = v[gathered].index_select(0, local.k_global_gather_indices)
        token_ids.extend(queries)
        for q0, q1, k0, k1 in zip(
            local.cu_seq_q[:-1].tolist(),
            local.cu_seq_q[1:].tolist(),
            local.cu_seq_k[:-1].tolist(),
            local.cu_seq_k[1:].tolist(),
            strict=True,
        ):
            scores = local_q[q0:q1] @ gathered_k[k0:k1].T / q.shape[-1] ** 0.5
            causal = torch.ones_like(scores, dtype=torch.bool).tril(diagonal=(k1 - k0) - (q1 - q0))
            outputs.append(scores.masked_fill(~causal, -torch.inf).softmax(-1) @ gathered_v[k0:k1])

    actual = torch.cat(outputs)[torch.argsort(torch.tensor(token_ids))]
    actual_grads = torch.autograd.grad((actual * cotangent).sum(), (q, k, v))
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-12, atol=1e-12)


def test_contiguous_rank_crosses_document_boundary_with_a_prefix():
    metadata = CPVarlenMetadata.from_global(_metadata(((5, 6, 5),), torch.int32), _mesh(2, 1), 1, 16)

    # Rank 1 starts at token 8, three tokens inside the second document.
    assert metadata.cu_seq_q.tolist() == [0, 3, 8]
    assert metadata.cu_seq_k.tolist() == [0, 6, 11]
    assert metadata.k_global_gather_indices.tolist() == list(range(5, 16))
    assert (metadata.max_q, metadata.max_k) == (5, 6)
    with pytest.raises(FrozenInstanceError):
        metadata.max_q = 6


def test_headtail_k_compaction_duplicates_prefix_in_gathered_order():
    metadata = CPVarlenMetadata.from_global(
        _metadata(((16,),), torch.int32),
        _mesh(2, 0),
        1,
        16,
        load_balancer=_HeadTailLoadBalancer(16, 2, "cpu"),
    )
    # The gathered order is 0..3, 12..15, 4..11. The first four keys
    # serve two Q segments and therefore appear twice in the compact buffer.
    assert metadata.cu_seq_q.tolist() == [0, 4, 8]
    assert metadata.cu_seq_k.tolist() == [0, 4, 20]
    assert metadata.k_global_gather_indices.tolist() == [
        *range(4),
        *range(4),
        *range(8, 16),
        *range(4, 8),
    ]


def test_cloned_equal_offsets_do_not_silently_select_self_attention():
    global_metadata = _metadata(((2, 6),), torch.int32)
    cross_attention = global_metadata._replace(cu_seq_k=global_metadata.cu_seq_q.clone())

    with pytest.raises(ValueError, match="must be the same tensor object"):
        CPVarlenMetadata.from_global(cross_attention, _mesh(2, 0), 1, 8)


def test_rank_local_metadata_cannot_be_sharded_twice():
    global_metadata = _metadata(((3, 5),), torch.int32)
    local = CPVarlenMetadata.from_global(global_metadata, _mesh(2, 0), 1, 8)

    with pytest.raises(ValueError, match="unsharded global VarlenMetadata"):
        CPVarlenMetadata.from_global(local, _mesh(2, 0), 1, 4)


def test_parallel_grid_requires_an_explicit_one_dimensional_cp_submesh():
    with pytest.raises(ValueError, match="expects a 1-D CP mesh, got ndim=2"):
        CPVarlenMetadata.from_global(_metadata(((8,),), torch.int64), _mesh(2, 0, ndim=2), 1, 8)


@pytest.mark.parametrize(
    ("length", "uses_balancer", "message"),
    [
        (7, False, "divisible by 2"),
        (10, True, "divisible by 4"),
        (7, True, "divisible by 4"),
    ],
)
def test_shard_and_headtail_divisibility_have_distinct_requirements(length, uses_balancer, message):
    balancer = _Permutation(torch.arange(length).unsqueeze(0)) if uses_balancer else None

    with pytest.raises(ValueError, match=message):
        CPVarlenMetadata.from_global(_metadata(((length,),), torch.int64), _mesh(2, 0), 1, length, balancer)


@pytest.mark.parametrize(
    "indices",
    [
        pytest.param(None, id="missing"),
        pytest.param(torch.arange(8), id="missing-batch-axis"),
        pytest.param(torch.zeros(3, 8, dtype=torch.long), id="wrong-row-count"),
        pytest.param(torch.zeros(2, 6, dtype=torch.long), id="wrong-sequence-length"),
        pytest.param(torch.zeros(2, 8, 1, dtype=torch.long), id="trailing-axis"),
    ],
)
def test_invalid_balancer_shapes_fail_before_token_gather(indices):
    rows = ((5, 3), (4, 4))

    with pytest.raises(ValueError, match="returned None" if indices is None else "indices must have shape"):
        CPVarlenMetadata.from_global(
            _metadata(rows, torch.int32),
            _mesh(2, 0),
            2,
            8,
            load_balancer=_Permutation(indices),
        )


def test_reused_balancer_derives_k_indices_from_each_batches_new_boundaries():
    seq_len, degree = 16, 2
    balancer, orders = _row_orders("headtail", 1, seq_len, degree)
    gathered, queries = _packed_orders(orders, seq_len, degree, rank=1)

    first_rows = ((16,),)
    next_rows = ((1, 5, 5, 5),)
    first = CPVarlenMetadata.from_global(_metadata(first_rows, torch.int32), _mesh(2, 1), 1, seq_len, balancer)
    next_batch = CPVarlenMetadata.from_global(_metadata(next_rows, torch.int32), _mesh(2, 1), 1, seq_len, balancer)

    assert not torch.equal(first.cu_seq_k, next_batch.cu_seq_k)
    for metadata, rows in ((first, first_rows), (next_batch, next_rows)):
        reference = _visible_keys(rows)
        assert _decode_visibility(metadata, gathered, queries) == {query: reference[query] for query in queries}
