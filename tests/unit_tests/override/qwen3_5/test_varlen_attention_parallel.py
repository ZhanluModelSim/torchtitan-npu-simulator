# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise real CP collectives on both sides of the CANN attention call."""

import itertools
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torchtitan.models.common.attention import VarlenMetadata

from torchtitan_npu.override.qwen3_5.parallelize import build_sequence_metadata
from torchtitan_npu.override.qwen3_5.varlen_attention import AscVarlenAttention

pytestmark = pytest.mark.cpu

_BATCH, _WIDTH, _Q_HEADS, _HEAD_SIZE = 2, 8, 4, 2


def _values(heads, offset):
    count = _BATCH * _WIDTH * heads * _HEAD_SIZE
    return (torch.arange(count, dtype=torch.float32) + offset).reshape(_BATCH, _WIDTH, heads, _HEAD_SIZE) / 64


def _tensor_slice(mesh):
    local_width = _WIDTH // mesh.size()
    start = mesh.get_local_rank() * local_width
    return slice(start, start + local_width)


def _metadata(offsets):
    boundaries = torch.tensor(offsets, dtype=torch.int32)
    maximum = max(end - start for start, end in itertools.pairwise(offsets))
    return build_sequence_metadata(VarlenMetadata(boundaries, boundaries, maximum, maximum), None, _BATCH, _WIDTH)


def _reference(query, key, value):
    """Use global coordinates to associate every Q head with its group."""
    group = torch.arange(_Q_HEADS) // (_Q_HEADS // key.shape[2])
    q = query.to(torch.bfloat16)
    k = key.to(torch.bfloat16).index_select(2, group)
    v = value.to(torch.bfloat16).index_select(2, group)
    return (q + 2 * k - 3 * v).to(query.dtype)


def _receiver(calls):
    def receive(**kwargs):
        calls.append(kwargs.copy())
        query, key, value = (kwargs[name] for name in ("query", "key", "value"))
        group_size = query.size(1) // key.size(1)
        # A CPU call boundary with a gradient dependency on each input.
        # The data movement under test is the real distributed adapter.
        return (query + 2 * key.repeat_interleave(group_size, 1) - 3 * value.repeat_interleave(group_size, 1),)

    return receive


def _assert_kernel_inputs(call, full_q, full_k, full_v, mesh, metadata, scale):
    rank = mesh.get_local_rank()
    local_q_heads = _Q_HEADS // mesh.size()
    head_slice = slice(rank * local_q_heads, (rank + 1) * local_q_heads)
    expected_query = full_q[:, :, head_slice]
    if full_k.size(2) < mesh.size():
        # A single shared KV head must be present for each local query head.
        expected_key = full_k.expand(-1, -1, local_q_heads, -1)
        expected_value = full_v.expand(-1, -1, local_q_heads, -1)
    else:
        key_value_head = slice(rank, rank + 1)
        expected_key = full_k[:, :, key_value_head]
        expected_value = full_v[:, :, key_value_head]

    for name, source in (("query", expected_query), ("key", expected_key), ("value", expected_value)):
        expected = source.flatten(0, 1).to(torch.bfloat16)
        torch.testing.assert_close(call[name], expected, atol=0, rtol=0)

    assert call["head_num"] == local_q_heads and call["input_layout"] == "TND"
    assert call["scale"] == pytest.approx(scale)
    assert call["actual_seq_qlen"] is call["actual_seq_kvlen"] is metadata.actual_seq_qlen
    assert call["pre_tockens"] == _WIDTH and call["next_tockens"] == 0
    assert call["sparse_mode"] == 7 and call["keep_prob"] == 1.0
    mask = call["atten_mask"]
    assert not mask[0, 0] and mask[0, 1] and not mask[1, 0]


def _compare_one_exchange(module, calls, mesh, *, kv_heads, k_is_gathered, metadata, scale):
    local_tokens = _tensor_slice(mesh)
    full_q = _values(_Q_HEADS, -40).requires_grad_()
    full_k = _values(kv_heads, 17).requires_grad_()
    full_v = _values(kv_heads, -25).requires_grad_()
    local_q = full_q.detach()[:, local_tokens].clone().requires_grad_()
    if k_is_gathered:
        local_k = full_k.detach().clone().requires_grad_()
        local_v = full_v.detach().clone().requires_grad_()
    else:
        local_k = full_k.detach()[:, local_tokens].clone().requires_grad_()
        local_v = full_v.detach()[:, local_tokens].clone().requires_grad_()

    actual = module(
        local_q,
        local_k,
        local_v,
        attention_masks=metadata,
        enable_gqa=True,
        scale=scale,
    )

    expected_scale = _HEAD_SIZE**-0.5 if scale is None else scale
    _assert_kernel_inputs(calls[-1], full_q, full_k, full_v, mesh, metadata, expected_scale)
    reference = _reference(full_q, full_k, full_v)
    torch.testing.assert_close(actual, reference[:, local_tokens], atol=0, rtol=0)

    # Use position- and head-dependent cotangents to expose any backward
    # permutation that a uniform gradient would hide.
    cotangent = _values(_Q_HEADS, 3).remainder(0.25)
    actual.backward(cotangent[:, local_tokens])
    reference.backward(cotangent)
    torch.testing.assert_close(local_q.grad, full_q.grad[:, local_tokens], atol=0, rtol=0)
    for actual_kv, global_kv in ((local_k, full_k), (local_v, full_v)):
        if k_is_gathered:
            # Each local input represents a replicated slice supplied by
            # the caller. Combine its head contributions for the oracle.
            gradient = actual_kv.grad.contiguous()
            dist.all_reduce(gradient, group=mesh.get_group())
            expected_gradient = global_kv.grad
        else:
            gradient = actual_kv.grad
            expected_gradient = global_kv.grad[:, local_tokens]
        torch.testing.assert_close(gradient, expected_gradient, atol=0, rtol=0)


def _exchange_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=45))
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("cp",))
        attention = AscVarlenAttention.Config().build()
        attention.context_parallel_mesh = mesh
        calls = []
        cases = [
            (1, False, (0, 1, 4, 8, 10, 16), None),
            (1, True, (0, 3, 8, 9, 13, 16), 0.125),
            (2, False, (0, 2, 8, 10, 11, 16), 0.25),
            (2, True, (0, 4, 8, 12, 16), None),
        ]
        with (
            patch("torchtitan_npu.override.qwen3_5.varlen_attention._IS_A5", False),
            patch.object(torch.ops.npu, "npu_fusion_attention_v3", _receiver(calls), create=True),
        ):
            for kv_heads, k_is_gathered, offsets, scale in cases:
                metadata = _metadata(offsets)
                _compare_one_exchange(
                    attention,
                    calls,
                    mesh,
                    kv_heads=kv_heads,
                    k_is_gathered=k_is_gathered,
                    metadata=metadata,
                    scale=scale,
                )
        assert len(calls) == len(cases)
        for call, (_, _, offsets, _) in zip(calls, cases, strict=True):
            assert call["actual_seq_qlen"].tolist() == list(offsets[1:])
            assert call["atten_mask"] is calls[0]["atten_mask"]
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires a CPU Gloo process group")
def test_cann_attention_moves_values_and_gradients_between_sequence_and_head_shards(tmp_path):
    torch.multiprocessing.spawn(
        _exchange_worker,
        args=((tmp_path / "attention-rendezvous").as_uri(),),
        nprocs=2,
        join=True,
    )
