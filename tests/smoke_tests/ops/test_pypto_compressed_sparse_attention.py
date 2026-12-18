# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""One A3, PyPTO, BF16. Run with pytest -s to see synchronized Flash timings."""

from functools import cache
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss

from torchtitan_npu.ops.pypto.compressed_sparse_attention import compressed_sparse_attention as ops
from torchtitan_npu.override import _IS_A5
from torchtitan_npu.override.deepseek_v4_1.sparse_attn.a3_csa import A3CompressedAttention
from torchtitan_npu.override.deepseek_v4_1.sparse_attn.pypto import _PyPTOCompressedAttention

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(_IS_A5 or not ops.is_available(), reason="Requires A3 with PyPTO"),
]


def _frame(device, lengths, used=None, residual=None):
    return SimpleNamespace(
        cu_seqlens=torch.tensor([0, *lengths], device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32),
        seqused=torch.tensor(lengths if used is None else used, device=device, dtype=torch.int32),
        residual=None if residual is None else torch.tensor(residual, device=device, dtype=torch.int32),
    )


def _case(device, *, empty=False, flash=False, saturated=False, frozen_indexer=False, topk=512, dtype=torch.bfloat16):
    num_heads, head_dim, window_size = (8, 64, 16) if dtype == torch.float32 else (64, 512, 128)
    rng = torch.Generator().manual_seed(501)
    if flash:
        # CP prefix gives even the first local query 512 causal pool keys.
        num_q, num_w, num_p = 1024, 1151, 1024
        qf, wf, pf = (_frame(device, [n]) for n in (num_q, num_w, num_p))
        ids = torch.randperm(512, generator=rng).expand(num_q, 1, topk)
    elif empty:
        num_q, num_w, num_p = 4, 4, 0
        qf = _frame(device, [4], [2])
        wf, pf = _frame(device, [4]), _frame(device, [0], residual=[0])
        ids = torch.full((num_q, 1, topk), -1)
    else:
        # Document-specific CP offsets, padding, repeated rows and invalid picks.
        num_q, num_w, num_p = 9, 12, 10
        qf = _frame(device, [4, 5], [3, 5])
        wf = _frame(device, [6, 6])
        pf = _frame(device, [4, 6], residual=[1, 0])
        ids = torch.randint(-1, 7, (num_q, 1, topk), generator=rng)
        ids[..., :4] = torch.tensor([0, 0, -1, 7000])
    ids = ids.to(device, torch.int32)
    metadata = SimpleNamespace(
        q=qf, swa_k=wf, cmp_k=pf, aicpu_metadata=SimpleNamespace(geometry=SimpleNamespace(a3_query_tile=128))
    )
    scale = head_dim**-0.5
    options = {"cmp_ratio": 2, "ori_win_left": window_size - 1}

    def rand(*shape, tensor_dtype=dtype):
        return torch.randn(*shape, generator=rng).to(device, tensor_dtype)

    q, win, pool = rand(num_q, num_heads, head_dim), rand(num_w, 1, head_dim), rand(num_p, 1, head_dim)
    inputs = (q, win, pool, rand(num_heads, tensor_dtype=torch.float32))
    upstream = rand(num_q, num_heads, head_dim)
    if saturated:
        # One visible key and sink=-7 give p=0.999089, which rounds to 1 in BF16.
        q.zero_()
        win.fill_(1)
        inputs[3].fill_(-7)
        upstream.fill_(1)
    loss = denominator = padding = None
    if not empty and topk > 0:
        inputs += (rand(num_q, 1, topk, tensor_dtype=torch.float32),)
        config = SparseIndexerLoss.Config(
            coeff=0.5, softmax_scale=scale, num_heads=num_heads, compress_ratio=2, mass_weighted=True
        )
        loss = config.build().to(device)
        denominator = torch.tensor(7.0, device=device)
        padding = torch.arange(num_q, device=device) == 1
    trainable = inputs[:4] if frozen_indexer else inputs
    for tensor in trainable:
        tensor.requires_grad_()

    @cache
    def target(fn, backend):
        def call(q, win, pool, sink, carrier=None):
            return fn.apply(q, win, pool, ids, sink, metadata, options, scale, carrier, loss, denominator, padding)

        return torch.compile(call, backend=backend, fullgraph=True) if backend else call

    def run(fn, *, timed=False, backend=None):
        forward = target(fn, backend)
        if timed:
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats(device)
            baseline = torch.npu.memory_allocated(device)
            start = perf_counter()
        if frozen_indexer:
            loss.instance_acc.zero_()
        out, lse = forward(*inputs)
        if timed:
            torch.npu.synchronize()
            mid = perf_counter()
        grads = torch.autograd.grad(out, trainable, upstream)
        if timed:
            torch.npu.synchronize()
            end = perf_counter()
            peak_mib = (torch.npu.max_memory_allocated(device) - baseline) / 2**20
            return (mid - start) * 1000, (end - mid) * 1000, (end - start) * 1000, peak_mib
        if frozen_indexer:
            return (out.detach(), lse, *grads, loss.instance_acc.detach().clone())
        return (out.detach(), lse, *grads)

    return run


def _parity(run, *, backend=None, fallback=False):
    expected = run(A3CompressedAttention)
    if fallback:
        actual = run(_PyPTOCompressedAttention)
    else:
        with patch.object(A3CompressedAttention, "apply", side_effect=AssertionError("Unexpected fallback")):
            actual = run(_PyPTOCompressedAttention, backend=backend)
    bf16 = expected[0].dtype == torch.bfloat16
    names = ("output", "lse", "dq", "dwindow", "dpool", "dsink", "teacher")
    for name, got, want in zip(names[: len(expected)], actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype, name
        if bf16 and name in ("lse", "dsink"):
            torch.testing.assert_close(got, want, rtol=1e-2, atol=2e-2)
            if name == "dsink":
                assert torch.nn.functional.cosine_similarity(got, want, dim=0) > 0.999
        elif want.dtype == torch.float32:
            tol = 1e-3 if bf16 else 2e-4
            torch.testing.assert_close(got, want, rtol=tol, atol=1e-4, msg=lambda msg, name=name: f"{name}: {msg}")
        elif want.numel():
            err = torch.linalg.vector_norm(got.float() - want.float())
            norm = torch.linalg.vector_norm(want.float())
            assert err <= 0.01 * norm, (name, err.item(), norm.item())
    return actual


@pytest.mark.parametrize("backend", [None, "inductor"], ids=["eager", "compile_fullgraph"])
def test_packed_cp_flash_shape(npu_device, backend):
    out, _, dq, _, _, _, teacher = _parity(_case(npu_device), backend=backend)
    for zeros in (out[3], dq[3], teacher[3], teacher[1], teacher[..., 2:4]):
        assert not torch.count_nonzero(zeros)
    assert torch.count_nonzero(teacher[..., 0])


def test_frozen_indexer_matches_tiled_softmax(npu_device, monkeypatch):
    import torch_npu

    for backend in (torch_npu.npu.matmul, torch_npu.npu.conv, torch_npu.npu.aclnn):
        monkeypatch.setattr(backend, "allow_hf32", False)
    run = _case(npu_device, flash=True, frozen_indexer=True)
    expected = run(A3CompressedAttention)
    with patch.object(A3CompressedAttention, "apply", side_effect=AssertionError("Unexpected fallback")):
        actual = run(_PyPTOCompressedAttention, backend="inductor")
    # Include the sink in softmax before rounding the attention output to BF16.
    assert expected[-1].item() > 0
    for i in (0, 1, 2, 5, 6):  # output, LSE, query gradient, sink gradient and logged KL
        torch.testing.assert_close(actual[i], expected[i], rtol=0, atol=0)


def test_saturated_query_gradient(npu_device):
    _, _, dq, *_ = _parity(_case(npu_device, empty=True, saturated=True))
    assert torch.all(dq[0] > 0)


def test_empty_pool(npu_device):
    _parity(_case(npu_device, empty=True))


def test_unsupported_dtype_and_zero_topk_fallback(npu_device):
    _parity(_case(npu_device, dtype=torch.float32, topk=112), fallback=True)
    _parity(_case(npu_device, empty=True, topk=0), fallback=True)


def test_flash_parity_and_time(npu_device):
    run = _case(npu_device, flash=True)
    for backend in ("inductor", "npugraph_ex"):
        _parity(run, backend=backend)
        times = [run(_PyPTOCompressedAttention, timed=True, backend=backend) for _ in range(5)]
        fwd, bwd, total, peak_mib = map(median, zip(*times, strict=True))
        print(
            f"A3PyPTOCompressedAttention BF16 T1024 H64 D512 W128 K512 {backend}-fullgraph median of 5 "
            f"fwd={fwd:.3f} ms bwd={bwd:.3f} ms total={total:.3f} ms peak allocated delta={peak_mib:.1f} MiB"
        )
