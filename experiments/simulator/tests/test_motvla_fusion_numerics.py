"""Fused MotVLA boundaries keep the reference math and its gradients."""

import math

import pytest
import torch
from torchtitan_simulator.compat.motvla import (
    _fused_rms_norm,
    _fused_rms_norm_grad,
    _gqa_sink_attention,
    _gqa_sink_attention_grad,
)


def reference_rms_norm(x, weight, eps):
    y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def reference_grouped_attention(q, k, v, allowed, sink, query_chunk):
    b, n, h, d = q.shape
    kh = k.shape[2]
    groups = h // kh
    result = []
    for start in range(0, n, query_chunk):
        end = min(n, start + query_chunk)
        qq = q[:, start:end].float().reshape(b, end - start, kh, groups, d)
        score = torch.einsum("bqhgd,bkhd->bqhgk", qq, k.float()) / math.sqrt(d)
        score = score.masked_fill(~allowed[:, start:end, None, None, :], -torch.inf)
        extra = sink.float().view(1, 1, kh, groups, 1).expand(b, end - start, -1, -1, -1)
        prob = torch.cat((score, extra), -1).softmax(-1)[..., :-1]
        y = torch.einsum("bqhgk,bkhd->bqhgd", prob, v.float())
        result.append(y.reshape(b, end - start, h, d).to(q.dtype))
    return torch.cat(result, 1)


def test_rms_norm_matches_reference_and_rstd_contract():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(16, requires_grad=True)
    y, rstd = _fused_rms_norm(x, weight, 1e-6)
    expected = reference_rms_norm(x.detach(), weight.detach(), 1e-6)
    torch.testing.assert_close(y, expected)
    manual = torch.rsqrt(x.detach().float().square().mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(rstd, manual)
    assert rstd.shape == (*x.shape[:-1], 1) and rstd.dtype == torch.float32


def test_rms_norm_gradients_match_autograd():
    torch.manual_seed(1)
    x = torch.randn(3, 7, 12, dtype=torch.bfloat16)
    weight = torch.randn(12)
    dy = torch.randn(3, 7, 12, dtype=torch.bfloat16)
    inverse = torch.rsqrt(x.detach().float().square().mean(-1, keepdim=True) + 1e-6)
    dx, dgamma = _fused_rms_norm_grad(dy, x, weight, inverse)
    reference_x = x.detach().clone().requires_grad_(True)
    reference_w = weight.detach().clone().requires_grad_(True)
    reference_rms_norm(reference_x, reference_w, 1e-6).backward(dy)
    torch.testing.assert_close(dx.float(), reference_x.grad.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dgamma.float(), reference_w.grad.float(), rtol=2e-2, atol=2e-2)


def test_gqa_attention_matches_reference_and_rejects_bad_geometry():
    torch.manual_seed(2)
    q = torch.randn(2, 6, 4, 8, dtype=torch.bfloat16)
    k = torch.randn(2, 9, 2, 8, dtype=torch.bfloat16)
    v = torch.randn(2, 9, 2, 8, dtype=torch.bfloat16)
    positions = torch.arange(9)
    allowed = (positions[None, :] <= positions[:, None])[None].expand(2, -1, -1).clone()
    allowed[:, :, 8] = False
    sink = torch.randn(4)
    y = _gqa_sink_attention(q, k, v, allowed, sink, 4)
    torch.testing.assert_close(y, reference_grouped_attention(q, k, v, allowed, sink, 4))
    with pytest.raises(RuntimeError):
        _gqa_sink_attention(q, k, v, allowed[:, :, :5], sink, 4)


def test_gqa_attention_gradients_match_autograd():
    torch.manual_seed(3)
    q = torch.randn(1, 5, 4, 6, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 8, 2, 6, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 8, 2, 6, dtype=torch.bfloat16, requires_grad=True)
    sink = torch.randn(4, requires_grad=True)
    positions = torch.arange(8)
    allowed = (positions[None, :] <= positions[:, None])[None]
    dy = torch.randn(1, 5, 4, 6, dtype=torch.bfloat16)
    dq, dk, dv, dsink = _gqa_sink_attention_grad(q, k, v, allowed, sink, dy, 3)
    reference = [
        t.detach().clone().requires_grad_(True)
        for t in (q, k, v, sink)
    ]
    reference_grouped_attention(*reference[:3], allowed, reference[3], 3).backward(dy)
    torch.testing.assert_close(dq.float(), reference[0].grad.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dk.float(), reference[1].grad.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dv.float(), reference[2].grad.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dsink.float(), reference[3].grad.float(), rtol=2e-2, atol=2e-2)


def test_fake_kernels_propagate_meta_shapes():
    with torch._subclasses.FakeTensorMode():
        q = torch.empty((2, 6, 4, 8), dtype=torch.bfloat16)
        k = torch.empty((2, 9, 2, 8), dtype=torch.bfloat16)
        v = torch.empty_like(k)
        allowed = torch.empty((2, 6, 9), dtype=torch.bool)
        sink = torch.empty(4)
        y = torch.ops.fused.gqa_sink_attention.default(q, k, v, allowed, sink, 4)
        assert y.shape == q.shape and y.dtype == q.dtype
        dy = torch.empty_like(q)
        grads = torch.ops.fused.gqa_sink_attention_grad.default(q, k, v, allowed, sink, dy, 4)
        assert [tuple(g.shape) for g in grads] == [
            tuple(q.shape),
            tuple(k.shape),
            tuple(v.shape),
            tuple(sink.shape),
        ]
        _out, rstd = torch.ops.fused.rms_norm.default(
            torch.empty((3, 5, 12), dtype=torch.bfloat16),
            torch.empty(12),
            1e-6,
        )
        assert rstd.shape == (3, 5, 1) and rstd.dtype == torch.float32


def test_backward_boundary_returns_one_value_per_input():
    q = torch.empty((1, 4, 4, 8), dtype=torch.bfloat16, device="meta", requires_grad=True)
    k = torch.empty((1, 6, 2, 8), dtype=torch.bfloat16, device="meta", requires_grad=True)
    v = torch.empty_like(k, requires_grad=True)
    allowed = torch.ones((1, 4, 6), dtype=torch.bool, device="meta")
    sink = torch.zeros(4, device="meta", requires_grad=True)
    y = torch.ops.fused.gqa_sink_attention.default(q, k, v, allowed, sink, 2)
    y.sum().backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None and sink.grad is not None
    x = torch.empty((2, 6), dtype=torch.bfloat16, device="meta", requires_grad=True)
    weight = torch.ones(6, device="meta", requires_grad=True)
    out, _ = torch.ops.fused.rms_norm.default(x, weight, 1e-6)
    out.sum().backward()
    assert x.grad is not None and weight.grad is not None
