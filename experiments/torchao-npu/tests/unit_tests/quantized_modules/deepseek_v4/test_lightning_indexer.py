# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Quantized V4 selector wiring with CPU stand-ins for QLI and SLIKG kernels."""

from types import SimpleNamespace

import pytest
import torch
from torchao.quantization.qat import QATStep
from torchao.quantization.quant_api import quantize_
from torchao_npu.configs.module_swap_configs.deepseek_v4.quant_lightning_indexer import (
    DeepSeekV4QuantLightningIndexerConfig,
)
from torchao_npu.quantized_modules.deepseek_v4 import lightning_indexer


@pytest.mark.parametrize("batch", [1, 2])
def test_module_swap_routes_teacher_to_indexer_inputs(monkeypatch, batch):
    tokens, heads, dim, topk = 8, 2, 4, 4
    query = torch.zeros(batch * tokens, heads, dim, dtype=torch.bfloat16, requires_grad=True)
    key = torch.zeros(batch * 2, dim, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.zeros(batch * tokens, heads, dtype=torch.bfloat16, requires_grad=True)
    forward_record = torch.tensor([7], dtype=torch.int32)
    backward_record = torch.tensor([9], dtype=torch.int32)
    cu_q = torch.arange(batch + 1, dtype=torch.int32) * tokens
    cu_k = torch.arange(batch + 1, dtype=torch.int32) * 2
    used_q = torch.full((batch,), tokens, dtype=torch.int32)
    used_k = torch.full((batch,), 2, dtype=torch.int32)
    residual = torch.zeros(batch, dtype=torch.int32)
    metadata = SimpleNamespace(forward=forward_record, backward=backward_record)
    seen = {}

    def input_adapter(module, q, k, w, md):
        # The host adapter establishes packed TND operands before the autograd node.
        assert md is metadata
        return lightning_indexer.QuantizedLightningIndexerInputs(
            query=q,
            key=k.unsqueeze(1).contiguous(),
            weights=w.float(),
            topk=topk,
            metadata=md.forward,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            cmp_residual_k=residual,
            backward_metadata=md.backward,
            seqused_q=used_q,
            seqused_k=used_k,
        )

    def quant_li(q, k, w, query_config, key_config, **kwargs):
        seen["forward"] = kwargs
        seen["operands"] = q, k, w
        indices = torch.tensor([0, -1, 1, -1], dtype=torch.int32).repeat(batch * tokens, 1).unsqueeze(1)
        return indices, torch.tensor([[-3.0, 6.0, 9.0, 12.0]]).expand_as(indices)

    def slikg(**kwargs):
        seen["backward"] = kwargs
        return (
            torch.full_like(kwargs["q"], 2),
            torch.full_like(kwargs["k"], 3),
            torch.full_like(kwargs["w"], 4),
            None,
        )

    monkeypatch.setattr(lightning_indexer, "quant_lightning_indexer", quant_li)
    monkeypatch.setattr(torch.ops.cann_ops_transformer, "sparse_lightning_indexer_kl_loss_grad", slikg, raising=False)
    selector = torch.nn.Identity()
    original_forward = selector.forward
    config = DeepSeekV4QuantLightningIndexerConfig(input_adapter=input_adapter)

    quantize_(selector, config, filter_fn=lambda module, fqn: module is selector)
    indices, scores = selector(query, key, weights, attention_metadata=metadata)

    assert selector.forward.__func__ is lightning_indexer.quantized_lightning_indexer_forward
    assert indices.shape == (batch * tokens, topk) and indices.dtype == torch.int32
    assert not indices.requires_grad
    assert scores.shape == indices.shape and scores.dtype == torch.float32
    assert scores.grad_fn is not None
    torch.testing.assert_close(indices[0], torch.tensor([1, 0, -1, -1], dtype=torch.int32))
    torch.testing.assert_close(scores[0], torch.tensor([9.0, -3.0, -torch.inf, -torch.inf]))
    assert seen["forward"]["metadata"] is forward_record
    assert seen["forward"]["quant_mode"] == 5
    assert seen["forward"]["topk"] == topk
    assert seen["forward"]["seqused_q"] is used_q
    assert seen["forward"]["seqused_k"] is used_k
    for operands, expected_shape in zip(
        seen["operands"], [(batch * tokens, heads, dim), (batch * 2, 1, dim), (batch * tokens, heads)], strict=True
    ):
        assert operands.shape == expected_shape

    # Attention already masked padding and scaled the teacher by the objective coefficient and denominator.
    teacher = torch.tensor([8.0, 4.0, 0.0, 0.0]).expand(batch * tokens, topk)
    scores.backward(teacher)

    backward = seen["backward"]
    assert backward["metadata"] is backward_record
    torch.testing.assert_close(backward["sparse_indices"], indices.reshape(batch * tokens, 1, topk))
    expected_teacher = teacher.reshape(batch * tokens, 1, topk)
    torch.testing.assert_close(backward["attn_softmax_l1_norm"], expected_teacher, rtol=0, atol=0)
    for name, expected in [
        ("cu_seqlens_q", cu_q),
        ("cu_seqlens_k", cu_k),
        ("seqused_q", used_q),
        ("seqused_k", used_k),
        ("cmp_residual_k", residual),
    ]:
        assert backward[name] is expected
    assert backward["layout_q"] == "TND" and backward["layout_k"] == "TND"
    assert backward["mask_mode"] == 3 and backward["cmp_ratio"] == 4
    torch.testing.assert_close(query.grad, torch.full_like(query, 2), rtol=0, atol=0)
    torch.testing.assert_close(key.grad, torch.full_like(key, 3), rtol=0, atol=0)
    torch.testing.assert_close(weights.grad, torch.full_like(weights, 4), rtol=0, atol=0)
    quantize_(
        selector, DeepSeekV4QuantLightningIndexerConfig(step=QATStep.CONVERT), filter_fn=lambda m, fqn: m is selector
    )
    assert selector.forward == original_forward


def test_module_swap_rejects_missing_teacher_gradient(monkeypatch):
    query = torch.ones(2, 1, 4, dtype=torch.bfloat16, requires_grad=True)
    key = torch.ones(1, 4, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.ones(2, 1, dtype=torch.bfloat16, requires_grad=True)
    record = torch.tensor([7], dtype=torch.int32)

    def input_adapter(module, q, k, w, metadata):
        return lightning_indexer.QuantizedLightningIndexerInputs(
            query=q,
            key=k.unsqueeze(1),
            weights=w.float(),
            topk=1,
            metadata=metadata,
            cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32),
            cu_seqlens_k=torch.tensor([0, 1], dtype=torch.int32),
            cmp_residual_k=torch.zeros(1, dtype=torch.int32),
            backward_metadata=metadata,
        )

    def quant_li(q, *args, **kwargs):
        return torch.zeros(q.size(0), 1, 1, dtype=torch.int32), torch.ones(q.size(0), 1, 1)

    def slikg(**kwargs):
        pytest.fail("SLIKG must not run without a teacher gradient")

    class AttentionWithoutTeacher(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, scores):
            return q.clone()

        @staticmethod
        def backward(ctx, grad_output):
            # Keep the carrier edge in the graph, but omit the attention's teacher.
            return grad_output, None

    monkeypatch.setattr(lightning_indexer, "quant_lightning_indexer", quant_li)
    monkeypatch.setattr(torch.ops.cann_ops_transformer, "sparse_lightning_indexer_kl_loss_grad", slikg, raising=False)
    selector = torch.nn.Identity()
    quantize_(
        selector,
        DeepSeekV4QuantLightningIndexerConfig(input_adapter=input_adapter),
        filter_fn=lambda module, fqn: module is selector,
    )
    _, scores = selector(query, key, weights, attention_metadata=record)

    with pytest.raises(RuntimeError, match="missing the teacher gradient from sparse attention"):
        AttentionWithoutTeacher.apply(query, scores).sum().backward()


_VENDOR_LIB = None


def _install_vendor_slikg():
    """Register the vendor SLIKG op as a real OpOverloadPacket (as on device)."""
    global _VENDOR_LIB
    vendor = getattr(torch.ops.cann_ops_transformer, "sparse_lightning_indexer_kl_loss_grad", None)
    if isinstance(vendor, torch._ops.OpOverloadPacket):
        return vendor
    _VENDOR_LIB = torch.library.Library("cann_ops_transformer", "FRAGMENT")
    _VENDOR_LIB.define(
        "sparse_lightning_indexer_kl_loss_grad(Tensor q, Tensor k, Tensor w, Tensor sparse_indices, "
        "Tensor attn_softmax_l1_norm, Tensor metadata, Tensor cu_seqlens_q, Tensor cu_seqlens_k, "
        "Tensor? seqused_q, Tensor? seqused_k, Tensor? cmp_residual_k, str layout_q, str layout_k, "
        "int mask_mode, int cmp_ratio) -> (Tensor, Tensor, Tensor, Tensor)"
    )
    return torch.ops.cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad


def test_backward_prefers_compiled_grad_op_while_compiling(monkeypatch):
    from torchtitan_npu.override.deepseek_v4.lightning_indexer import ascendc

    monkeypatch.setattr(ascendc, "_IS_A5", True)
    monkeypatch.setattr(ascendc, "_sparse_indexer_kl_grad_op", None)
    monkeypatch.setattr(ascendc, "_indexer_ops_attempted", False)
    compiled_calls, vendor_calls = [], []

    # ``register_sparse_indexer_kl_grad`` needs a real OpOverloadPacket for the
    # vendor op, which the on-device CANN package always provides.
    vendor_packet = _install_vendor_slikg()
    monkeypatch.setattr(
        torch.ops.cann_ops_transformer, "sparse_lightning_indexer_kl_loss_grad", vendor_packet, raising=False
    )
    compiled_grad = ascendc.register_sparse_indexer_kl_grad()
    assert compiled_grad is not None
    assert compiled_grad is ascendc.registered_sparse_indexer_kl_grad()
    assert compiled_grad is torch.ops.torchtitan_npu.sparse_indexer_kl_grad

    # The dispatcher hands kernel implementations the schema's positional
    # arguments it was called with; arguments left at their schema default are
    # not forwarded.  Map them by the schema (the registered op reuses the
    # vendor schema) and fill the defaults back in.
    schema_args = vendor_packet.default._schema.arguments
    arg_names = tuple(str(arg.name) for arg in schema_args)
    arg_defaults = {str(arg.name): arg.default_value for arg in schema_args if arg.has_default_value()}

    def as_kwargs(args, kwargs):
        return {**arg_defaults, **dict(zip(arg_names, args, strict=False)), **kwargs}

    def vendor_grad(*args, **kwargs):
        kwargs = as_kwargs(args, kwargs)
        vendor_calls.append(kwargs)
        return torch.full_like(kwargs["q"], 4), torch.full_like(kwargs["k"], 5), torch.full_like(kwargs["w"], 6), None

    def compiled_grad_call(*args, **kwargs):
        kwargs = as_kwargs(args, kwargs)
        compiled_calls.append(kwargs)
        return (
            torch.full_like(kwargs["q"], 11),
            torch.full_like(kwargs["k"], 25),
            torch.full_like(kwargs["w"], 36),
            torch.empty(0),
        )

    # The registered op forwards to the vendor op through the torch.ops
    # namespace, so redirecting that namespace attribute captures its calls.
    monkeypatch.setattr(
        torch.ops.cann_ops_transformer, "sparse_lightning_indexer_kl_loss_grad", compiled_grad_call, raising=False
    )

    q = torch.ones(2, 1, 4, dtype=torch.bfloat16)
    k = torch.ones(1, 1, 4, dtype=torch.bfloat16)
    w = torch.ones(2, 1, dtype=torch.bfloat16)
    indices = torch.zeros(2, 1, 1, dtype=torch.int32)
    record = torch.tensor([7], dtype=torch.int32)
    cu_q = torch.tensor([0, 2], dtype=torch.int32)
    cu_k = torch.tensor([0, 1], dtype=torch.int32)
    used_q = torch.tensor([2], dtype=torch.int32)
    used_k = torch.tensor([1], dtype=torch.int32)
    residual = torch.zeros(1, dtype=torch.int32)
    inputs = lightning_indexer.QuantizedLightningIndexerInputs(
        query=q,
        key=k,
        weights=w,
        topk=1,
        metadata=record,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        cmp_residual_k=residual,
        backward_metadata=record,
        seqused_q=used_q,
        seqused_k=used_k,
    )
    config = SimpleNamespace(layout_q="TND", layout_k="TND", mask_mode=3, cmp_ratio=4)
    ctx = SimpleNamespace(saved_tensors=(q, k, w, indices), inputs=inputs, config=config)
    teacher = torch.ones(2, 1)

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    dq, dk, dw, _, _ = lightning_indexer._QuantLightningIndexerTND.backward(ctx, None, teacher)
    assert len(compiled_calls) == 1 and not vendor_calls
    kwargs = compiled_calls[0]
    assert kwargs["q"] is q and kwargs["k"] is k and kwargs["w"] is w
    assert kwargs["metadata"] is record and kwargs["sparse_indices"] is indices
    assert kwargs["attn_softmax_l1_norm"] is teacher
    assert kwargs["seqused_q"] is used_q and kwargs["seqused_k"] is used_k
    assert kwargs["cu_seqlens_q"] is cu_q and kwargs["cu_seqlens_k"] is cu_k
    assert kwargs["cmp_residual_k"] is residual
    assert (kwargs["layout_q"], kwargs["layout_k"], kwargs["mask_mode"], kwargs["cmp_ratio"]) == ("TND", "TND", 3, 4)
    torch.testing.assert_close(dq, torch.full_like(q, 11))
    torch.testing.assert_close(dk, torch.full_like(k, 25))
    torch.testing.assert_close(dw, torch.full_like(w, 36))

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(
        torch.ops.cann_ops_transformer, "sparse_lightning_indexer_kl_loss_grad", vendor_grad, raising=False
    )
    dq, dk, dw, _, _ = lightning_indexer._QuantLightningIndexerTND.backward(ctx, None, teacher)
    assert len(vendor_calls) == 1
    torch.testing.assert_close(dq, torch.full_like(q, 4))
    torch.testing.assert_close(dk, torch.full_like(k, 5))
    torch.testing.assert_close(dw, torch.full_like(w, 6))


def test_a5_sparse_indexer_kl_grad_registration_is_idempotent(monkeypatch):
    from torchtitan_npu.override.deepseek_v4.lightning_indexer import ascendc

    vendor_packet = _install_vendor_slikg()
    monkeypatch.setattr(
        torch.ops.cann_ops_transformer, "sparse_lightning_indexer_kl_loss_grad", vendor_packet, raising=False
    )
    monkeypatch.setattr(ascendc, "_IS_A5", False)
    monkeypatch.setattr(ascendc, "_sparse_indexer_kl_grad_op", None)
    monkeypatch.setattr(ascendc, "_indexer_ops_attempted", False)
    assert ascendc.register_sparse_indexer_kl_grad() is None

    monkeypatch.setattr(ascendc, "_IS_A5", True)
    first = ascendc.register_sparse_indexer_kl_grad()
    second = ascendc.register_sparse_indexer_kl_grad()
    assert first is not None and first is second
    assert first is torch.ops.torchtitan_npu.sparse_indexer_kl_grad
    assert ascendc.registered_sparse_indexer_kl_grad() is first
