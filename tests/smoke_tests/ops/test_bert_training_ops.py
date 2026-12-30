# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""One NPU, eager BF16: BERT attention and W8A8 FFN forward and backward."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torchtitan.config import OverrideConfig, apply_overrides

from torchtitan_npu.models.bert import model_registry
from torchtitan_npu.override.bert.attention import AscBertSelfAttention


@pytest.fixture
def fused_attention():
    config = model_registry("base")
    apply_overrides(OverrideConfig(imports=["torchtitan_npu.override.bert.attention.fused_attention"]), config)
    attention = config.bert.encoder.layer[0].attention.self_attention.build()
    assert isinstance(attention, AscBertSelfAttention)
    return attention


@pytest.mark.smoke
def test_bert_bf16_qkv_projections_use_native_linear(npu_device, fused_attention):
    attention = fused_attention.to(npu_device, dtype=torch.bfloat16).eval()
    generator = torch.Generator().manual_seed(31)
    hidden = attention.query.in_features
    x = torch.randn(2, 16, hidden, generator=generator).to(npu_device, dtype=torch.bfloat16).requires_grad_()
    upstream = torch.randn(x.shape, generator=generator).to(x)
    bias = x.new_zeros(2, 1, 1, 16)
    with patch.object(torch.ops.npu, "npu_linear", wraps=torch.ops.npu.npu_linear) as kernel:
        attention(x, bias)
    assert kernel.call_count == 0
    for projection in (attention.query, attention.key, attention.value):
        params = (x, projection.weight, projection.bias)
        expected = F.linear(*params)
        actual = projection(x)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        for grad, ref in zip(
            torch.autograd.grad(actual, params, upstream), torch.autograd.grad(expected, params, upstream), strict=True
        ):
            torch.testing.assert_close(grad, ref, atol=0, rtol=0)


@pytest.mark.smoke
def test_bert_fused_attention_matches_bidirectional_masked_sdpa(npu_device, fused_attention):
    generator = torch.Generator().manual_seed(39)
    qkv = [torch.randn(2, 32, 768, generator=generator).bfloat16().requires_grad_() for _ in range(3)]
    device_qkv = [t.detach().to(npu_device).requires_grad_() for t in qkv]
    visible = torch.arange(32)[None, :] < torch.tensor([[32], [17]])
    mask = visible[:, None, None, :]
    bias = (~mask).to(device=npu_device, dtype=torch.bfloat16) * torch.finfo(torch.bfloat16).min
    fused_attention.eval()
    actual = fused_attention._attend(*device_qkv, bias)
    heads = [t.float().view(2, 32, 12, 64).transpose(1, 2) for t in qkv]
    expected = F.scaled_dot_product_attention(*heads, attn_mask=mask).transpose(1, 2).reshape(2, 32, 768)
    upstream = torch.randn(expected.shape, generator=generator).bfloat16()
    grads = torch.autograd.grad(actual, device_qkv, upstream.to(npu_device))
    expected_grads = torch.autograd.grad(expected, qkv, upstream.float())
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.cpu().float(), expected, atol=0.008, rtol=0.02)
    for actual_grad, expected_grad in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad.cpu().float(), expected_grad.float(), atol=0.008, rtol=0.025)


@pytest.mark.smoke
def test_bert_encoder_shares_one_padding_mask_across_npu_layers(npu_device):
    config = model_registry("base")
    config.bert.encoder.layer = config.bert.encoder.layer[:2]
    apply_overrides(OverrideConfig(imports=["torchtitan_npu.override.bert.attention.fused_attention"]), config)
    encoder = config.bert.encoder.build().to(npu_device, dtype=torch.bfloat16).eval()
    hidden = torch.zeros(2, 32, 768, device=npu_device, dtype=torch.bfloat16)
    blocked_keys = torch.arange(32)[None, :] >= torch.tensor([[23], [11]])
    bias = blocked_keys[:, None, None, :].to(hidden) * torch.finfo(hidden.dtype).min
    with (
        torch.no_grad(),
        patch.object(torch.ops.npu, "npu_fusion_attention_v3", wraps=torch.ops.npu.npu_fusion_attention_v3) as kernel,
    ):
        encoder(hidden, bias)
    first, second = kernel.call_args_list
    mask = first.kwargs["atten_mask"]
    assert first.args[4] == second.args[4] == "BSH"
    assert first.args[0].shape == hidden.shape
    assert second.kwargs["atten_mask"] is mask
    assert mask.is_contiguous()
    torch.testing.assert_close(mask.cpu(), blocked_keys[:, None, None, :].expand(2, 1, 32, 32))


@pytest.mark.smoke
def test_bert_attention_training_dropout_scales_visible_values(npu_device, fused_attention):
    # With only one visible key the pre-dropout attention probability is exactly one.
    fused_attention.train()
    fused_attention.dropout_prob = 0.5
    q = torch.zeros(1, 32, 768, device=npu_device, dtype=torch.bfloat16)
    v = torch.ones_like(q, requires_grad=True)
    bias = torch.full((1, 1, 1, 32), torch.finfo(q.dtype).min, dtype=q.dtype, device=npu_device)
    bias[..., 0] = 0
    with torch.random.fork_rng(devices=[npu_device], device_type="npu"):
        torch.npu.manual_seed(42)
        actual = fused_attention._attend(q, q, v, bias)
        (dv,) = torch.autograd.grad(actual.sum(), v)
    by_head = actual.detach().cpu().view(1, 32, 12, 64)
    retained = by_head[..., :1]
    assert set(retained.unique().tolist()) == {0.0, 2.0}
    torch.testing.assert_close(by_head, retained.expand_as(by_head))
    expected_dv = torch.zeros_like(dv, device="cpu")
    expected_dv.view_as(by_head)[:, 0] = retained.sum(dim=1)
    torch.testing.assert_close(dv.cpu(), expected_dv)


@pytest.mark.smoke
def test_bert_w8a8_ffn_matches_integer_forward_and_ste_gradients(npu_device):
    pytest.importorskip("torchao_npu")
    import torch_npu

    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.extensions.adaptor.torchao.converter import apply_quantization_converter

    config = model_registry("debugmodel")
    # Match the SQuAD recipe so the tested projection uses the W8A8 backward.
    config.bert.encoder.layer[0].intermediate.dense.inplace_wgrad_accum = False
    config = apply_quantization_converter(
        config,
        QuantizationExtensionConfig(enable_quantized_training=True, recipe="W8A8_INT"),
    )
    projection = config.bert.encoder.layer[0].intermediate.dense
    layer = projection.build().to(device=npu_device, dtype=torch.bfloat16)
    k, n = projection.in_features, projection.out_features
    generator = torch.Generator().manual_seed(23)
    # Exact BF16 scales and off-grid values distinguish integer rounding from a floating GEMM.
    x = torch.rand(8, k, generator=generator).mul_(8).sub_(4).bfloat16()
    w = torch.rand(n, k, generator=generator).mul_(8).sub_(4).bfloat16()
    x[:, 0] = w[:, -1] = 127
    x *= (2 ** (torch.arange(8) % 3)).view(-1, 1)
    w *= (2 ** (torch.arange(n) % 3)).view(-1, 1)
    bias = torch.linspace(-1, 1, n).bfloat16()
    with torch.no_grad():
        layer.weight.copy_(w)
        layer.bias.copy_(bias)
    inputs = x.to(npu_device).view(2, 4, k).requires_grad_()
    upstream = torch.randn(8, n, generator=generator).bfloat16()
    with patch.object(torch_npu, "npu_quant_matmul", wraps=torch_npu.npu_quant_matmul) as int8_matmul:
        output = layer(inputs)
        int8_matmul.assert_called_once()
        dx, dw, db = torch.autograd.grad(
            output, (inputs, layer.weight, layer.bias), upstream.to(npu_device).view_as(output)
        )
        int8_matmul.assert_called_once()
    x_scale = x.float().abs().amax(dim=1, keepdim=True) / 127
    w_scale = w.float().abs().amax(dim=1, keepdim=True) / 127
    x_codes = (x.float() / x_scale).round()
    w_codes = (w.float() / w_scale).round()
    expected = ((x_codes @ w_codes.T) * x_scale * w_scale.T).bfloat16() + bias
    torch.testing.assert_close(output.cpu().reshape_as(expected), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        dx.cpu().reshape_as(x), (upstream.float() @ (w_codes * w_scale)).bfloat16(), rtol=0, atol=0
    )
    torch.testing.assert_close(dw.cpu(), (upstream.float().T @ (x_codes * x_scale)).bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(db.cpu(), upstream.sum(0))
