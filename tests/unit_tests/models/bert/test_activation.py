# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import math

import torch

from torchtitan_npu.models.bert import model_registry


def test_gelu_preserves_google_formula_and_bias_gradient():
    config = model_registry("debugmodel", task="question_answering")
    block_config = config.bert.encoder.layer[0].intermediate
    block_config.dense.inplace_wgrad_accum = False
    block = block_config.build()
    width = block.dense.out_features
    with torch.no_grad():
        block.dense.weight.zero_()
        block.dense.bias.copy_(torch.linspace(-3, 3, width))
    z = block.dense.bias.detach().clone().requires_grad_()
    expected = 0.5 * z * (1 + torch.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z.pow(3))))
    actual = block(torch.zeros(1, 1, block.dense.in_features))[0, 0]
    upstream = torch.linspace(-1, 1, width)
    (actual_grad,) = torch.autograd.grad(actual, block.dense.bias, upstream)
    (expected_grad,) = torch.autograd.grad(expected, z, upstream)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-6, atol=1e-6)


def test_qa_skips_pooler_and_preserves_encoder_pooled_output():
    model = model_registry("debugmodel", task="question_answering").build().eval()
    model.init_states()
    pooled = []
    handle = model.bert.pooler.register_forward_hook(lambda module, args, output: pooled.append(output))
    try:
        ids = torch.tensor([[2, 3]])
        with torch.no_grad():
            start, end = model(ids)
            assert not pooled
            sequence, pool = model.bert(ids)
            expected = model.qa_outputs(sequence)
        assert pooled[0] is pool
        torch.testing.assert_close(start, expected[..., 0])
        torch.testing.assert_close(end, expected[..., 1])
    finally:
        handle.remove()
