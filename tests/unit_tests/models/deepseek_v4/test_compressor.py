# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from torchtitan_npu.models.deepseek_v4.compressor import Indexer, _hadamard


def test_indexer_rotation_retraces_with_real_outputs_and_gradients():
    # Sylvester H4, written independently of the cached constructor.
    matrix = (
        torch.tensor(
            [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
            dtype=torch.float64,
        )
        / 2
    )
    x = torch.tensor([[1.0, -2.0, 3.0, 0.5]], dtype=torch.float64)
    grad = torch.tensor([[0.5, 1.0, -1.0, 2.0]], dtype=torch.float64)
    _hadamard.cache_clear()
    try:
        for value in (x, x + 1):
            graph = make_fx(
                lambda tensor: (
                    Indexer._rotate_activation(tensor),
                    torch.func.grad(lambda item: (Indexer._rotate_activation(item) * grad).sum())(tensor),
                ),
                tracing_mode="fake",
                _allow_non_fake_inputs=True,
            )(value)
            output, input_grad = graph(value)

            torch.testing.assert_close(output, value @ matrix.T, rtol=0, atol=0)
            torch.testing.assert_close(input_grad, grad @ matrix, rtol=0, atol=0)
    finally:
        _hadamard.cache_clear()


def test_indexer_rotation_compiles_with_fullgraph_torch_compile():
    matrix = (
        torch.tensor(
            [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
            dtype=torch.float64,
        )
        / 2
    )
    x = torch.tensor([[1.0, -2.0, 3.0, 0.5]], dtype=torch.float64, requires_grad=True)
    grad = torch.tensor([[0.5, 1.0, -1.0, 2.0]], dtype=torch.float64)
    compiled = torch.compile(Indexer._rotate_activation, backend="eager", fullgraph=True)

    _hadamard.cache_clear()
    try:
        output = compiled(x)
        output.backward(grad)

        torch.testing.assert_close(output, x.detach() @ matrix.T, rtol=0, atol=0)
        assert x.grad is not None
        torch.testing.assert_close(x.grad, grad @ matrix, rtol=0, atol=0)
    finally:
        _hadamard.cache_clear()
