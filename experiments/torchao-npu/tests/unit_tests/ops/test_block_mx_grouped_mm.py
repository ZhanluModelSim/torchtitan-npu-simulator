# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Check the real grouped matmul autograd function with CPU unit-scale kernels."""

import sys
from unittest.mock import Mock

import pytest
import torch
import torch_npu
from torchao_npu.ops import block_mx_ops
from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig
from torchao_npu.quantized_tensors import GroupedMXTensor, MXTensor


def test_grouped_wgrad_save_is_detached_but_input_and_weight_receive_gradients(monkeypatch):
    def quantize(x, offsets, **kwargs):
        scales = torch.ones((x.size(0) // 64 + offsets.numel(), x.size(1), 2), dtype=torch.float8_e8m0fnu)
        return x.to(torch.float8_e4m3fn), scales

    def grouped_mm(a, b, *, offs):
        slices = [slice(0, offs[0]), slice(offs[0], offs[1])]
        if b.ndim == 3:
            return torch.cat([a[rows] @ weight for rows, weight in zip(slices, b, strict=True)])
        return torch.stack([a.qdata[:, rows].float() @ b.qdata[rows].float() for rows in slices])

    monkeypatch.setattr(torch_npu, "npu_grouped_dynamic_mx_quant", quantize)
    monkeypatch.setattr(MXTensor, "from_hp", lambda x, config, axis: x)
    monkeypatch.setattr(block_mx_ops, "_maybe_quantize_weight_operand", lambda b, *args, **kwargs: (b, b))
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", grouped_mm)

    x = (torch.arange(128 * 4).reshape(128, 4) % 5).float().requires_grad_()
    weights = (torch.arange(2 * 4 * 3).reshape(2, 4, 3) % 7).float().requires_grad_()
    offsets = torch.tensor([32, 128], dtype=torch.int32)
    actual = block_mx_ops.to_block_mx_then_grouped_mm(x, weights, offsets, MXQuantizeConfig(), BlockMXQuantizeConfig())
    saved, _, saved_offsets = actual.grad_fn.saved_tensors
    assert isinstance(saved, GroupedMXTensor) and not saved.requires_grad
    torch.testing.assert_close(saved.qdata.float(), x)
    torch.testing.assert_close(saved_offsets, offsets)

    expected = torch.cat((x[:32] @ weights[0], x[32:] @ weights[1]))
    torch.testing.assert_close(actual, expected)
    dy = (torch.arange(actual.numel()).reshape_as(actual) % 3).float()
    torch.testing.assert_close(
        torch.autograd.grad(actual, (x, weights), dy),
        torch.autograd.grad(expected, (x, weights), dy),
    )


@pytest.mark.parametrize("compiling", [False, True])
def test_block_mx_forward_without_remat(monkeypatch, compiling):
    config = MXQuantizeConfig()
    region = "w2.projection"
    weight_config = BlockMXQuantizeConfig(forward_only_region=region if compiling else None)
    x = torch.arange(128).reshape(2, 64).float() % 5
    weight = torch.eye(64)
    offsets = torch.tensor([2], dtype=torch.int32)
    scales = torch.ones((2, 1, 2), dtype=torch.float8_e8m0fnu)
    mx_x = MXTensor(x.to(config.elem_dtype), scales, x.dtype, -1, config)
    quantize = Mock(return_value=mx_x)

    monkeypatch.setitem(sys.modules, "torch_remat", None)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    monkeypatch.setattr(
        block_mx_ops, "_maybe_quantize_operands_then_save_for_backward", lambda ctx, a, b, *args, **kw: (a, b)
    )
    monkeypatch.setattr(block_mx_ops, "_maybe_quantize_weight_operand", lambda b, *args, **kw: (b, b))
    monkeypatch.setattr(GroupedMXTensor, "from_hp", lambda a, offs, config: a)
    monkeypatch.setattr(MXTensor, "from_hp", quantize)
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", lambda a, b, *, offs: a.qdata.float() @ b[0])

    dense = block_mx_ops.to_block_mx_then_mm(x, weight, config, weight_config)
    grouped = block_mx_ops.to_block_mx_then_grouped_mm(x, weight[None], offsets, config, weight_config)
    prequantized = block_mx_ops.to_block_mx_then_grouped_mm(
        mx_x, weight[None], offsets, config, BlockMXQuantizeConfig(forward_only_region=region)
    )
    torch.testing.assert_close((dense, grouped, prequantized), (x, x, x))
    quantize.assert_called_once_with(x, config, -1)
