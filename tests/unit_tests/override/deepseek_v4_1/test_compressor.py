# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU checks for V4.1 pooling and its opt-in CANN boundary."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.distributed.tensor import DTensor
from torchtitan.config import OverrideConfig, apply_overrides
from torchtitan.models.common import ComplexRoPE, Linear

from torchtitan_npu.models.deepseek_v4.context_parallel import ContextParallelConverter
from torchtitan_npu.models.deepseek_v4_1 import _debugmodel, _make_compressor_config
from torchtitan_npu.models.deepseek_v4_1.compressor import CompressorImplementation
from torchtitan_npu.ops.ascendc.ds41_compressor import compressor
from torchtitan_npu.override.deepseek_v4_1.compressor import ascendc

_OVERRIDE = "torchtitan_npu.override.deepseek_v4_1.compressor.asc"


@pytest.mark.parametrize("cp", [False, True])
def test_override_only_replaces_pooling_config(cp):
    model = _debugmodel(vision=False)
    if cp:
        ContextParallelConverter.Config().build().convert(model)
    nodes = [layer.attention.compressor for layer in model.layers]
    assert nodes and all(type(node.implementation) is CompressorImplementation.Config for node in nodes)
    before = [(node.wkv, node.wgate, node.norm, node.rope) for node in nodes]
    apply_overrides(OverrideConfig(imports=[_OVERRIDE]), model)
    for layer, original in zip(model.layers, before, strict=True):
        node = layer.attention.compressor
        assert type(node.implementation) is ascendc.AscV41CompressorImplementation.Config
        assert (node.wkv, node.wgate, node.norm, node.rope) == original


def test_full_dtensor_rejected_before_model_build():
    model = _debugmodel(vision=False)
    config = SimpleNamespace(
        override=OverrideConfig(imports=[_OVERRIDE]),
        parallelism=SimpleNamespace(tensor_parallel_degree=1, pipeline_parallel_degree=1, spmd_backend="full_dtensor"),
    )
    with pytest.raises(ValueError, match=r"full_dtensor.*TP=1"):
        model.update_from_config(config=config)


def _projection(bias=False):
    return Linear.Config(in_features=8, out_features=4, bias=bias).build()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_default_matches_inline_pooling_and_gradients(dtype):
    hidden = torch.randn(2, 6, 8, dtype=dtype, requires_grad=True)
    kv, gate = _projection(True).to(dtype), _projection(True).to(dtype)
    keys = kv(hidden).reshape(2, 3, 2, 4)
    scores = gate(hidden).reshape(2, 3, 2, 4)
    expected = (keys.float() * scores.float().softmax(dim=2)).sum(dim=2).to(dtype)
    actual = CompressorImplementation.Config().build()(hidden, kv, gate, 2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    operands = (hidden, *kv.parameters(), *gate.parameters())
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, operands, upstream),
        torch.autograd.grad(expected, operands, upstream),
        rtol=0,
        atol=0,
    )


@pytest.fixture
def cann_kernel(monkeypatch):
    kernel = Mock(CacheMode=SimpleNamespace(RING_BUFFER=2))
    monkeypatch.setitem(
        sys.modules, "cann_ops_transformer.ops.attention.compressor", SimpleNamespace(compressor_v2=kernel)
    )
    return kernel


def test_compressor_forward_uses_fresh_ring_state(cann_kernel):
    node = _make_compressor_config(
        dim=1024,
        head_dim=128,
        compress_ratio=2,
        norm_eps=1e-6,
        is_source=True,
        rope=ComplexRoPE.Config(dim=128, max_seq_len=6, theta=10000),
    )
    apply_overrides(OverrideConfig(imports=[_OVERRIDE]), node)
    module = node.build()
    module.init_states()
    module.wkv.bfloat16()
    module.wgate.bfloat16()
    hidden = torch.randn(2, 6, 1024, dtype=torch.bfloat16)
    positions = torch.arange(6).expand(2, -1)
    pooled = torch.randn(2, 3, 128, dtype=torch.bfloat16)
    cann_kernel.return_value = pooled
    states = []
    for _ in range(2):
        rotated, latent = module(hidden, positions)
        torch.testing.assert_close(latent, module.norm(pooled))
        expected = module.rope(latent.unsqueeze(2), positions=positions[:, ::2])
        torch.testing.assert_close(rotated, expected.squeeze(2))
        x, kv, gate, state = cann_kernel.call_args.args
        assert x is hidden and kv is module.wkv.weight and gate is module.wgate.weight
        assert state.shape == (3, 32, 256) and state.dtype == torch.float32
        assert torch.count_nonzero(state) == 0
        kwargs = cann_kernel.call_args.kwargs
        assert kwargs["cmp_ratio"] == 2 and kwargs["cache_mode"] == 2
        torch.testing.assert_close(kwargs["state_block_table"], torch.tensor([1, 2], dtype=torch.int32))
        torch.testing.assert_close(kwargs["start_pos"], torch.zeros(2, dtype=torch.int32))
        states.append(state)
    assert cann_kernel.call_count == 2
    assert states[0].data_ptr() != states[1].data_ptr()


@pytest.mark.parametrize("kv_bias,gate_bias", [(True, False), (False, True)])
def test_fused_projection_rejects_bias(cann_kernel, kv_bias, gate_bias):
    fused = ascendc.AscV41CompressorImplementation.Config().build()
    with pytest.raises(ValueError, match="bias=False"):
        fused(torch.empty(1, 2, 8), _projection(kv_bias), _projection(gate_bias), 2)


def test_unsupported_projection_and_ratio(cann_kernel):
    fused = ascendc.AscV41CompressorImplementation.Config().build()
    hidden = torch.empty(1, 2, 8)
    with pytest.raises(ValueError, match="ratio 2"):
        fused(hidden, _projection(), _projection(), 4)
    with pytest.raises(ValueError, match="plain Linear"):
        fused(hidden, torch.nn.Linear(8, 4), _projection(), 2)


@pytest.mark.parametrize("position,name", enumerate(("hidden", "weight_kv", "weight_gate")))
def test_dtensor_error_identifies_operand(position, name):
    args = [torch.empty(1, 2, 1024), torch.empty(128, 1024), torch.empty(128, 1024)]
    args[position] = Mock(spec=DTensor)
    with pytest.raises(ValueError, match=f"DTensor for {name}"):
        compressor(*args, compressor_v2=Mock())


@pytest.mark.parametrize(
    "batch,length,width,dim,dtype,message",
    [
        (0, 2, 1024, 128, torch.bfloat16, "nonempty"),
        (1, 0, 1024, 128, torch.bfloat16, "positive even"),
        (1, 3, 1024, 128, torch.bfloat16, "positive even"),
        (1, 2, 1024, 64, torch.bfloat16, "head dimensions"),
        (1, 2, 512, 128, torch.bfloat16, "hidden width"),
        (1, 2, 1025, 128, torch.bfloat16, "aligned"),
        (1, 2, 10752, 128, torch.bfloat16, "hidden width"),
        (1, 2, 1024, 128, torch.float32, "BF16"),
    ],
)
def test_unsupported_input_rejected_before_kernel_call(batch, length, width, dim, dtype, message):
    hidden = torch.empty(batch, length, width, dtype=dtype)
    weight = torch.empty(dim, width, dtype=dtype)
    with pytest.raises(ValueError, match=message):
        compressor(hidden, weight, weight, compressor_v2=Mock())
