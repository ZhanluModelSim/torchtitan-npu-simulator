# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise local compilation on CPU without building the full FP8 model."""

import copy
import math

import pytest
import torch
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.distributed.local_compile import apply_local_compile
from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss

from torchtitan_npu.models.common.cross_entropy import FusionLimitedCrossEntropyLoss
from torchtitan_npu.models.common.moe import _weight_before_w2
from torchtitan_npu.models.deepseek_v4.indexer_loss import scale_fused_teacher
from torchtitan_npu.models.deepseek_v4_1 import build_model_config
from torchtitan_npu.models.deepseek_v4_1.model import _final_collapse
from torchtitan_npu_recipes.tests.models.deepseek_v4_1 import (
    deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_local_compile,
)

pytestmark = pytest.mark.cpu


@pytest.fixture
def cpu_compile(monkeypatch):
    compile_fn = torch.compile
    calls = []

    def capture(fn, *, fullgraph, options=None, **kwargs):
        assert fullgraph
        compiled = compile_fn(fn, backend="aot_eager", fullgraph=True, **kwargs)

        def invoke(*args, **kw):
            calls.append(options)
            return compiled(*args, **kw)

        return invoke

    monkeypatch.setattr(torch, "compile", capture)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        try:
            yield calls
        finally:
            apply_local_compile([])


@pytest.mark.parametrize(
    "regions", [[], ["loss"], ["fusion_limited_cross_entropy"], ["loss", "fusion_limited_cross_entropy"]]
)
def test_cross_entropy_regions_are_independent(cpu_compile, regions):
    apply_local_compile(regions)
    logits = torch.randn(3, 8, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.tensor([1, -100, 4])
    expected = torch.nn.functional.cross_entropy(logits.float(), labels)
    for region, loss, options in (
        ("loss", CrossEntropyLoss.Config().build(), None),
        ("fusion_limited_cross_entropy", FusionLimitedCrossEntropyLoss.Config().build(), {"max_fusion_size": 1}),
    ):
        cpu_compile.clear()
        actual, _ = loss(logits, labels, torch.tensor(2))
        assert cpu_compile == ([options] if region in regions else [])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, logits), torch.autograd.grad(expected, logits, retain_graph=True)
        )


def test_local_recipe_runs_qkv_weighting_and_collapse(cpu_compile):
    config = deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_local_compile()
    assert config.model.block_compile is None
    assert isinstance(config.activation_remat, FullActivationRematConfig)
    assert not config.training.enable_activation_offload
    assert isinstance(config.loss.loss_fn, FusionLimitedCrossEntropyLoss.Config)
    assert set(config.model.local_compile_regions) == {
        "deepseek_v41_engram",
        "deepseek_v41_qkv_projection",
        "deepseek_v41_output_projection",
        "sparse_indexer_aux_kl",
        "moe_pre_w2_weighting",
        "deepseek_v41_final_collapse",
        "fusion_limited_cross_entropy",
    }
    attention = build_model_config("deepseek_v4_1_debugmodel").layers[0].attention.build()
    attention.init_states(buffer_device=torch.device("cpu"))
    x = torch.randn(3, attention.wq_a.weight.shape[1], requires_grad=True)
    hidden = torch.randn(3, 8, dtype=torch.bfloat16, requires_grad=True)
    scores = torch.randn(3, requires_grad=True)
    residual = torch.randn(3, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    mix = torch.randn(3, 4, requires_grad=True)
    positions = torch.tensor([2, 0, 1])
    qr = attention.q_norm(attention.wq_a(x))
    q = attention.wq_b(qr).view(3, -1, attention.head_dim)
    swa_k = attention.kv_norm(attention.wkv(x))
    expected = (
        qr,
        attention.rope(q, positions=positions),
        attention.rope(swa_k.unsqueeze(1), positions=positions).squeeze(1),
        (hidden.float() * scores[:, None]).bfloat16(),
        (residual.float() * mix[:, :, None]).sum(1).bfloat16(),
    )
    apply_local_compile(config.model.local_compile_regions)
    actual = (*attention._project_qkv(x, positions), _weight_before_w2(hidden, scores), _final_collapse(residual, mix))
    assert cpu_compile == [None, None, None]
    torch.testing.assert_close(actual, expected)
    inputs = (x, hidden, scores, residual, mix, attention.wq_a.weight, attention.wq_b.weight, attention.wkv.weight)
    grads = tuple(torch.randn_like(y) for y in expected)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, grads), torch.autograd.grad(expected, inputs, grads))


def test_compiled_engram_matches_eager_sparse_and_dense_gradients(cpu_compile):
    engram = build_model_config("deepseek_v4_1_debugmodel").layers[1].engram.build()
    engram.init_states(buffer_device=torch.device("cpu"))
    reference = copy.deepcopy(engram)
    tokens = torch.tensor([1, 3, 1, 3, 6, 1])
    positions = torch.arange(len(tokens))
    hidden = torch.randn(len(tokens), 4, engram.gate.hidden_size, requires_grad=True)
    expected = reference(hidden, tokens, positions)
    apply_local_compile(["deepseek_v41_engram"])
    actual = engram(hidden, tokens, positions)
    assert cpu_compile == [{"max_fusion_size": 1, "realize_opcount_threshold": 1, "realize_reads_threshold": 1}]
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    expected.backward(grad)
    actual.backward(grad)
    for parameter, ref in zip(engram.gate.parameters(), reference.gate.parameters(), strict=True):
        torch.testing.assert_close(parameter.grad, ref.grad)
    torch.testing.assert_close(
        engram.table.pending_sparse_grad().to_dense(), reference.table.pending_sparse_grad().to_dense()
    )


def test_compiled_indexer_kl_masks_and_accumulates(cpu_compile):
    apply_local_compile(["sparse_indexer_aux_kl"])
    aux = SparseIndexerLoss.Config(
        softmax_scale=0.5, num_heads=2, compress_ratio=4, coeff=0.25, mass_weighted=True, reduce_mesh="loss"
    ).build()
    teacher = torch.tensor([[2.0, 0.0], [1.0, 3.0], [1.0, 1.0]])
    scores = torch.zeros_like(teacher, requires_grad=True)
    indices = torch.tensor([[0, 1], [0, -1], [0, 1]])
    for step in (1, 2):
        scaled = scale_fused_teacher(
            aux,
            teacher,
            scores,
            indices,
            denominator=torch.tensor(2),
            padding_mask_T=torch.tensor([False, False, True]),
        )
        assert not scaled.requires_grad
        torch.testing.assert_close(scaled, torch.tensor([[0.25, 0.0], [0.125, 0.0], [0.0, 0.0]]))
        torch.testing.assert_close(aux.instance_acc, torch.tensor(step * math.log(2.0)))
    assert cpu_compile == [{"max_fusion_size": 1}] * 2


def test_local_projections_leave_window_attention_and_wo_b_eager(cpu_compile):
    spec = build_model_config("deepseek_v4_1_debugmodel").layers[0].attention
    attention = spec.build()
    attention.init_states(buffer_device=torch.device("cpu"))
    positions = torch.tensor([0, 1, 2, 0, 1, 2, 3, 4])
    metadata = spec.inner_attention.build_attention_metadata(positions)
    x = torch.randn(positions.numel(), attention.wq_a.weight.shape[1], requires_grad=True)
    expected = attention(x, positions, metadata)[0]

    def check_eager(module, args):
        assert not torch.compiler.is_compiling()

    apply_local_compile(["deepseek_v41_qkv_projection", "deepseek_v41_output_projection"])
    with (
        attention.inner_attention.register_forward_pre_hook(check_eager),
        attention.wo_b.register_forward_pre_hook(check_eager),
    ):
        actual = attention(x, positions, metadata)[0]
    assert cpu_compile == [None, None]
    torch.testing.assert_close(actual, expected)
    inputs = (x, attention.wo_a.weight, attention.wo_b.weight)
    grad = torch.randn_like(expected)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad))
