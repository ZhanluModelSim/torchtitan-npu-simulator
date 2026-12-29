# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU full-graph compilation of fused partial RoPE.

The wrapper exposes a functional custom op to AOTAutograd and keeps the
forward clone and native write inside that op. ``register_cpu_kernels``
provides CPU implementations of the native forward and backward schemas.
AOTAutograd tests compare forward results and input gradients with the
split-workaround reference. The Inductor post-grad tests cover when the
compiler can reuse the input buffer.
"""

import pytest
import torch
from torch._inductor.fx_passes.post_grad import post_grad_passes
from torch._inductor.ir import FallbackKernel
from torch.fx.experimental.proxy_tensor import make_fx

from tests.unit_tests.rope_test_utils import (
    register_cpu_kernels,
    split_workaround_reference,
)
from torchtitan_npu.override.common.rope import AscPartialComplexRoPE

SPLIT, ROTARY_DIM = 4, 4
# Positions are non-zero so a lost rotation cannot hide behind identity.
# Flat per-token positions, as the folded-token attention hands them over.
POSITIONS = torch.arange(1, 4)


def _fresh_pair():
    torch.manual_seed(1234)
    x = torch.randn(3, 2, SPLIT + ROTARY_DIM, dtype=torch.float32, requires_grad=True)
    return x, x.detach().clone().requires_grad_(True)


@pytest.mark.parametrize("inverse", [False, True])
def test_partial_rope_aot_eager_matches_reference(inverse):
    register_cpu_kernels()
    fused = AscPartialComplexRoPE(AscPartialComplexRoPE.Config(dim=ROTARY_DIM, max_context_length=16, split=SPLIT))
    compiled = torch.compile(
        lambda q: fused(q, positions=POSITIONS, inverse=inverse),
        backend="aot_eager",
        fullgraph=True,
    )

    x_compiled, x_ref = _fresh_pair()
    snap_compiled, snap_ref = x_compiled.detach().clone(), x_ref.detach().clone()

    out_compiled = compiled(x_compiled)
    out_ref = split_workaround_reference(x_ref, SPLIT, ROTARY_DIM, POSITIONS, inverse=inverse)
    torch.testing.assert_close(out_compiled, out_ref, rtol=1e-5, atol=1e-6)
    # The untouched prefix channels ride along in the clone.
    assert torch.equal(out_compiled[..., :SPLIT], snap_compiled[..., :SPLIT])

    grad_out = torch.randn_like(out_compiled)
    grad_compiled = torch.autograd.grad(out_compiled, x_compiled, grad_out)[0]
    grad_ref = torch.autograd.grad(out_ref, x_ref, grad_out)[0]
    torch.testing.assert_close(grad_compiled, grad_ref, rtol=1e-5, atol=1e-6)

    # The caller's tensors are never mutated by the fused path.
    assert torch.equal(x_compiled.detach(), snap_compiled)
    assert torch.equal(x_ref.detach(), snap_ref)


@pytest.mark.parametrize("inverse", [False, True])
def test_partial_rope_compile_preserves_saved_activation(inverse):
    """A producer whose backward saves its output feeds the fused module
    through a view — the recomputed/replayed forward must see the same
    activation the eager pass saw."""
    register_cpu_kernels()
    fused = AscPartialComplexRoPE(AscPartialComplexRoPE.Config(dim=ROTARY_DIM, max_context_length=16, split=SPLIT))
    weight = torch.randn(3, 2, SPLIT + ROTARY_DIM)

    def model(x):
        y = x.exp()
        rotated = fused(y.view_as(y), positions=POSITIONS, inverse=inverse)
        return (rotated * weight).square().sum() / 2

    compiled_model = torch.compile(model, backend="aot_eager", fullgraph=True)

    torch.manual_seed(4321)
    x = torch.randn(3, 2, SPLIT + ROTARY_DIM, dtype=torch.float32, requires_grad=True)

    loss = compiled_model(x)
    grad = torch.autograd.grad(loss, x)[0]

    # Eager reference on a value-equal copy: apply the workaround rotation to
    # the same exp() activation and the same weighted loss.
    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = x_ref.exp()
    rotated_ref = split_workaround_reference(y_ref, SPLIT, ROTARY_DIM, POSITIONS, inverse=inverse)
    loss_ref = (rotated_ref * weight).square().sum() / 2
    grad_ref = torch.autograd.grad(loss_ref, x_ref)[0]

    torch.testing.assert_close(loss, loss_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(grad, grad_ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("input_kind", "reinplaced"),
    [
        ("dead", True),
        ("live", False),
        ("live_alias", False),
        ("noncontiguous", False),
        ("graph_input", False),
    ],
)
def test_partial_rope_inductor_reuses_only_dead_contiguous_buffers(input_kind, reinplaced):
    register_cpu_kernels()
    fused = AscPartialComplexRoPE(AscPartialComplexRoPE.Config(dim=ROTARY_DIM, max_context_length=16, split=SPLIT))
    original, _ = _fresh_pair()
    original = original.detach()
    input_tensor = original.transpose(1, 2).contiguous() if input_kind == "noncontiguous" else original
    snapshot = input_tensor.clone()

    def rotate(x):
        source = x if input_kind == "graph_input" else x + 1
        if input_kind == "noncontiguous":
            source = source.transpose(1, 2)
        result = fused(source, positions=POSITIONS, inverse=False)
        if input_kind == "live":
            return result, source
        if input_kind == "live_alias":
            return result, source.view(-1)
        return result

    gm = make_fx(rotate, tracing_mode="fake", _allow_non_fake_inputs=True)(input_tensor)
    post_grad_passes(gm, is_inference=False)
    functional = torch.ops.torchtitan_npu.ascendc_partial_rotary_mul.default
    inplace = torch.ops.torchtitan_npu.ascendc_partial_rotary_mul_.default
    assert [node.target for node in gm.graph.nodes if node.target in (functional, inplace)] == [
        inplace if reinplaced else functional
    ]
    if reinplaced:
        kernel = object.__new__(FallbackKernel)
        kernel.op_overload = inplace
        kernel.alias_names = ["kv"]
        assert kernel.get_inputs_that_alias_output() == ["kv"]

    source = original if input_kind == "graph_input" else original + 1
    result = split_workaround_reference(source, SPLIT, ROTARY_DIM, POSITIONS)
    expected = {"live": (result, source), "live_alias": (result, source.view(-1))}.get(input_kind, result)
    torch.testing.assert_close(gm(input_tensor), expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(input_tensor, snapshot, rtol=0, atol=0)
