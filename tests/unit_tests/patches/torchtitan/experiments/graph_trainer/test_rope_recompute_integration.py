# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise the partial RoPE wrapper and the forward mutation backport.

The full-policy test traces the functional RoPE op and runs the native
GraphTrainer memory policy and rematerialization passes. The backport tests
decompose the same op during tracing to expose its legacy clone/mutation form.
All cases use CPU emulations of the CANN kernels and supply backward metadata
for the fixed joint-graph fixture.
"""

import inspect
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.functional_tensor import dispatch_functionalize
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils.checkpoint import CheckpointPolicy
from torchtitan.experiments.graph_trainer.memory_policy import tag_with_memory_policy_pass
from torchtitan.experiments.graph_trainer.selective_activation_remat import (
    selective_activation_remat_pass,
)

from tests.unit_tests.rope_test_utils import (
    KERNEL_CALLS,
    register_cpu_kernels,
    reset_kernel_counts,
    split_workaround_reference,
)
from torchtitan_npu.override.common.rope import AscPartialComplexRoPE
from torchtitan_npu.patches.torchtitan.experiments.graph_trainer.functionalize_recompute_mutations import (
    functionalize_recompute_mutations_pass,
)

# The pass passes propagate_input_mutations=True, a keyword newer than the
# repo's pinned torch (2.14.0.dev20260719); check environments resolve such
# builds, where the pass-driven cases below cannot run.
_PROPAGATES_INPUT_MUTATIONS = "propagate_input_mutations" in inspect.signature(dispatch_functionalize).parameters

SPLIT, ROTARY_DIM = 4, 4
POSITIONS = torch.arange(1, 4)
# Fixed, unequal channel weights so a dropped rotation visibly shifts the
# gradient instead of cancelling out.
WEIGHT = torch.arange(1.0, SPLIT + ROTARY_DIM + 1.0)


def _build_joint(inverse):
    fused = AscPartialComplexRoPE(AscPartialComplexRoPE.Config(dim=ROTARY_DIM, max_context_length=16, split=SPLIT))

    def joint(x):
        y = fused(x, positions=POSITIONS, inverse=inverse)
        loss = (y * WEIGHT).square().sum()
        (grad,) = torch.autograd.grad(loss, x)
        return loss, grad

    return joint


def _trace_joint(inverse, *, expose_mutation=False):
    from torchtitan_npu.ops.ascendc.inplace_partial_rotary_mul import _partial_rotary_mul_impl

    generator = torch.Generator().manual_seed(2026)
    x = torch.randn(3, 2, SPLIT + ROTARY_DIM, generator=generator, requires_grad=True)
    op = torch.ops.torchtitan_npu.ascendc_partial_rotary_mul.default
    decompositions = {op: _partial_rotary_mul_impl} if expose_mutation else None
    gm = make_fx(_build_joint(inverse), decomposition_table=decompositions)(x)

    # The sole loss reduction separates the forward and backward in this fixture.
    in_backward = False
    for node in gm.graph.nodes:
        node.meta.setdefault("custom", {})["module_fqn"] = "layers.0.attention.rope"
        if in_backward and node.op != "output":
            node.meta["autograd_backward"] = True
        if node.target == torch.ops.aten.sum.default:
            in_backward = True
    return gm, x


def _trace_and_tag(inverse):
    gm, x = _trace_joint(inverse, expose_mutation=True)
    for node in gm.graph.nodes:
        if node.op == "call_function" and not node.meta.get("autograd_backward"):
            node.meta["recompute"] = CheckpointPolicy.MUST_RECOMPUTE
    return gm, x


def _reference_loss_and_grad(x, inverse):
    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = split_workaround_reference(x_ref, SPLIT, ROTARY_DIM, POSITIONS, inverse=inverse)
    loss_ref = (y_ref * WEIGHT).square().sum()
    (grad_ref,) = torch.autograd.grad(loss_ref, x_ref)
    return loss_ref, grad_ref


@pytest.mark.parametrize("inverse", [False, True])
def test_partial_rope_recomputes_under_full_memory_policy(inverse):
    register_cpu_kernels()
    gm, x = _trace_joint(inverse)
    x_snapshot = x.detach().clone()
    expected = gm(x)
    op = torch.ops.torchtitan_npu.ascendc_partial_rotary_mul.default
    (rope_node,) = [node for node in gm.graph.nodes if node.target == op]

    config = SimpleNamespace(compile=SimpleNamespace(memory_policy="full", full_recompute_save_ops=""))
    gm = tag_with_memory_policy_pass(gm, config=config)
    assert rope_node.meta["recompute"] == CheckpointPolicy.MUST_RECOMPUTE

    gm = selective_activation_remat_pass(functionalize_recompute_mutations_pass(gm, (x,)))
    gm.graph.lint()
    assert len([node for node in gm.graph.nodes if node.target == op]) == 2

    reset_kernel_counts()
    actual = gm(x)
    assert KERNEL_CALLS == {"forward": 2, "backward": 1}
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, _reference_loss_and_grad(x, inverse), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(x.detach(), x_snapshot, rtol=0, atol=0)


def _mutator_nodes(gm, backward):
    return [
        n
        for n in gm.graph.nodes
        if "inplace_partial_rotary_mul" in str(n.target) and bool(n.meta.get("autograd_backward")) == backward
    ]


@pytest.mark.skipif(
    not _PROPAGATES_INPUT_MUTATIONS,
    reason=(
        "installed torch predates dispatch_functionalize(propagate_input_mutations=...); "
        "the functionalization backport requires it (see its module docstring)"
    ),
)
@pytest.mark.parametrize("inverse", [False, True])
def test_partial_rope_joint_graph_recompute_matches_reference(inverse):
    register_cpu_kernels()
    gm, x = _trace_and_tag(inverse)

    # The traced graph really carries the wrapper's shape: a forward clone
    # plus one forward and one backward mutator call.
    clones = [n for n in gm.graph.nodes if n.target == torch.ops.aten.clone.default]
    assert clones, "no forward clone in the traced graph"
    assert _mutator_nodes(gm, backward=False), "no forward mutator in the traced graph"
    assert _mutator_nodes(gm, backward=True), "no backward mutator in the traced graph"

    reset_kernel_counts()
    expected = gm(x)
    base_calls = dict(KERNEL_CALLS)
    x_snapshot = x.detach().clone()

    fixed = selective_activation_remat_pass(functionalize_recompute_mutations_pass(gm, (x,)))
    fixed.graph.lint()
    assert any("recomputed" in n.name and "auto_functionalized" in str(n.target) for n in fixed.graph.nodes), (
        "the mutation was not recomputed through auto_functionalized_v2"
    )

    reset_kernel_counts()
    actual = fixed(x)
    torch.testing.assert_close(actual[0], expected[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual[1], expected[1], rtol=1e-5, atol=1e-6)

    torch.testing.assert_close(actual, _reference_loss_and_grad(x, inverse), rtol=1e-5, atol=1e-6)

    # The forward rotation really runs twice (original + recompute) and the
    # backward exactly once (no double replay).
    assert KERNEL_CALLS["forward"] == base_calls["forward"] + 1
    assert KERNEL_CALLS["backward"] == base_calls["backward"]
    assert torch.equal(x.detach(), x_snapshot), "the caller's input was polluted"


def test_native_sar_without_functionalization_mismatches():
    """Negative control: the fixture reproduces the historical bug.

    The native SAR alone replays the clone but drops the users-less forward
    mutator, so the backward reads an unrotated clone and the gradient is
    wrong.  Remove this test together with the local
    functionalize_recompute_mutations backport once the pinned TorchTitan
    ships an equivalent pass (the mismatch then disappears by design).
    """
    register_cpu_kernels()
    gm, x = _trace_and_tag(inverse=False)
    expected = gm(x)

    buggy = selective_activation_remat_pass(gm)
    buggy.graph.lint()
    actual = buggy(x)

    with pytest.raises(AssertionError):
        torch.testing.assert_close(actual[1], expected[1], rtol=1e-5, atol=1e-6)
