# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Focused CPU autograd contracts for ``torchtitan_npu::npu_moe_token_unpermute``."""

from types import SimpleNamespace

import pytest
import torch

from torchtitan_npu.ops.ascendc import moe_token_unpermute


def _ref_unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor | None,
) -> torch.Tensor:
    restored = permuted_tokens.index_select(0, sorted_indices.to(torch.long))
    if probs is None:
        return restored
    num_tokens, top_k = probs.shape
    return (restored.view(num_tokens, top_k, -1) * probs.unsqueeze(-1)).sum(dim=1)


def _ref_unpermute_grad(
    permuted_tokens: torch.Tensor,
    grad_output: torch.Tensor,
    sorted_indices: torch.Tensor,
    *,
    probs: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    idx = sorted_indices.to(torch.long)
    num_rows, hidden_dim = permuted_tokens.shape
    if probs is None:
        grad_tokens = torch.zeros_like(grad_output)
        grad_tokens.scatter_add_(0, idx.unsqueeze(-1).expand(-1, hidden_dim), grad_output)
        return grad_tokens, None

    num_tokens, top_k = probs.shape
    restored = permuted_tokens.index_select(0, idx).view(num_tokens, top_k, hidden_dim)
    grad_probs = (restored * grad_output.unsqueeze(1)).sum(dim=-1)
    grad_restored = (grad_output.unsqueeze(1) * probs.unsqueeze(-1)).reshape(num_tokens * top_k, hidden_dim)
    grad_tokens = torch.zeros((num_rows, hidden_dim), dtype=grad_output.dtype, device=grad_output.device)
    grad_tokens.scatter_add_(0, idx.unsqueeze(-1).expand(-1, hidden_dim), grad_restored)
    return grad_tokens, grad_probs


@pytest.fixture
def cpu_unpermute_kernels(monkeypatch):
    monkeypatch.setattr(moe_token_unpermute.torch_npu, "npu_moe_token_unpermute", _ref_unpermute)
    monkeypatch.setattr(moe_token_unpermute.torch_npu, "npu_moe_token_unpermute_grad", _ref_unpermute_grad)


@pytest.mark.parametrize(
    ("mode", "expected_saved_shapes"),
    [
        pytest.param("trainable_probs", [(6, 4), (6,), (3, 2)], id="trainable_probs"),
        pytest.param("frozen_probs", [(6,), (3, 2)], id="frozen_probs"),
        pytest.param("unweighted", [(6,)], id="unweighted"),
    ],
)
def test_unpermute_saved_tensors_hooks_and_grad_contract(cpu_unpermute_kernels, mode, expected_saved_shapes):
    del cpu_unpermute_kernels
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randn((6, 4), dtype=torch.float64, generator=generator, requires_grad=True)
    sorted_indices = torch.tensor([2, 0, 5, 1, 4, 3], dtype=torch.int32)
    probs = (
        None
        if mode == "unweighted"
        else torch.randn((3, 2), dtype=torch.float64, generator=generator, requires_grad=(mode == "trainable_probs"))
    )

    packed_shapes: list[tuple[int, ...]] = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda tensor: (packed_shapes.append(tuple(tensor.shape)), tensor)[1],
        lambda tensor: tensor,
    ):
        actual = moe_token_unpermute.npu_moe_token_unpermute(tokens, sorted_indices, probs)
    grad_out = torch.randn(actual.shape, dtype=actual.dtype, generator=generator)
    actual.backward(grad_out)

    ref_tokens = tokens.detach().clone().requires_grad_(True)
    ref_probs = None if probs is None else probs.detach().clone().requires_grad_(probs.requires_grad)
    expected = _ref_unpermute(ref_tokens, sorted_indices, ref_probs)
    expected.backward(grad_out)

    assert packed_shapes == expected_saved_shapes
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(tokens.grad, ref_tokens.grad)
    if mode == "trainable_probs":
        torch.testing.assert_close(probs.grad, ref_probs.grad)
    elif mode == "frozen_probs":
        assert probs.grad is None
        ctx = SimpleNamespace(has_probs=True, probs_requires_grad=False, saved_tensors=(sorted_indices, probs))
        _, grad_indices, grad_probs = moe_token_unpermute._npu_moe_token_unpermute_backward(ctx, grad_out)
        assert grad_indices is None and grad_probs is None


@pytest.mark.parametrize("probs_requires_grad", [False, True], ids=["frozen_probs", "trainable_probs"])
def test_unpermute_inplace_mutation_of_probs_raises(cpu_unpermute_kernels, probs_requires_grad):
    del cpu_unpermute_kernels
    generator = torch.Generator().manual_seed(1)
    tokens = torch.randn((6, 4), dtype=torch.float32, generator=generator, requires_grad=True)
    probs = torch.randn((3, 2), dtype=torch.float32, generator=generator, requires_grad=probs_requires_grad)
    sorted_indices = torch.tensor([2, 0, 5, 1, 4, 3], dtype=torch.int32)

    output = moe_token_unpermute.npu_moe_token_unpermute(tokens, sorted_indices, probs)
    with torch.no_grad():
        probs.mul_(0.0)

    with pytest.raises(RuntimeError, match="inplace operation"):
        output.sum().backward()


@pytest.mark.parametrize(
    "mode",
    ["trainable_probs", "frozen_probs", "unweighted"],
    ids=["trainable_probs", "frozen_probs", "unweighted"],
)
def test_unpermute_opcheck_and_compile(cpu_unpermute_kernels, mode):
    del cpu_unpermute_kernels
    generator = torch.Generator().manual_seed(2)
    tokens = torch.randn((6, 4), dtype=torch.float64, generator=generator, requires_grad=True)
    sorted_indices = torch.tensor([5, 2, 0, 4, 1, 3], dtype=torch.int32)
    probs = (
        None
        if mode == "unweighted"
        else torch.randn((3, 2), dtype=torch.float64, generator=generator, requires_grad=(mode == "trainable_probs"))
    )

    torch.library.opcheck(torch.ops.torchtitan_npu.npu_moe_token_unpermute.default, (tokens, sorted_indices, probs))

    compiled_fn = torch.compile(moe_token_unpermute.npu_moe_token_unpermute, backend="aot_eager", fullgraph=True)
    t_eager, t_comp = tokens.detach().clone().requires_grad_(True), tokens.detach().clone().requires_grad_(True)
    p_eager = None if probs is None else probs.detach().clone().requires_grad_(probs.requires_grad)
    p_comp = None if probs is None else probs.detach().clone().requires_grad_(probs.requires_grad)

    out_eager = moe_token_unpermute.npu_moe_token_unpermute(t_eager, sorted_indices, p_eager)
    out_comp = compiled_fn(t_comp, sorted_indices, p_comp)
    grad_out = torch.randn(out_eager.shape, dtype=out_eager.dtype, generator=generator)
    out_eager.backward(grad_out)
    out_comp.backward(grad_out)

    assert torch.equal(out_comp, out_eager)
    assert torch.equal(t_comp.grad, t_eager.grad)
    if probs is not None and probs.requires_grad:
        assert torch.equal(p_comp.grad, p_eager.grad)
