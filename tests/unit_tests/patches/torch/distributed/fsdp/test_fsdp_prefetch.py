# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU contract tests for ``suppress_fsdp_forward_prefetch``."""

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from torchtitan_npu.extensions.torchtitan.distributed.fsdp import (
    _backward_prefetch_targets,
    _forward_prefetch_targets,
)
from torchtitan_npu.patches.torch.distributed.fsdp import suppress_fsdp_forward_prefetch


class _TwoStageModule(nn.Module):
    def __init__(self, vocab_size: int = 16, dim: int = 8) -> None:
        super().__init__()
        self.tok_embeddings = nn.Embedding(vocab_size, dim)
        self.block = nn.Linear(dim, dim, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.block(self.tok_embeddings(tokens))


@pytest.fixture(scope="module")
def _cpu_mesh(tmp_path_factory):
    """A single-rank CPU gloo mesh for real ``fully_shard`` calls."""
    owns_process_group = not dist.is_initialized()
    if owns_process_group:
        store = (tmp_path_factory.mktemp("fsdp-prefetch") / "store").as_uri()
        dist.init_process_group("gloo", init_method=store, rank=0, world_size=1)
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        if owns_process_group:
            dist.destroy_process_group()


def _has_pending_all_gather(module: nn.Module) -> bool:
    groups = module._get_fsdp_state()._fsdp_param_groups  # pyrefly: ignore [missing-attribute]
    return any(group._all_gather_result is not None for group in groups)


def test_suppress_fsdp_forward_prefetch_skips_target_unshard_and_restores(_cpu_mesh):
    model = _TwoStageModule()
    fully_shard(model.tok_embeddings, mesh=_cpu_mesh, reshard_after_forward=True)
    fully_shard(model.block, mesh=_cpu_mesh, reshard_after_forward=True)
    fully_shard(model, mesh=_cpu_mesh)
    model.tok_embeddings.set_modules_to_forward_prefetch([model.block])

    tokens = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        # Run through the root module first so FSDP lazy-initializes the shared comm context.
        _ = model(tokens)
        assert not _has_pending_all_gather(model.block)

        # Normal entry triggers explicit forward prefetch on ``model.block``.
        hidden = model.tok_embeddings(tokens)
        assert _has_pending_all_gather(model.block)
        _ = model.block(hidden)
        assert not _has_pending_all_gather(model.block)

        # Suppressed reuse skips prefetching ``model.block`` and restores targets on exit.
        with suppress_fsdp_forward_prefetch(model.tok_embeddings):
            _ = model.tok_embeddings(tokens)
        assert not _has_pending_all_gather(model.block)

        expected_targets = [model.block._get_fsdp_state()]
        assert model.tok_embeddings._get_fsdp_state()._states_to_forward_prefetch == expected_targets

        # Next normal call prefetches ``model.block`` again.
        hidden = model.tok_embeddings(tokens)
        assert _has_pending_all_gather(model.block)
        _ = model.block(hidden)

    model.reset_iter_state()


def test_suppress_fsdp_forward_prefetch_restores_targets_on_exception(_cpu_mesh):
    model = _TwoStageModule()
    fully_shard(model.tok_embeddings, mesh=_cpu_mesh, reshard_after_forward=True)
    fully_shard(model.block, mesh=_cpu_mesh, reshard_after_forward=True)
    fully_shard(model, mesh=_cpu_mesh)
    model.tok_embeddings.set_modules_to_forward_prefetch([model.block])
    expected_targets = [model.block._get_fsdp_state()]

    with pytest.raises(RuntimeError, match="boom"), suppress_fsdp_forward_prefetch(model.tok_embeddings):
        assert model.tok_embeddings._get_fsdp_state()._states_to_forward_prefetch == []
        raise RuntimeError("boom")

    assert model.tok_embeddings._get_fsdp_state()._states_to_forward_prefetch == expected_targets


def test_suppress_fsdp_forward_prefetch_is_noop_for_plain_module():
    emb = nn.Embedding(16, 8)
    tokens = torch.tensor([[0, 3, 7]])

    with suppress_fsdp_forward_prefetch(emb):
        actual = emb(tokens)

    torch.testing.assert_close(actual, emb(tokens), rtol=0, atol=0)


def test_forward_prefetch_targets_includes_nested_router(_cpu_mesh):
    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moe = nn.Module()
            self.moe.router = nn.Linear(8, 3, bias=False)

    block = _Block()
    fully_shard(block.moe.router, mesh=_cpu_mesh, reshard_after_forward=True)
    assert _forward_prefetch_targets(block) == [block, block.moe.router]
    assert _backward_prefetch_targets(block) == [block, block.moe.router]

    plain = nn.Linear(8, 8, bias=False)
    assert _forward_prefetch_targets(plain) == [plain]


def test_prefetch_targets_unwrap_checkpoint_wrapper(_cpu_mesh):
    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moe = nn.Module()
            self.moe.router = nn.Linear(8, 8, bias=False)

    block = _Block()
    fully_shard(block.moe.router, mesh=_cpu_mesh, reshard_after_forward=True)
    wrapper = nn.Module()
    wrapper._checkpoint_wrapped_module = block
    assert _forward_prefetch_targets(wrapper) == [wrapper, block.moe.router]
    assert _backward_prefetch_targets(wrapper) == [wrapper, block.moe.router]
