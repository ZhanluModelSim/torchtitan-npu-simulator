# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Independent CPU oracles for Omni's FSDP vocabulary and short projection layout."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.tensor import Replicate, Shard, distribute_tensor
from torch.nn import functional as F

from torchtitan_npu.models.omni100t.config_registry import Omni100TLoss, _pack_uneven_linears
from torchtitan_npu.models.omni100t.layers import Embed, Linear, Omni100TDsaGeometry


def test_uneven_linear_preserves_projection_and_gradient():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        layer = Linear(64, 3)
        reference = nn.Linear(64, 3, bias=False)
        reference.load_state_dict(layer.state_dict())
        x = torch.randn(5, 64)

    _pack_uneven_linears(layer, 8)
    actual, expected = layer(x), reference(x)
    actual.sum().backward()
    expected.sum().backward()

    assert layer.weight.shape == (192,)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(layer.weight.grad.view(3, 64), reference.weight.grad, atol=0, rtol=0)


def _check_distributed_vocab(rank, init_method, replicas, bf16):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method=init_method, timeout=timedelta(seconds=90))
    try:
        torch.manual_seed(29)
        if replicas == 1:
            mesh = dist.init_device_mesh("cpu", (4,), mesh_dim_names=("fsdp",))
            routing = dist.init_device_mesh("cpu", (2, 2), mesh_dim_names=("efsdp", "ep"))
            axes, placements = (routing["ep"], routing["efsdp"]), [Shard(0)]
        else:
            mesh = dist.init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp_replicate", "fsdp"))
            axes, placements = (mesh["fsdp"],), [Replicate(), Shard(0)]
        shards = 4 // replicas
        # Different batches per replica, repeated IDs, uneven shards and empty destinations.
        tokens = torch.tensor([[1, 34, 64, 1], [17, 34, 0, 63], [1, 18, 20, 17], [52, 53, 52, 53]])
        table = Embed(Omni100TDsaGeometry(), 65, 8)
        dense = table.weight.detach().clone().requires_grad_()
        table.routing_meshes = axes
        table.weight = nn.Parameter(distribute_tensor(table.weight.detach(), mesh, placements))
        actual = table(tokens[rank])
        expected = F.embedding(tokens, dense)
        actual.square().sum().backward()
        expected.square().sum().backward()
        torch.testing.assert_close(actual, expected[rank])
        torch.testing.assert_close(table.weight.grad.to_local(), dense.grad.chunk(shards)[rank % shards])

        head = Linear(8, 65)
        reference = head.weight.detach().clone().requires_grad_()
        head.weight = nn.Parameter(distribute_tensor(head.weight.detach(), mesh, placements))
        head.vocab_reduce_dtype = torch.bfloat16 if bf16 else torch.float32
        head.mm_dtype = torch.bfloat16 if bf16 else None
        loss_fn = Omni100TLoss(Omni100TLoss.Config(mtp_weight=0.25, closed_document=True))
        loss_fn.set_lm_head(head)
        labels = torch.tensor([[64, 34, 17, -100, 0], [1, 2, 3, 4, 0], [52, 35, 51, 16, 0], [2, 25, 48, 12, 0]])
        states = [torch.randn(4, length, 8, requires_grad=True) for length in (5, 3, 2)]
        local = tuple(state[rank : rank + 1].detach().requires_grad_() for state in states)
        valid = (labels[:, :4] != -100).sum()
        loss, _ = loss_fn(local, labels[rank : rank + 1], global_valid_tokens=valid)
        loss.backward()
        per_rank = torch.zeros(4)
        for offset, state in enumerate(states):
            target = labels[:, offset:4]
            hidden = state[:, : target.size(1)]
            logits = F.linear(hidden.bfloat16(), reference.bfloat16()).float() if bf16 else F.linear(hidden, reference)
            terms = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
            per_rank = per_rank + (0.25 if offset else 1.0) * terms.sum(dim=1) / (target != -100).sum()
        per_rank.sum().backward()
        torch.testing.assert_close(loss, per_rank[rank])
        # Per-band BF16 products and distributed summation round differently
        # from one dense CPU BLAS call. Both paths accumulate into FP32.
        tol = {"rtol": 0.02, "atol": 0.0005} if bf16 else {}
        torch.testing.assert_close(head.weight.grad.to_local(), reference.grad.chunk(shards)[rank % shards], **tol)
        for part, state in zip(local, states, strict=True):
            torch.testing.assert_close(part.grad, state.grad[rank : rank + 1], **tol)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(("replicas", "bf16"), [(1, False), (2, False), (2, True)])
def test_row_lookup_and_full_vocabulary_loss_match_dense_across_ranks(tmp_path, replicas, bf16):
    mp.start_processes(
        _check_distributed_vocab, (f"file://{tmp_path}/gloo", replicas, bf16), nprocs=4, start_method="spawn"
    )


def _check_context_shards(rank, init_method, checkpoint):
    from copy import deepcopy

    from torchtitan_simulator.compat.omni100t import document_labels

    from torchtitan_npu.models.omni100t.config_registry import omni100t_dsa_tiny

    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=init_method, timeout=timedelta(seconds=90))
    try:
        torch.manual_seed(81)
        mesh = dist.init_device_mesh("cpu", (2,), mesh_dim_names=("cp",))
        cfg = omni100t_dsa_tiny(num_mtp_layers=2)
        reference = cfg.model_spec.model.build().train()
        actual = deepcopy(reference)
        if checkpoint:
            from types import SimpleNamespace

            from torchtitan.distributed.activation_checkpoint import FullAC

            # This process is dedicated to the CPU oracle.
            torch.utils.checkpoint.DefaultDeviceType.set_device_type("cpu")
            cfg.model_spec.parallelize_fn(
                actual,
                parallel_dims=SimpleNamespace(world_size=1, cp=1),
                training=cfg.training,
                parallelism=cfg.parallelism,
                compile_config=cfg.compile,
                ac_config=FullAC.Config(),
                dump_folder="",
            )
        loss_fn = cfg.loss.build(compile_config=cfg.compile)
        # Split in the middle of a fast-weight chunk. Both MTP heads,
        # n-grams, SWA and DSA all have dependencies across this boundary.
        tokens = torch.randint(0, 1000, (2, 14))
        labels = document_labels(tokens)
        labels[0, 8] = -100
        expected = reference(tokens)
        whole, _ = loss_fn(expected, labels)
        whole.backward()
        x, y, kwargs = actual.build_attention_masks(
            tokens, labels, {"positions": torch.arange(14).expand(2, -1)}, cp_mesh=mesh
        )
        states = actual(x, **kwargs)
        start = rank * 7
        assert len(states) == 3
        for local, full in zip(states, expected, strict=True):
            part = full[:, start : start + 7]
            torch.testing.assert_close(local[:, : part.size(1)], part, rtol=2e-5, atol=2e-6)
        loss, _ = loss_fn(states, y, global_valid_tokens=(labels != -100).sum())
        loss.backward()
        total = loss.detach().clone()
        dist.all_reduce(total)
        torch.testing.assert_close(total, whole, rtol=2e-5, atol=2e-6)
        for a, b in zip(actual.model.layers, reference.model.layers, strict=True):
            if hasattr(b.ffn, "route_tau"):
                torch.testing.assert_close(a.ffn.route_bias, b.ffn.route_bias)
                torch.testing.assert_close(a.ffn.route_tau, b.ffn.route_tau)
        expected_params = dict(reference.named_parameters())
        from torchtitan_simulator.compat.checkpoint import logical_named_parameters

        for name, p in logical_named_parameters(actual):
            grad = torch.zeros_like(p) if p.grad is None else p.grad.contiguous()
            dist.all_reduce(grad)
            ref = expected_params[name].grad
            torch.testing.assert_close(
                grad, torch.zeros_like(p) if ref is None else ref, rtol=2e-4, atol=2e-6, msg=name
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("checkpoint", [False, True])
def test_context_shards_match_unsplit_training_step(tmp_path, checkpoint):
    mp.start_processes(_check_context_shards, (f"file://{tmp_path}/cp", checkpoint), nprocs=2, start_method="spawn")
