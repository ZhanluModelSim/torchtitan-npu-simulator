# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Protect the Qwen packed-label loss at the Trainer and context parallel boundary."""

import copy
import math
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from functools import partial
from itertools import chain
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torchtitan import config as titan_config
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.config import CompileConfig
from torchtitan.distributed import parallel_dims as mesh_api
from torchtitan.trainer import Trainer

from torchtitan_npu.models.qwen3_5 import model_registry
from torchtitan_npu.models.qwen3_5.config_registry import qwen35_27b_long_text_sft
from torchtitan_npu.override.qwen3_5 import parallelize
from torchtitan_npu.patches.torchtitan.models.common.aux_loss import AuxLoss

pytestmark = pytest.mark.cpu

_WIDTH = 8
_VOCAB = 32
_POSITIONS = (
    ((0, 1, 2, 3, 4, 0, 1, 2), (0, 1, 2, 0, 1, 2, 3, 4)),
    ((0, 1, 0, 1, 2, 3, 4, 5), (0, 1, 2, 3, 4, 5, 0, 1)),
)
# Each step has two different DP rows of two gradient accumulation batches.
# On step 1 the first CP shard gets no labels in the first DP row, and the
# other DP row has more labels. On step 2 the global normalizer changes.
_SUPERVISION = (
    (((4, 6), (1, 3, 7)), ((1, 2, 4, 5, 6), (1, 2, 3, 7))),
    (((0, 2, 5), (4, 5, 6, 7)), ((0, 3, 4, 5), (0, 1, 4, 5, 7))),
)


def _batches(step, batch_rank):
    for microbatch, (positions, supervised) in enumerate(
        zip(_POSITIONS[batch_rank], _SUPERVISION[step][batch_rank], strict=True)
    ):
        tokens = (torch.arange(_WIDTH).reshape(1, -1) + batch_rank * 11 + microbatch * 7 + step * 3) % _VOCAB
        labels = torch.full_like(tokens, IGNORE_INDEX)
        labels[:, list(supervised)] = (tokens[:, list(supervised)] + 3) % _VOCAB
        yield {"input": tokens, "positions": torch.tensor([positions])}, labels


def _hidden(embedding, tokens, positions):
    # Position-dependent activations expose a silent token/position skew.
    return embedding(tokens) + positions.unsqueeze(-1) / 16


def _cpu_sgd(parameters):
    # torch_npu can probe hardware during default foreach selection even
    # when the optimizer only owns CPU tensors.
    return torch.optim.SGD(parameters, lr=0.1, foreach=False, fused=False)


def _reference_update(embedding, head, optimizer, step):
    optimizer.zero_grad(set_to_none=True)
    batches = list(chain.from_iterable(_batches(step, rank) for rank in range(2)))
    targets = torch.cat([labels.flatten() for _, labels in batches])
    count = int((targets != IGNORE_INDEX).sum())
    logits = [head(_hidden(embedding, batch["input"], batch["positions"])).flatten(0, 1) for batch, _ in batches]
    loss = F.cross_entropy(torch.cat(logits), targets, ignore_index=IGNORE_INDEX, reduction="sum") / count
    loss.backward()
    gradients = [parameter.grad.detach().clone() for parameter in (*embedding.parameters(), *head.parameters())]
    optimizer.step()
    return loss.detach(), count, gradients


def _create_recipe(dims, chunks):
    config = qwen35_27b_long_text_sft()
    config.parallelism.spmd_backend = "partial_dtensor"
    config.parallelism.data_parallel_shard_degree = 2
    config.parallelism.context_parallel_degree = 2
    config.loss.num_chunks = chunks
    config.training.max_norm = 1e6
    debug = model_registry("debugmodel", attn_backend="varlen")
    config.model_spec = replace(config.model_spec, model=debug.model)
    titan_config.apply_overrides(config.override, config)
    with torch.device("meta"):
        model = config.model_spec.model.build()
    # The real recipe builds the two varlen consumers and installs the CP and
    # forward hooks. CPU keeps the device wrapping outside this test.
    with patch.object(parallelize, "apply_fsdp_to_decoder") as wrap:
        config.model_spec.parallelize_fn(
            model,
            parallel_dims=dims,
            training=config.training,
            parallelism=config.parallelism,
            compile_config=CompileConfig(),
            ac_config=None,
            dump_folder="",
        )
    wrap.assert_called_once()
    assert wrap.call_args.args == (model, dims.get_mesh("fsdp"))
    return model, config


def _run_steps(dims, chunks):
    model, config = _create_recipe(dims, chunks)
    torch.manual_seed(813)
    model.tok_embeddings = nn.Embedding(_VOCAB, 6)
    model.lm_head = nn.Linear(6, _VOCAB, bias=False)
    reference_embedding = copy.deepcopy(model.tok_embeddings)
    reference_head = copy.deepcopy(model.lm_head)
    parameters = list(model.tok_embeddings.parameters()) + list(model.lm_head.parameters())
    optimizer = _cpu_sgd(parameters)
    reference_optimizer = _cpu_sgd(list(reference_embedding.parameters()) + list(reference_head.parameters()))
    batch_rank = dims.get_mesh("batch").get_local_rank()
    cp_rank = dims.get_mesh("cp").get_local_rank()
    local_slice = slice(cp_rank * (_WIDTH // 2), (cp_rank + 1) * (_WIDTH // 2))
    local_losses, reports, reduced_gradients = [], [], []
    seen_batches, forwarded_counts = [], []

    loss = config.loss.build()
    loss.set_lm_head(model.lm_head)

    def forward(tokens, *, attention_masks, positions, special_tokens):
        assert set(attention_masks) == {"quadratic_attention", "deltanet"}
        assert special_tokens == {"image_id": -1, "video_id": -1}
        for mask in attention_masks.values():
            assert isinstance(mask, parallelize.QwenCPMetadata)
            assert mask.cu_seqlens[-1].item() == _WIDTH
        return _hidden(model.tok_embeddings, tokens, positions)

    def update_parameters():
        # Stand in for FSDP's gradient reduction with a real Gloo collective.
        # The denominator and the scalar reductions still belong to Trainer.
        for parameter in parameters:
            assert parameter.grad is not None
            dist.all_reduce(parameter.grad)
        reduced_gradients.append([parameter.grad.detach().clone() for parameter in parameters])
        optimizer.step()

    trainer = SimpleNamespace(
        config=config,
        device=torch.device("cpu"),
        parallel_dims=dims,
        model_parts=[model],
        loss_fn=loss,
        train_context=nullcontext,
        gradient_accumulation_steps=2,
        num_pipeline_parallel_microbatches=1,
        ntokens_seen=0,
        optimizers=SimpleNamespace(zero_grad=optimizer.zero_grad, step=update_parameters),
        lr_schedulers=SimpleNamespace(get_metrics=dict, step=lambda: None),
        checkpointer=SimpleNamespace(maybe_wait_for_staging=lambda: None),
        metrics_processor=SimpleNamespace(should_log=lambda step: True, log=lambda *a, **kw: reports.append((a, kw))),
    )
    trainer.post_dataloading_process = partial(Trainer.post_dataloading_process, trainer)
    trainer.forward_backward_step = partial(Trainer.forward_backward_step, trainer)

    def observe_forward_backward(tokens, labels, count, extra):
        seen_batches.append((tokens.detach().clone(), labels.detach().clone(), extra["positions"].detach().clone()))
        forwarded_counts.append(count.item())
        value = Trainer._forward_backward_body(trainer, tokens, labels, count, extra)
        local_losses.append(value.detach())
        return value

    trainer.fwd_bwd_fn = observe_forward_backward
    with (
        patch.object(model, "forward", side_effect=forward),
        patch.object(AuxLoss, "set_step_denominator", wraps=AuxLoss.set_step_denominator) as aux_denominator,
    ):
        for step in range(2):
            trainer.step = step + 1
            expected_loss, count, gradients = _reference_update(
                reference_embedding, reference_head, reference_optimizer, step
            )
            own_batches = list(_batches(step, batch_rank))
            Trainer.train_step(trainer, iter(own_batches))

            assert forwarded_counts[-2:] == [count, count]
            assert aux_denominator.call_args.args[0].item() == count
            for (tokens, labels, positions), (batch, target) in zip(seen_batches[-2:], own_batches, strict=True):
                torch.testing.assert_close(tokens, batch["input"][:, local_slice], atol=0, rtol=0)
                torch.testing.assert_close(labels, target[:, local_slice], atol=0, rtol=0)
                torch.testing.assert_close(positions, batch["positions"][:, local_slice], atol=0, rtol=0)
            (logged_step, average, maximum, norm), kwargs = reports[-1]
            assert logged_step == step + 1
            assert average == pytest.approx(expected_loss.item(), rel=2e-6)
            assert math.isfinite(maximum) and math.isfinite(norm)
            assert kwargs["extra_metrics"]["n_tokens_seen"] == (step + 1) * 4 * _WIDTH
            assert trainer.ntokens_seen == (step + 1) * _WIDTH
            for observed, expected in zip(reduced_gradients[-1], gradients, strict=True):
                torch.testing.assert_close(observed, expected, atol=2e-6, rtol=2e-5)
            reference_parameters = (*reference_embedding.parameters(), *reference_head.parameters())
            for parameter, expected in zip(parameters, reference_parameters, strict=True):
                torch.testing.assert_close(parameter, expected, atol=2e-6, rtol=2e-5)
            for value, (_, labels) in zip(local_losses[-2:], own_batches, strict=True):
                assert torch.isfinite(value)
                if not (labels[:, local_slice] != IGNORE_INDEX).any():
                    assert value.item() == 0


def _worker(rank, rendezvous, chunks):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method=rendezvous, timeout=timedelta(seconds=45))
    try:
        dims = mesh_api.ParallelDims(
            dp_replicate=1, dp_shard=2, cp=2, tp=1, pp=1, ep=1, world_size=4, spmd_backend="partial_dtensor"
        )
        with patch.object(mesh_api, "device_type", "cpu"):
            dims.build_mesh()
        assert dims.get_mesh("cp").size() == dims.get_mesh("batch").size() == 2
        assert dims.get_mesh("loss").size() == dims.get_mesh("fsdp").size() == 4
        _run_steps(dims, chunks)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires a CPU Gloo process group")
@pytest.mark.parametrize("chunks", [1, 2])
def test_qwen_training_step_counts_dp_supervision_once_and_updates_from_real_cp_shards(tmp_path, monkeypatch, chunks):
    monkeypatch.setenv("DATA_FILES", str(tmp_path / "not-read.jsonl"))
    torch.multiprocessing.spawn(
        _worker,
        args=((tmp_path / "training-rendezvous").as_uri(), chunks),
        nprocs=4,
        join=True,
    )
