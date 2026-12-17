# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Protect the Qwen training handoff that previously lost varlen CP."""

from dataclasses import replace
from datetime import timedelta
from itertools import accumulate, groupby
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.distributed.device_mesh import init_device_mesh
from torchtitan import config as titan_config
from torchtitan import trainer as upstream_trainer
from torchtitan.config import CompileConfig, ParallelismConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.models.common.attention import VarlenMetadata

from torchtitan_npu.models.qwen3_5 import model_registry
from torchtitan_npu.models.qwen3_5.config_registry import qwen35_27b_long_text_sft
from torchtitan_npu.override.qwen3_5 import parallelize
from torchtitan_npu.override.qwen3_5.gated_delta import ContextParallelGatedDeltaNet
from torchtitan_npu.override.qwen3_5.varlen_attention import AscVarlenAttention
from torchtitan_npu.patches.torchtitan.distributed.varlen_cp import CPVarlenMetadata

pytestmark = pytest.mark.cpu


def _batch(rows):
    width = sum(rows[0])
    tokens = torch.arange(len(rows) * width).reshape(len(rows), width) + 20
    positions = torch.tensor([[position for length in row for position in range(length)] for row in rows])
    labels = (tokens + 1).masked_fill(positions == 0, -100)
    return {"input": tokens, "positions": positions}, labels


def _expected_local_mask(rows, packed_order, local_positions):
    """List the prefix for each contiguous run of this rank's queries."""
    width = len(packed_order)
    gathered_slot = {token: slot for slot, token in enumerate(packed_order)}
    query_lengths, key_lengths, gather_indices = [], [], []
    for batch_index, lengths in enumerate(rows):
        boundaries = [0, *accumulate(lengths)]
        for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            queries = [token for token in local_positions if start <= token < end]
            for _, run in groupby(enumerate(queries), lambda item: item[1] - item[0]):
                contiguous = [token for _, token in run]
                # Query runs are sorted by position in both tested layouts.
                # Each run needs keys from the document start through its last token.
                prefix = range(start, contiguous[-1] + 1)
                query_lengths.append(len(contiguous))
                key_lengths.append(len(prefix))
                gather_indices.extend(batch_index * width + gathered_slot[token] for token in prefix)
    return [0, *accumulate(query_lengths)], [0, *accumulate(key_lengths)], gather_indices


def _assert_training_batch(trainer, model, rows, cp_mesh, layout, *, forward_offsets):
    inputs, labels = _batch(rows)
    original_positions = inputs["positions"].clone()
    original_labels = labels.clone()
    rank = cp_mesh.get_local_rank()
    width = labels.size(1)
    local = width // cp_mesh.size()
    order = list(range(width))
    if layout == "headtail":
        half = local // 2
        order = order[:half] + order[-half:] + order[half:-half]
    shard = slice(rank * local, (rank + 1) * local)
    indices = order[shard]

    actual, target, extra = upstream_trainer.Trainer.post_dataloading_process(trainer, inputs, labels)

    # The historical regression happened here: the generic shard saw a hybrid
    # mask dict. Qwen must handle its offsets while the generic shard still
    # moves token IDs, position IDs, and supervised labels together.
    torch.testing.assert_close(actual, inputs["input"][:, indices])
    torch.testing.assert_close(target, labels[:, indices])
    torch.testing.assert_close(extra["positions"], original_positions[:, indices])
    torch.testing.assert_close(inputs["positions"], original_positions)
    torch.testing.assert_close(labels, original_labels)
    masks = extra["attention_masks"]
    assert set(masks) == {"quadratic_attention", "deltanet"}
    quadratic = masks["quadratic_attention"]
    assert isinstance(quadratic, CPVarlenMetadata)
    assert masks["deltanet"] is quadratic
    q_offsets, k_offsets, gather = _expected_local_mask(rows, order, indices)
    assert quadratic.cu_seq_q.tolist() == q_offsets
    assert quadratic.cu_seq_k.tolist() == k_offsets
    assert quadratic.k_global_gather_indices.tolist() == gather
    assert quadratic.max_q == max(b - a for a, b in zip(q_offsets[:-1], q_offsets[1:], strict=True))
    assert quadratic.max_k == max(b - a for a, b in zip(k_offsets[:-1], k_offsets[1:], strict=True))

    if forward_offsets is not None:
        # Use the actual registered forward pre-hooks. Stop at the model
        # forward so no CANN or FLA operator is emulated in this CPU test.
        with patch.object(model, "forward", side_effect=lambda *args, **kwargs: (args, kwargs)):
            (tokens,), forward = model(actual, **extra)
        assert tokens is actual
        assert forward["special_tokens"] == {"image_id": -1, "video_id": -1}
        forwarded_masks = forward["attention_masks"]
        assert set(forwarded_masks) == {"quadratic_attention", "deltanet"}
        for mask in forwarded_masks.values():
            assert isinstance(mask, parallelize.QwenCPMetadata)
            assert mask.cu_seqlens.tolist() == forward_offsets
            assert mask.cu_seqlens_cpu.device.type == "cpu"
            assert mask.cu_seqlens_cpu.dtype == torch.int64
            assert mask.actual_seq_qlen.tolist() == forward_offsets[1:]


def _assert_head_exchange(mesh):
    """Give each sequence/head a distinct value so rank ordering is observable."""
    rank, degree = mesh.get_local_rank(), mesh.size()
    seq_per_rank = 3
    q = torch.arange(2 * seq_per_rank * degree * 4.0).reshape(2, seq_per_rank * degree, 4)
    k = torch.arange(2 * seq_per_rank * degree * 2.0).reshape(2, seq_per_rank * degree, 2) + 100
    v = q + 1000
    columns = slice(rank * seq_per_rank, (rank + 1) * seq_per_rank)
    originals = (q, k, v)
    local = tuple(tensor[:, columns].contiguous().requires_grad_() for tensor in originals)

    exchanged = parallelize.exchange_sequence_heads(local, mesh, 2)

    for tensor, original in zip(exchanged, originals, strict=True):
        torch.testing.assert_close(tensor, original.chunk(degree, dim=2)[rank])
    restored = tuple(parallelize.head_to_sequence_shard(tensor, mesh, 2) for tensor in exchanged)
    for tensor, original_local in zip(restored, local, strict=True):
        torch.testing.assert_close(tensor, original_local)
    sum((tensor * tensor).sum() for tensor in restored).backward()
    for tensor in local:
        torch.testing.assert_close(tensor.grad, 2 * tensor)


def _training_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=45))
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("cp",))
        fsdp_mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("fsdp",))
        meshes = {("cp",): mesh, ("fsdp",): fsdp_mesh}

        def get_mesh(names):
            return meshes[(names,) if isinstance(names, str) else tuple(names)]

        dims = SimpleNamespace(
            cp_enabled=True,
            tp_enabled=False,
            ep_enabled=False,
            dp_replicate_enabled=False,
            get_mesh=get_mesh,
        )
        parallel = ParallelismConfig(
            spmd_backend="partial_dtensor",
            context_parallel_degree=2,
            context_parallel_load_balancer=None,
        )
        cfg = qwen35_27b_long_text_sft()
        debug_spec = model_registry("debugmodel", attn_backend="varlen")
        cfg.model_spec = replace(cfg.model_spec, model=debug_spec.model)
        # A refactor can change metadata dispatch for an override subclass
        # while leaving vanilla VarlenAttention unaffected. Build the actual
        # long-text recipe's two attention overrides before sharding.
        titan_config.apply_overrides(cfg.override, cfg)
        with torch.device("meta"):
            model = cfg.model_spec.model.build()

        # Exercise the actual recipe parallelizer. FSDP construction is the
        # hardware boundary here. The process group, mesh, DTensors, trainer,
        # Decoder._cp_shard, and metadata sent to both consumers are real.
        with patch.object(parallelize, "apply_fsdp_to_decoder") as fsdp:
            result = cfg.model_spec.parallelize_fn(
                model,
                parallel_dims=dims,
                training=TrainingConfig(),
                parallelism=parallel,
                compile_config=CompileConfig(),
                ac_config=FullAC.Config(),
                dump_folder="",
            )
        assert result is model
        assert model.vision_encoder is None
        assert model.context_parallel_mesh is mesh
        fsdp.assert_called_once()
        assert fsdp.call_args.args == (model, fsdp_mesh)
        assert fsdp_mesh is not mesh
        for layer in model.layers.values():
            assert isinstance(layer, CheckpointWrapper)
            attention = layer.attn.inner_attention if layer.full_attn else layer.attn
            expected = AscVarlenAttention if layer.full_attn else ContextParallelGatedDeltaNet
            assert isinstance(attention, expected)
            assert attention.context_parallel_mesh is mesh

        trainer = SimpleNamespace(
            model_parts=[model],
            parallel_dims=dims,
            device=torch.device("cpu"),
            config=SimpleNamespace(parallelism=parallel),
            ntokens_seen=0,
        )
        _assert_training_batch(trainer, model, ((3, 6, 7),), mesh, None, forward_offsets=[0, 3, 9, 16])
        _assert_training_batch(
            trainer,
            model,
            ((12, 4), (7, 4, 5)),
            mesh,
            None,
            forward_offsets=[0, 12, 16, 23, 27, 32],
        )
        assert trainer.ntokens_seen == 24
        parallel.context_parallel_load_balancer = "headtail"
        # The long middle document spans three non-adjacent query runs. Its
        # rank-local key gathering must use the inverse headtail permutation.
        _assert_training_batch(trainer, model, ((3, 10, 3),), mesh, "headtail", forward_offsets=None)
        # Whole documents in each half also exercise the forward hook after
        # the headtail order moves the last documents before the middle ones.
        _assert_training_batch(
            trainer,
            model,
            ((3, 1, 2, 2, 4, 1, 3),),
            mesh,
            "headtail",
            forward_offsets=[0, 3, 4, 5, 8, 10, 12, 16],
        )
        assert trainer.ntokens_seen == 40

        # Exercising the same model on CP1 keeps the upstream hybrid masks.
        dims.cp_enabled = False
        inputs, labels = _batch(((7, 9),))
        unsharded, targets, extra = upstream_trainer.Trainer.post_dataloading_process(trainer, inputs, labels)
        assert unsharded is inputs["input"] and targets is labels
        masks = extra["attention_masks"]
        assert isinstance(masks["deltanet"], VarlenMetadata)
        assert masks["quadratic_attention"] is masks["deltanet"]
        assert trainer.ntokens_seen == 56

        _assert_head_exchange(mesh)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires a CPU Gloo process group")
def test_real_trainer_routes_packed_varlen_batches_and_exchanges_heads(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_FILES", str(tmp_path / "unused.jsonl"))
    torch.multiprocessing.spawn(
        _training_worker,
        args=((tmp_path / "rendezvous").as_uri(),),
        nprocs=2,
        join=True,
    )
