# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Document CP sharding: every CP-sharded input is cut by the same permutation."""

from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.cpu


def _run_document_cp_sharding(rank, init_method):
    import spmd_types as spmd
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed import parallelism_context as parallelism_context_module
    from torchtitan.distributed.parallelism_context import ParallelismContext
    from torchtitan.distributed.spmd_types import annotate_input_spmd_types
    from torchtitan.models.common.decoder_sharding import (
        decoder_input_sharding,
        dense_activation_placement,
        token_id_placement,
    )
    from torchtitan.models.common.vision_encoder_sharding import multimodal_input_sharding

    from torchtitan_npu.models.deepseek_v4_1.attention import CompressedSparseInnerAttention2
    from torchtitan_npu.override.deepseek_v4 import context_parallel as document_cp
    from torchtitan_npu.override.deepseek_v4.context_parallel import PackedAttention
    from torchtitan_npu.override.deepseek_v4.cp_metadata import DocumentCPLoadBalancer

    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        with patch.object(parallelism_context_module, "device_type", "cpu"):
            context = ParallelismContext(
                dp_replicate=1, dp_shard=1, cp=2, tp=1, pp=1, ep=1, world_size=2, enable_sequence_parallel=False
            )
            context.build_mesh()

        num_tokens = 16
        positions = torch.cat([torch.arange(8), torch.arange(8)])
        row = CompressedSparseInnerAttention2.Config(
            window_size=8, softmax_scale=0.5, compress_ratio=2
        ).build_attention_metadata(positions)
        input_shardings = {**decoder_input_sharding(), **multimodal_input_sharding()}
        input_shardings["engram_token_history"] = dense_activation_placement(tp=spmd.R, cp=spmd.S(0))
        input_shardings["image_vision_bank_indices_T"] = token_id_placement()

        for head_tail in (False, True):
            parallelism = ParallelismConfig(context_parallel_degree=2)
            parallelism.context_parallel_load_balancer = DocumentCPLoadBalancer.Config(head_tail=head_tail)
            packed = PackedAttention(row=row, window_size=8, head_tail=head_tail, attach_records=lambda row: row)
            input_dict = {
                "input": torch.arange(num_tokens),
                "labels": torch.arange(num_tokens) + 100,
                "positions": positions.clone(),
                "padding_mask": torch.zeros(num_tokens, dtype=torch.bool),
                "pixel_values": torch.arange(12, dtype=torch.float32).reshape(3, 4),
                "grid_thw": torch.tensor([[1, 2, 2]]),
                "engram_token_history": torch.arange(num_tokens * 2).reshape(num_tokens, 2),
                "image_vision_bank_indices_T": torch.arange(num_tokens) + 7,
                "attention_metadata": {("cp",): packed},
            }
            full = {name: value.clone() if torch.is_tensor(value) else value for name, value in input_dict.items()}
            with context.activate_spmd():
                result = document_cp._shard_documents(input_dict, input_shardings, parallelism)
            # Assert the declared CP layouts of every sharded tensor, including
            # engram_token_history and image_vision_bank_indices_T.
            with context.activate_spmd(typechecking=True):
                annotate_input_spmd_types(context, result, input_shardings)

            owned = (
                DocumentCPLoadBalancer.Config(head_tail=head_tail)
                .build(seq_len=num_tokens, cp_size=2, attention_metadata=packed)
                .generate_permutation()
                .reshape(2, -1)[rank]
            )
            for name in (
                "input",
                "labels",
                "positions",
                "padding_mask",
                "engram_token_history",
                "image_vision_bank_indices_T",
            ):
                torch.testing.assert_close(result[name], full[name].index_select(0, owned), rtol=0, atol=0)
            torch.testing.assert_close(result["pixel_values"], full["pixel_values"], rtol=0, atol=0)
            torch.testing.assert_close(result["grid_thw"], full["grid_thw"], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_document_cp_shards_every_input_by_the_shared_permutation(tmp_path, monkeypatch):
    # pytest's importlib mode creates the deepseek_v4 package in the parent;
    # spawned processes need its real parent directory to resolve this worker.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    mp.spawn(_run_document_cp_sharding, args=(f"file://{tmp_path / 'gloo-init'}",), nprocs=2, join=True)
