# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Real CP redistribution with a CPU oracle at the fused TND kernel ABI."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torchtitan.config import apply_overrides
from torchtitan.distributed import ParallelDims, parallel_dims, utils
from torchtitan.distributed.spmd_types import set_current_spmd_mesh

from torchtitan_npu.models.deepseek_v3_2.config_registry import deepseek_v3_2_smoke
from torchtitan_npu.models.deepseek_v3_2.mtp import DsaMTPOutput
from torchtitan_npu.override.deepseek_v3_2.sparse_attn import ascendc
from torchtitan_npu.patches.torchtitan.models.common.aux_loss import AuxLoss


def _cp_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=45))
    try:
        utils.set_spmd_backend("spmd_types")
        cfg = deepseek_v3_2_smoke(num_mtp_layers=1)
        cfg.training.seq_len = 8
        cfg.parallelism.data_parallel_shard_degree = 1
        cfg.parallelism.context_parallel_degree = 2
        cfg.parallelism.spmd_backend = "spmd_types"
        cfg.override.imports = ["torchtitan_npu.override.deepseek_v3_2.sparse_attn.asc"]
        cfg.model_spec.model.update_from_config(config=cfg)
        apply_overrides(cfg.override, cfg)
        model = cfg.model_spec.model.build()
        dims = ParallelDims.from_config(cfg.parallelism, 2)
        with patch.object(parallel_dims, "device_type", "cpu"):
            dims.build_mesh()
        inner = model.layers["0"].attention.inner_attention
        inner.parallelize(dims)

        tokens = torch.tensor([list(range(10, 18)), list(range(20, 28))])
        labels = tokens + 100
        positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 0], [0, 1, 2, 3, 4, 5, 0, 1]])
        shard = slice(rank * 4, (rank + 1) * 4)
        local_tokens, local_labels, kwargs = model.preprocess_inputs(
            {"input": tokens, "positions": positions},
            labels,
            parallel_dims=dims,
            device=torch.device("cpu"),
            parallelism=cfg.parallelism,
        )
        torch.testing.assert_close(local_tokens, tokens[:, shard])
        torch.testing.assert_close(local_labels, labels[:, shard])
        torch.testing.assert_close(kwargs["positions"], positions[:, shard])
        batch = kwargs["mtp_batch"]
        torch.testing.assert_close(
            batch.tokens, torch.tensor([[11, 12, 0, 14, 15, 16, 0, 0], [21, 22, 23, 24, 25, 0, 27, 0]])[:, shard]
        )
        torch.testing.assert_close(batch.valid, batch.tokens.ne(0))
        torch.testing.assert_close(batch.labels, torch.where(batch.valid, batch.tokens + 100, -100))

        # Exercise the actual loss consumer with different per-token logits.
        # Its denominator is the original global main-label count on both ranks.
        logits = F.one_hot(labels, num_classes=2048).float()
        mtp_targets = torch.tensor(
            [[111, 112, -100, 114, 115, 116, -100, -100], [121, 122, 123, 124, 125, -100, 127, -100]]
        )
        mtp_logits = F.one_hot(mtp_targets.clamp_min(0), num_classes=2048).float() * 2
        loss_fn = cfg.loss.build()
        loss, _ = loss_fn(
            DsaMTPOutput(logits[:, shard], mtp_logits[:, shard], batch.labels),
            local_labels,
            torch.tensor(labels.numel()),
            positions=kwargs["positions"],
        )
        dist.all_reduce(loss)
        main_ce = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum")
        mtp_ce = F.cross_entropy(mtp_logits.flatten(0, 1), mtp_targets.flatten(), reduction="sum")
        torch.testing.assert_close(loss, (main_ce + 0.3 * mtp_ce) / labels.numel())

        metadata = kwargs["attention_metadata"][inner.attention_metadata_key]
        expected_q = ([3, 4, 8], [3, 4, 6, 8])[rank]
        expected_k = ([3, 4, 8], [4, 5, 11, 13])[rank]
        expected_kv = ([10, 11, 12, 13, 20, 21, 22, 23], [13, 14, 15, 16, 17, 20, 21, 22, 23, 24, 25, 26, 27])[rank]
        expected_kv = torch.tensor(expected_kv, dtype=torch.float32)
        expected_first_key = ([10, 10, 10, 13, 20, 20, 20, 20], [13, 13, 13, 17, 20, 20, 26, 26])[rank]
        assert metadata.actual_seq_qlen == expected_q
        assert metadata.actual_seq_klen == expected_k

        def assert_abi(query_lengths, key_lengths):
            assert query_lengths.tolist() == expected_q
            assert key_lengths.tolist() == expected_k

        def indexer(query, key, weights, *, actual_seq_lengths_query, actual_seq_lengths_key, **kwargs):
            assert_abi(actual_seq_lengths_query, actual_seq_lengths_key)
            assert query.shape == (8, 1, 1)
            assert key.shape == (len(expected_kv), 1, 1)
            torch.testing.assert_close(key.flatten(), expected_kv + 100)
            return torch.zeros((8, 1, 1), dtype=torch.int32), torch.empty(0)

        def attention(
            query, key, value, indices, scale, *, actual_seq_lengths_query, actual_seq_lengths_kv, key_rope, **kwargs
        ):
            assert_abi(actual_seq_lengths_query, actual_seq_lengths_kv)
            assert key is value
            torch.testing.assert_close(query.flatten(), tokens[:, shard].flatten().float())
            torch.testing.assert_close(key.flatten(), expected_kv)
            torch.testing.assert_close(key_rope.flatten(), expected_kv + 50)
            rows = [
                k_start + int(index)
                for q_start, q_end, k_start in zip(
                    [0, *expected_q[:-1]], expected_q, [0, *expected_k[:-1]], strict=True
                )
                for index in indices[q_start:q_end].flatten()
            ]
            return query + key[rows] + value[rows] + key_rope[rows], torch.zeros(1), torch.ones(1)

        def indexer_grad(query, key, query_index, key_index, weights, indices, *stats, **kwargs):
            assert kwargs["actual_seq_qlen"] == expected_q
            assert kwargs["actual_seq_klen"] == expected_k
            torch.testing.assert_close(key_index.flatten(), expected_kv + 100)
            return torch.zeros_like(query_index), torch.ones_like(key_index), torch.zeros_like(weights), torch.zeros(1)

        local_source = tokens[:, shard].float().reshape(2, 4, 1, 1)
        query = local_source.clone().requires_grad_()
        key = local_source.clone().requires_grad_()
        rope = (local_source + 50).requires_grad_()
        key_index = (local_source.squeeze(2) + 100).requires_grad_()
        vendor = SimpleNamespace(
            npu_lightning_indexer=indexer,
            npu_sparse_flash_attention=attention,
            npu_sparse_lightning_indexer_grad_kl_loss=indexer_grad,
        )
        AuxLoss.set_step_denominator(torch.tensor(1))
        with set_current_spmd_mesh(dims.spmd_dense_mesh()), patch.object(ascendc, "torch_npu", vendor):
            output = inner(
                query,
                key,
                torch.zeros_like(query),
                rope,
                query,
                key_index,
                torch.ones(2, 4, 1),
                attention_masks=metadata,
                scale=1.0,
            )
            output.sum().backward()

        torch.testing.assert_close(
            output.flatten(), query.detach().flatten() + 3 * torch.tensor(expected_first_key) + 50
        )
        gradients = torch.tensor([[3, 0, 0, 4, 0, 0, 0, 1], [6, 0, 0, 0, 0, 0, 2, 0]]).float()[:, shard]
        torch.testing.assert_close(key.grad.reshape(2, 4), 2 * gradients)
        torch.testing.assert_close(rope.grad.reshape(2, 4), gradients)
        index_gradients = torch.tensor([[1, 1, 1, 2, 1, 1, 1, 1], [2, 2, 2, 2, 1, 1, 1, 1]]).float()[:, shard]
        torch.testing.assert_close(key_index.grad.reshape(2, 4), index_gradients)
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu
def test_real_cp_gathers_packed_keys_and_reduces_gradients_with_document_local_prefixes(tmp_path):
    torch.multiprocessing.spawn(_cp_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
