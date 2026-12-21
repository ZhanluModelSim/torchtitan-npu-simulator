# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import os
from unittest.mock import Mock, patch

import grain.python as grain
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchtitan_npu.models.qwen3_5 import Qwen35TextStateDictAdapter
from torchtitan_npu.models.qwen3_5.dataloader import TrimmedTextCollator, trim_terminal_padding
from torchtitan_npu.models.qwen3_5.peft_adapter import QwenPEFTAdapter
from torchtitan_npu.override.qwen3_5.gated_delta import MixedGatedRMSNorm, MixedOffsetRMSNorm, QwenSFTGatedRMSNorm
from torchtitan_npu.override.qwen3_5.parallelize import (
    exchange_sequence_heads,
    finish_sequence_heads_exchange,
    fixed_scalar_projection,
    start_sequence_heads_exchange,
)
from torchtitan_npu.override.qwen3_5.pointwise import AscQwenMRoPE
from torchtitan_npu.override.qwen3_5.varlen_attention import AscCPVarlenInnerAttention
from torchtitan_npu_recipes.models.qwen3_5 import (
    QwenFullActivationRematConfig,
    QwenLoRACheckpointManager,
    qwen35_9b_cpt,
    qwen35_9b_lora_128k_cp8_fla,
    qwen35_9b_lora_cpt,
    qwen35_9b_lora_cpt_128k_cp8_fla,
    qwen35_27b_cpt,
    qwen35_27b_cpt_64k_cp8_fla,
    qwen35_27b_lora_128k_cp8_fla,
    qwen35_27b_lora_cpt,
    qwen35_27b_lora_cpt_128k_cp8_fla,
    qwen35_27b_lora_sft,
    run_qwen3_5_32k_cp8_fla,
    run_qwen3_5_64k_cp8,
    run_qwen3_5_64k_cp8_fla,
)


@pytest.mark.parametrize("factory", [qwen35_9b_cpt, qwen35_27b_cpt, qwen35_9b_lora_cpt, qwen35_27b_lora_cpt])
def test_cpt_packs_plain_text_without_chat_supervision(factory, tmp_path, monkeypatch):
    path = tmp_path / "train.jsonl"
    path.write_text('{"text":"hello"}\n')
    monkeypatch.setenv("DATA_FILES", str(path))
    monkeypatch.setenv("HF_ASSETS_PATH", str(tmp_path))
    monkeypatch.setenv("SEQ_LEN", "64")
    config = factory()
    assert config.training.mixed_precision_reduce == "float32"
    assert config.activation_remat.retain_gdn_attention == 0
    assert isinstance(config.checkpointer, QwenLoRACheckpointManager.Config) == ("lora" in factory.__name__)
    tokenizer = Mock()
    tokenizer.encode.return_value = [1, 2, 3, 4, 5]
    loader = config.dataloader.build(
        dp_world_size=1, dp_rank=0, tokenizer=tokenizer, max_context_length=64, num_tokens_per_microbatch=64
    )
    try:
        batch = next(iter(loader))
        tokenizer.encode.assert_called_with("hello", add_bos=True, add_eos=True)
        assert batch.input.tolist() == [1, 2, 3, 4] * 16
        assert batch.labels.tolist() == [2, 3, 4, 5] * 16
        assert batch.positions.tolist() == [0, 1, 2, 3] * 16
    finally:
        loader.close()


def test_packed_fla_is_explicit_and_preserves_native_sharding(tmp_path):
    from torchtitan.config import apply_overrides

    try:
        from torchtitan_npu.override.qwen3_5.fla import (
            FLAContextParallelInnerGDN,
            _ExchangedFLAInnerGDN,
            _PackedExchangeGDN,
        )
    except ImportError:
        pytest.skip("Official FLA is optional.")
    with patch.dict(
        os.environ,
        {"HF_ASSETS_PATH": str(tmp_path), "DATA_FILES": "data.jsonl", "LORA_RANK": "64", "LORA_ALPHA": "128"},
    ):
        baseline = qwen35_27b_lora_sft()
        assert not baseline.training.enable_activation_offload
        assert not isinstance(baseline.model.layers[0].attention, _PackedExchangeGDN.Config)
        baseline_fla = run_qwen3_5_32k_cp8_fla()
        assert type(baseline_fla.model.layers[0].attention.inner_attention) is FLAContextParallelInnerGDN.Config
        assert baseline_fla.activation_remat.retain_gdn_attention == 2
        assert baseline_fla.training.mixed_precision_reduce == "bfloat16"
        assert baseline_fla.loss.num_chunks == 4
        assert type(run_qwen3_5_64k_cp8().activation_remat) is QwenFullActivationRematConfig

        for factory, lora in (
            (qwen35_9b_lora_128k_cp8_fla, True),
            (qwen35_27b_lora_128k_cp8_fla, True),
            (run_qwen3_5_64k_cp8_fla, False),
            (qwen35_9b_lora_cpt_128k_cp8_fla, True),
            (qwen35_27b_lora_cpt_128k_cp8_fla, True),
            (qwen35_27b_cpt_64k_cp8_fla, False),
        ):
            config = factory()
            assert type(config.activation_remat) is QwenFullActivationRematConfig
            assert not config.training.enable_activation_offload
            assert config.loss.num_chunks == 4
            assert config.training.mixed_precision_reduce == "bfloat16"
            assert config.activation_remat.retain_gdn_attention == 2
            assert isinstance(config.dataloader.collator, TrimmedTextCollator.Config) == (not lora)
            assert config.parallelism.force_sum_reduction_for_comms == (not lora)
            if not lora:
                assert config.dataloader.collator.alignment == 256
                full_attention = config.model.layers[3].attention
                assert full_attention.inner_attention.packed_qkv_exchange
                assert full_attention.inner_attention.native_gqa
                assert isinstance(full_attention.rope, AscQwenMRoPE.Config)
            inner_config = config.model.layers[0].attention.inner_attention
            assert isinstance(inner_config, _ExchangedFLAInnerGDN.Config)
            config.override.imports.append("torchtitan_npu.override.qwen3_5.fla.operators")
            apply_overrides(config.override, config)
            assert config.model.layers[0].attention.inner_attention is inner_config
            assert not inner_config.causal_conv1d
            with torch.device("meta"):
                model = config.model.build()
            assert type(model).state_dict_adapter_cls is (QwenPEFTAdapter if lora else Qwen35TextStateDictAdapter)
            gdn = model.layers["0"].attention
            assert isinstance(gdn.norm, QwenSFTGatedRMSNorm)
            assert isinstance(gdn.norm, MixedGatedRMSNorm) == (not lora)
            assert any(isinstance(module, MixedOffsetRMSNorm) for module in model.modules()) == (not lora)
            assert isinstance(gdn, _PackedExchangeGDN)
            config.activation_remat.apply(model)
            assert model.layers["0"].feed_forward.forward.func is torch.utils.checkpoint.checkpoint
            assert model.layers["1"].feed_forward.forward.func is torch.utils.checkpoint.checkpoint
            assert model.layers["2"].forward.func is torch.utils.checkpoint.checkpoint
            assert gdn.overlap_gate
            assert isinstance(gdn.inner_attention, _ExchangedFLAInnerGDN)
            inner = gdn.inner_attention
            assert inner.projections_exchanged
            # Exercise the actual upstream local region construction, which
            # validates the positional names against the input sharding map.
            assert callable(inner._maybe_wrap_with_local_region(inner.forward))


def _check_packed_exchange(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        generator = torch.Generator().manual_seed(41 + rank)
        for rows in (1, 15, 32):
            fields = tuple(
                torch.randn(rows, width, generator=generator, requires_grad=True) for width in (8, 8, 24, 4, 4)
            )
            reference = exchange_sequence_heads(fields, dist.group.WORLD)
            pending, count, widths = start_sequence_heads_exchange(fields, dist.group.WORLD)
            packed = finish_sequence_heads_exchange(pending, count, widths)
            torch.testing.assert_close(packed, reference, rtol=0, atol=0)
            upstream = tuple(torch.randn(tensor.shape, generator=generator) for tensor in reference)
            expected = torch.autograd.grad(reference, fields, upstream)
            actual = torch.autograd.grad(packed, fields, upstream)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_packed_projection_exchange_matches_unpacked_forward_and_backward(tmp_path):
    mp.spawn(_check_packed_exchange, args=((tmp_path / "gloo-init").as_uri(),), nprocs=2)


def test_fixed_scalar_projection_preserves_values_and_gradients():
    projection = torch.nn.Linear(5, 3, bias=False, dtype=torch.float64)
    hidden = torch.randn(5, 5, dtype=torch.float64, requires_grad=True)
    expected = projection(hidden)
    for rank in range(8):
        actual = fixed_scalar_projection(projection, hidden, full_rows=8, cp_rank=rank)
        torch.testing.assert_close(actual, expected)
        actual_grad = torch.autograd.grad(actual.sum(), (hidden, projection.weight), retain_graph=True)
        expected_grad = torch.autograd.grad(expected.sum(), (hidden, projection.weight), retain_graph=True)
        torch.testing.assert_close(actual_grad, expected_grad)


def test_cp_varlen_metadata_removes_empty_documents_and_keeps_q_kv_boundaries():
    from torchtitan.models.common.attention.attention import VarlenAttentionMetadata

    q = torch.tensor([0, 3, 3, 8, 8], dtype=torch.int32)
    kv = torch.tensor([0, 5, 5, 12, 12], dtype=torch.int32)
    metadata = VarlenAttentionMetadata(q, kv, 5, 7)
    prepared = AscCPVarlenInnerAttention.prepare_cp_metadata(metadata, permutation=None)
    assert prepared.query == (3, 8)
    assert prepared.key_value == (5, 12)
    shared = AscCPVarlenInnerAttention.prepare_cp_metadata(VarlenAttentionMetadata(q, q, 5, 5), permutation=None)
    assert shared.query == shared.key_value == (3, 8)
    assert shared.query is shared.key_value


def test_packed_collator_preserves_document_boundaries_and_cp_loss_chunks():
    from torchtitan.components.data.collators import TextCollator
    from torchtitan.components.data.dataset import TextSequence
    from torchtitan.components.data.types import DatasetBuildContext

    context = DatasetBuildContext(
        tokenizer=Mock(),
        max_context_length=1024,
        num_tokens_per_microbatch=1024,
        read_options=grain.ReadOptions(),
    )
    reference = TextCollator.Config().build(context=context)
    packed = TrimmedTextCollator.Config(alignment=256).build(context=context)
    for length, expected_length in ((255, 256), (256, 256), (257, 512), (1024, 1024)):
        ids = np.arange(length, dtype=np.int64)
        labels = ids.copy()
        labels[:32] = -100
        rows = [
            TextSequence(input_ids=ids[:64], labels=labels[:64]),
            TextSequence(input_ids=ids[64:], labels=labels[64:]),
        ]
        full, trimmed = reference(rows), packed(rows)
        assert trimmed.input.numel() == expected_length
        assert trimmed.positions[64] == 0
        for chunks in (4, 8):
            assert expected_length % (8 * chunks) == 0
        for name in ("input", "labels", "positions", "padding_mask"):
            assert torch.equal(getattr(trimmed, name), getattr(full, name)[:expected_length])
        assert torch.equal(trimmed.loss_token_counts, full.loss_token_counts)
        assert torch.equal(trimmed.routing_token_counts, full.routing_token_counts)


def test_trimmed_text_batch_keeps_supervision_and_token_counts():
    from torchtitan.components.data.types import TokenizedTrainingMicrobatch

    length = 24
    labels = torch.full((length,), -100, dtype=torch.long)
    labels[3:7] = torch.arange(4)
    batch = TokenizedTrainingMicrobatch(
        input=torch.arange(length),
        labels=labels,
        positions=torch.cat((torch.arange(13), torch.arange(11))),
        padding_mask=torch.arange(length) >= 13,
        loss_token_counts=torch.tensor(4),
        routing_token_counts=torch.tensor([13]),
    )
    trimmed = trim_terminal_padding(batch, 8)
    assert trimmed.input.numel() == 16
    assert batch.input.numel() == length
    torch.testing.assert_close(trimmed.labels, batch.labels[:16])
    torch.testing.assert_close(trimmed.positions, batch.positions[:16])
    torch.testing.assert_close(trimmed.loss_token_counts, batch.loss_token_counts)
    torch.testing.assert_close(trimmed.routing_token_counts, batch.routing_token_counts)
