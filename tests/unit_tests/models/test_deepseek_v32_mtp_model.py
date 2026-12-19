# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torchtitan.models.deepseek_v3.mtp import MTPDecoder

from tests.unit_tests.models.mtp_test_utils import (
    BATCH_SIZE,
    PACKED_POSITIONS,
    SEQ_LEN,
    VOCAB_SIZE,
    assert_packed_mtp_training,
    build_cpu_model,
    preprocess,
)
from torchtitan_npu.models.deepseek_v3_2 import (
    ComplexRoPE,
    DeepSeekV32Model,
    Embedding,
    Linear,
    RMSNorm,
    _build_dsv3_2_layers,
    _build_mtp_layers,
)
from torchtitan_npu.patches.torchtitan.models.common.aux_loss import AuxLoss
from torchtitan_npu.patches.torchtitan.models.deepseek_v3 import mtp as mtp_patch


def _build_rope_config() -> ComplexRoPE.Config:
    return ComplexRoPE.Config(
        dim=8,
        max_seq_len=SEQ_LEN,
        theta=10000.0,
        original_seq_len=SEQ_LEN,
    )


def _build_model_config():
    dim = 32
    layers = _build_dsv3_2_layers(
        n_layers=1,
        n_dense_layers=1,
        dim=dim,
        n_heads=4,
        q_lora_rank=16,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        mscale=1.0,
        dense_hidden_dim=64,
        moe_hidden_dim=16,
        num_experts=4,
        num_shared_experts=1,
        router_top_k=2,
        router_score_func="softmax",
        moe_comm_backend="standard",
        non_blocking_capacity_factor=None,
        rope=_build_rope_config(),
        index_n_heads=4,
        index_head_dim=8,
        index_topk=4,
    )
    return DeepSeekV32Model.Config(
        vocab_size=VOCAB_SIZE,
        dim=dim,
        tok_embeddings=Embedding.Config(
            num_embeddings=VOCAB_SIZE,
            embedding_dim=dim,
        ),
        norm=RMSNorm.Config(normalized_shape=dim),
        lm_head=Linear.Config(
            in_features=dim,
            out_features=VOCAB_SIZE,
        ),
        layers=layers,
        mtp_layers=_build_mtp_layers(layers[-1], dim=dim, num_mtp_layers=1),
    )


@pytest.fixture(autouse=True)
def _step_denominator():
    """The trainer sets the step's global valid-token count; the indexer loss normalizes by it."""
    AuxLoss.set_step_denominator(torch.tensor(BATCH_SIZE * SEQ_LEN, dtype=torch.float32))
    yield
    AuxLoss._step_denominator = None


def test_deepseek_v32_mtp_model_supports_packed_sequences():
    assert_packed_mtp_training(build_cpu_model(_build_model_config()))


def test_deepseek_v32_mtp_forward_does_not_leave_orphaned_layer0_prefetch(tmp_path):
    """Patched ``MTPDecoder.forward`` must skip ``tok_embeddings -> layers[0]`` prefetch during MTP."""
    assert MTPDecoder.forward is mtp_patch.forward

    config = _build_model_config()
    reference = build_cpu_model(config)
    model = build_cpu_model(config)
    model.load_state_dict(reference.state_dict(), strict=True)

    tokens = (torch.arange(SEQ_LEN) % VOCAB_SIZE).view(BATCH_SIZE, -1)
    labels = (tokens + 1) % VOCAB_SIZE
    positions = PACKED_POSITIONS.clone()

    owns_pg = not dist.is_initialized()
    if owns_pg:
        store = (tmp_path / "store").as_uri()
        dist.init_process_group("gloo", init_method=store, rank=0, world_size=1)
    hook_handle = None
    try:
        mesh = init_device_mesh("cpu", (1,))
        fully_shard(model.tok_embeddings, mesh=mesh, reshard_after_forward=True)
        fully_shard([model.norm, model.lm_head], mesh=mesh, reshard_after_forward=True)
        for layer in model.layers.values():
            fully_shard(layer, mesh=mesh, reshard_after_forward=True)
        for mtp_layer in model.mtp_layers:
            fully_shard(mtp_layer, mesh=mesh, reshard_after_forward=True)
        fully_shard(model, mesh=mesh)
        layer0 = model.layers["0"]
        model.tok_embeddings.set_modules_to_forward_prefetch([layer0])

        layer0_groups = layer0._get_fsdp_state()._fsdp_param_groups
        prefetch_pending_per_embed_call: list[bool] = []
        hook_handle = model.tok_embeddings.register_forward_hook(
            lambda _mod, _inp, _out: prefetch_pending_per_embed_call.append(
                any(group._all_gather_result is not None for group in layer0_groups)
            )
        )

        tokens, _, extra_kwargs = preprocess(model, tokens, labels, positions)
        with torch.no_grad():
            expected = reference(tokens, **extra_kwargs)
            actual = model(tokens, **extra_kwargs)

        assert prefetch_pending_per_embed_call == [True, False]
        assert all(group._all_gather_result is None for group in layer0_groups)
        assert model.tok_embeddings._get_fsdp_state()._states_to_forward_prefetch == [layer0._get_fsdp_state()]
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        model.reset_iter_state()
    finally:
        if hook_handle is not None:
            hook_handle.remove()
        if owns_pg:
            dist.destroy_process_group()
