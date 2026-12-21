# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Literal

from torchtitan.config import derive
from torchtitan.distributed.pipeline_parallel import pipeline_llm
from torchtitan.models.common import ComplexRoPE, RMSNorm, TransformerBlock
from torchtitan.models.deepseek_v3 import _build_mtp_layers
from torchtitan.models.utils import validate_converter_order
from torchtitan.protocols.model import ModelConfigConverter
from torchtitan.protocols.model_spec import ModelSpec

from torchtitan_npu.models.deepseek_v3_2 import (
    _build_dsv3_2_layers,
    _build_model_config,
    _post_optimizer_build_fn,
)
from torchtitan_npu.models.deepseek_v3_2.model import Attention, SparseInnerAttention
from torchtitan_npu.models.deepseek_v3_2.parallelize import parallelize_deepseek_v3_2
from torchtitan_npu.models.deepseek_v3_2.state_dict_adapter import DeepSeekV32StateDictAdapter

from .model import (
    Float32Linear,
    Glm52Model,
    GlmAttention,
    GlmBlock,
    GlmMTPAttention,
    GlmSharedSparseInnerAttention,
    GlmSparseInnerAttention,
)


def _model_config(
    flavor: Literal["smoke", "full"],
    *,
    num_mtp_layers: int,
    moe_comm_backend: str,
    non_blocking_capacity_factor: float | None,
) -> Glm52Model.Config:
    # https://huggingface.co/zai-org/GLM-5.2/raw/main/config.json
    if flavor == "full":
        layers, dim, vocab, heads = 78, 6144, 154880, 64
        q_rank, kv_rank, nope, rope, value = 2048, 512, 192, 64, 256
        index_heads, index_dim, index_topk = 32, 128, 2048
        dense_ffn, expert_ffn, experts, top_k = 12288, 2048, 256, 8
    else:
        layers, dim, vocab, heads = 7, 64, 2048, 4
        q_rank, kv_rank, nope, rope, value = 32, 16, 16, 8, 16
        index_heads, index_dim, index_topk = 4, 16, 16
        dense_ffn, expert_ffn, experts, top_k = 128, 32, 8, 2

    # ComplexRoPE rotates adjacent coordinate pairs in both MLA and the indexer.
    rotary = ComplexRoPE.Config(dim=rope, max_seq_len=1048576, theta=8_000_000.0)
    source_layers = _build_dsv3_2_layers(
        n_layers=layers + num_mtp_layers,
        n_dense_layers=3,
        dim=dim,
        n_heads=heads,
        q_lora_rank=q_rank,
        kv_lora_rank=kv_rank,
        qk_nope_head_dim=nope,
        qk_rope_head_dim=rope,
        v_head_dim=value,
        index_n_heads=index_heads,
        index_head_dim=index_dim,
        index_topk=index_topk,
        dense_hidden_dim=dense_ffn,
        moe_hidden_dim=expert_ffn,
        num_experts=experts,
        num_shared_experts=1,
        router_top_k=top_k,
        router_score_func="sigmoid",
        # The released router selects from all experts (one group, one selected group).
        router_route_norm=True,
        router_route_scale=2.5,
        moe_comm_backend=moe_comm_backend,
        non_blocking_capacity_factor=non_blocking_capacity_factor,
        mscale=1.0,
        rope=rotary,
    )
    blocks = []
    for layer, block in enumerate(source_layers):
        attention = block.attention
        assert isinstance(attention, Attention.Config)
        inner = attention.inner_attention
        assert isinstance(inner, SparseInnerAttention.Config)
        owns_index = layer < 3 or (layer - 2) % 4 == 0 or layer == layers
        indexer = attention.indexer if owns_index else None
        if indexer is not None:
            indexer.k_norm.eps = 1e-6
            indexer.rope = ComplexRoPE.Config(dim=rope, max_seq_len=rotary.max_seq_len, theta=rotary.theta)
            indexer.weights_proj = derive(indexer.weights_proj, Float32Linear.Config)
        core = derive(
            inner,
            GlmSparseInnerAttention.Config if owns_index else GlmSharedSparseInnerAttention.Config,
            indexer_loss=inner.indexer_loss if owns_index else None,
        )
        if block.moe is not None:
            block.moe.router.gate = derive(block.moe.router.gate, Float32Linear.Config)
        blocks.append(
            derive(
                block,
                GlmBlock.Config,
                attention=derive(attention, GlmAttention.Config, indexer=indexer, inner_attention=core),
            )
        )
    main_blocks: list[TransformerBlock.Config] = list(blocks[:layers])
    base = _build_model_config(main_blocks, dim=dim, vocab_size=vocab, num_mtp_layers=0, rms_norm_eps=1e-5)
    mtp_layers = _build_mtp_layers(blocks[-1], dim=dim, num_mtp_layers=num_mtp_layers)
    if mtp_layers:
        mtp = mtp_layers[0]
        mtp.attention = derive(mtp.attention, GlmMTPAttention.Config)
        for _, norm, _, _ in mtp.traverse(RMSNorm.Config):
            assert isinstance(norm, RMSNorm.Config)
            norm.eps = 1e-5
    return derive(base, Glm52Model.Config, mtp_layers=mtp_layers)


def model_registry(
    flavor: Literal["smoke", "full"],
    *,
    num_mtp_layers: int = 0,
    moe_comm_backend: str = "standard",
    non_blocking_capacity_factor: float | None = None,
    converters: list[ModelConfigConverter.Config] | None = None,
) -> ModelSpec:
    if flavor not in ("smoke", "full"):
        raise ValueError(f"Unknown GLM-5.2 flavor {flavor!r}.")
    if type(num_mtp_layers) is not int or num_mtp_layers not in (0, 1):
        raise ValueError("GLM-5.2 supports zero or one MTP layer.")
    config = _model_config(
        flavor,
        num_mtp_layers=num_mtp_layers,
        moe_comm_backend=moe_comm_backend,
        non_blocking_capacity_factor=non_blocking_capacity_factor,
    )
    if converters:
        validate_converter_order(converters)
        for converter in converters:
            config = converter.build().convert(config)
    return ModelSpec(
        name="glm5_2",
        flavor=flavor,
        model=config,
        parallelize_fn=parallelize_deepseek_v3_2,
        pipelining_fn=pipeline_llm,
        post_optimizer_build_fn=_post_optimizer_build_fn,
        state_dict_adapter=DeepSeekV32StateDictAdapter,
    )
