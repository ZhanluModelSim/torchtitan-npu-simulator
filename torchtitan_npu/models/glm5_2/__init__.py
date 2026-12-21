# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import replace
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
from torchtitan_npu.models.deepseek_v3_2.geometry import DsaBuildOptions, DsaGeometry, glm_index_share_pattern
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
    full = flavor == "full"
    n_layers = 78 if full else 7
    geometry = DsaGeometry(
        dim=6144 if full else 64,
        n_layers=n_layers,
        vocab_size=154880 if full else 2048,
        n_heads=64 if full else 4,
        n_dense_layers=3,
        inter_dim=12288 if full else 128,
        moe_inter_dim=2048 if full else 32,
        q_lora_rank=2048 if full else 32,
        kv_lora_rank=512 if full else 16,
        qk_nope_head_dim=192 if full else 16,
        qk_rope_head_dim=64 if full else 8,
        v_head_dim=256 if full else 16,
        index_n_heads=32 if full else 4,
        index_head_dim=128 if full else 16,
        index_topk=2048 if full else 16,
        num_experts=256 if full else 8,
        num_shared_experts=1,
        top_k=8 if full else 2,
        route_norm=True,
        route_scale=2.5,
        index_share_pattern=glm_index_share_pattern(n_layers),
    )
    return _build_model_from_geometry(
        geometry,
        options=DsaBuildOptions(
            moe_comm_backend=moe_comm_backend,
            non_blocking_capacity_factor=non_blocking_capacity_factor,
            rms_norm_eps=1e-5,
        ),
        # ComplexRoPE rotates adjacent coordinate pairs in both MLA and the indexer.
        rope=ComplexRoPE.Config(dim=geometry.qk_rope_head_dim, max_seq_len=1048576, theta=8_000_000.0),
        num_mtp_layers=num_mtp_layers,
    )


def _build_model_from_geometry(
    geometry: DsaGeometry,
    *,
    options: DsaBuildOptions,
    rope: ComplexRoPE.Config,
    num_mtp_layers: int,
) -> Glm52Model.Config:
    pattern = geometry.index_share_pattern
    if pattern is None:
        raise ValueError("GLM-5.2 requires index_share_pattern.")
    source_layers = _build_dsv3_2_layers(geometry, rope=rope, options=options, extra_mtp_layers=num_mtp_layers)
    blocks = []
    for layer, block in enumerate(source_layers):
        attention = block.attention
        assert isinstance(attention, Attention.Config)
        inner = attention.inner_attention
        assert isinstance(inner, SparseInnerAttention.Config)
        owns_index = layer >= geometry.n_layers or pattern[layer] == 1
        indexer = attention.indexer if owns_index else None
        if indexer is not None:
            indexer.k_norm.eps = 1e-6
            indexer.rope = replace(rope)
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
    main_blocks: list[TransformerBlock.Config] = list(blocks[: geometry.n_layers])
    base = _build_model_config(main_blocks, geometry=geometry, options=options, num_mtp_layers=0)
    mtp_layers = _build_mtp_layers(blocks[-1], dim=geometry.dim, num_mtp_layers=num_mtp_layers)
    if mtp_layers:
        mtp = mtp_layers[0]
        mtp.attention = derive(mtp.attention, GlmMTPAttention.Config)
        if options.rms_norm_eps is not None:
            for _, norm, _, _ in mtp.traverse(RMSNorm.Config):
                assert isinstance(norm, RMSNorm.Config)
                norm.eps = options.rms_norm_eps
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
