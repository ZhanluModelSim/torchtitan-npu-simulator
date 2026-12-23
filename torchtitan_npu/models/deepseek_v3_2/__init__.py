# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import cast

from torchtitan.components.optimizer import register_moe_load_balancing_hook
from torchtitan.config import derive
from torchtitan.distributed.pipeline_parallel import pipeline_llm
from torchtitan.models.common import (
    ComplexRoPE,
    CosSinRoPE,
    Embedding,
    LayerNorm,
    Linear,
    RMSNorm,
    TransformerBlock,
)
from torchtitan.models.deepseek_v3 import (
    _EMBEDDING_INIT,
    _LINEAR_INIT,
    _NORM_INIT,
    DeepSeekV3TransformerBlock,
    _build_dsv3_layers,
    _build_mtp_layers,
    _output_linear_init,
)
from torchtitan.models.utils import validate_converter_order
from torchtitan.protocols.model import ModelConfigConverter
from torchtitan.protocols.model_spec import ModelSpec

from torchtitan_npu.patches.torchtitan.models.common.aux_loss import (
    register_aux_loss_zero_hook,
)
from torchtitan_npu.patches.torchtitan.models.common.linear import BatchedLinear

from .geometry import DsaBuildOptions, DsaGeometry
from .model import Attention, DeepSeekV32Model, Indexer, SparseInnerAttention
from .parallelize import parallelize_deepseek_v3_2
from .state_dict_adapter import DeepSeekV32StateDictAdapter

__all__ = [
    "deepseekv3_2_configs",
    "parallelize_deepseek_v3_2",
]


def _build_dsv3_2_layers(
    geometry: DsaGeometry,
    *,
    rope: ComplexRoPE.Config,
    options: DsaBuildOptions,
    extra_mtp_layers: int = 0,
):
    if geometry.n_dense_layers < geometry.n_layers + extra_mtp_layers:
        options.validate_router(geometry)
    layers = _build_dsv3_layers(
        n_layers=geometry.n_layers + extra_mtp_layers,
        n_dense_layers=geometry.n_dense_layers,
        dim=geometry.dim,
        n_heads=geometry.n_heads,
        q_lora_rank=geometry.q_lora_rank,
        kv_lora_rank=geometry.kv_lora_rank,
        qk_nope_head_dim=geometry.qk_nope_head_dim,
        qk_rope_head_dim=geometry.qk_rope_head_dim,
        v_head_dim=geometry.v_head_dim,
        rope=rope,
        # This temporary backend is replaced by the DSA core below.
        attn_backend="varlen",
        mscale=options.mscale,
        dense_hidden_dim=geometry.inter_dim,
        moe_hidden_dim=geometry.moe_inter_dim,
        num_experts=geometry.num_experts,
        num_shared_experts=geometry.num_shared_experts,
        router_top_k=geometry.top_k,
        router_score_func=options.router_score_func,
        router_num_expert_groups=options.router_num_expert_groups,
        router_num_limited_groups=options.router_num_limited_groups,
        router_route_norm=geometry.route_norm,
        router_route_scale=geometry.route_scale,
        moe_comm_backend=options.moe_comm_backend,
        non_blocking_capacity_factor=options.non_blocking_capacity_factor,
    )

    for layer_cfg in layers:
        if layer_cfg.moe is not None and geometry.num_shared_experts == 0:
            layer_cfg.moe.shared_experts = None
        layer_cfg.attention = derive(
            layer_cfg.attention,
            Attention.Config,
            inner_attention=SparseInnerAttention.Config(index_topk=geometry.index_topk),
            indexer=Indexer.Config(
                dim=geometry.dim,
                q_lora_rank=geometry.q_lora_rank,
                index_n_heads=geometry.index_n_heads,
                index_head_dim=geometry.index_head_dim,
                rope_head_dim=geometry.qk_rope_head_dim,
                index_topk=geometry.index_topk,
                wq_b=Linear.Config(
                    in_features=geometry.q_lora_rank,
                    out_features=geometry.index_n_heads * geometry.index_head_dim,
                    param_init=_LINEAR_INIT,
                ),
                wk=Linear.Config(
                    in_features=geometry.dim,
                    out_features=geometry.index_head_dim,
                    param_init=_LINEAR_INIT,
                ),
                k_norm=LayerNorm.Config(normalized_shape=geometry.index_head_dim),
                weights_proj=Linear.Config(
                    in_features=geometry.dim,
                    out_features=geometry.index_n_heads,
                    param_init=_LINEAR_INIT,
                ),
                rope=CosSinRoPE.Config(
                    dim=geometry.qk_rope_head_dim,
                    max_seq_len=rope.max_seq_len,
                    theta=rope.theta,
                    scaling=rope.scaling,
                    rope_factor=rope.rope_factor,
                    beta_fast=rope.beta_fast,
                    beta_slow=rope.beta_slow,
                    original_seq_len=rope.original_seq_len,
                ),
            ),
            w_uk=BatchedLinear.Config(
                n_heads=geometry.n_heads,
                in_features=geometry.qk_nope_head_dim,
                out_features=geometry.kv_lora_rank,
                param_init=_LINEAR_INIT,
            ),
            w_uv=BatchedLinear.Config(
                n_heads=geometry.n_heads,
                in_features=geometry.kv_lora_rank,
                out_features=geometry.v_head_dim,
                param_init=_LINEAR_INIT,
            ),
        )
    return layers


def _build_model_config(
    layers: list[TransformerBlock.Config],
    *,
    geometry: DsaGeometry,
    options: DsaBuildOptions,
    num_mtp_layers: int,
) -> DeepSeekV32Model.Config:
    config = DeepSeekV32Model.Config(
        geometry=geometry,
        _geometry_options=options,
        vocab_size=geometry.vocab_size,
        dim=geometry.dim,
        tok_embeddings=Embedding.Config(
            num_embeddings=geometry.vocab_size, embedding_dim=geometry.dim, param_init=_EMBEDDING_INIT
        ),
        norm=RMSNorm.Config(normalized_shape=geometry.dim, param_init=_NORM_INIT),
        lm_head=Linear.Config(
            in_features=geometry.dim,
            out_features=geometry.vocab_size,
            param_init=_output_linear_init(geometry.dim),
        ),
        layers=layers,
        mtp_layers=_build_mtp_layers(
            cast("DeepSeekV3TransformerBlock.Config", layers[-1]),
            dim=geometry.dim,
            num_mtp_layers=num_mtp_layers,
        ),
    )
    if options.rms_norm_eps is not None:
        for _, norm, _, _ in config.traverse(RMSNorm.Config):
            assert isinstance(norm, RMSNorm.Config)
            norm.eps = options.rms_norm_eps
    return config


def _build_model_from_geometry(
    geometry: DsaGeometry,
    *,
    options: DsaBuildOptions,
    rope: ComplexRoPE.Config,
    num_mtp_layers: int,
) -> DeepSeekV32Model.Config:
    layers = _build_dsv3_2_layers(geometry, options=options, rope=rope)
    return _build_model_config(layers, geometry=geometry, options=options, num_mtp_layers=num_mtp_layers)


def _debugmodel_v3_2(
    moe_comm_backend: str,
    non_blocking_capacity_factor: float | None = None,
    num_mtp_layers: int = 0,
) -> DeepSeekV32Model.Config:
    geometry = DsaGeometry(
        dim=7168,
        n_layers=1,
        vocab_size=129280,
        n_heads=64,
        n_dense_layers=0,
        inter_dim=18432,
        moe_inter_dim=2048,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=1024,
        num_experts=8,
        num_shared_experts=1,
        top_k=3,
        route_norm=False,
        route_scale=1.0,
    )
    return _build_model_from_geometry(
        geometry,
        options=DsaBuildOptions(
            moe_comm_backend=moe_comm_backend,
            non_blocking_capacity_factor=non_blocking_capacity_factor,
            router_score_func="softmax",
            mscale=0.70,
        ),
        rope=_yarn_rope(geometry, max_seq_len=16384),
        num_mtp_layers=num_mtp_layers,
    )


def _yarn_rope(geometry: DsaGeometry, *, max_seq_len: int) -> ComplexRoPE.Config:
    return ComplexRoPE.Config(
        dim=geometry.qk_rope_head_dim,
        max_seq_len=max_seq_len,
        theta=10000.0,
        scaling="yarn",
        rope_factor=40.0,
        beta_fast=32.0,
        beta_slow=1.0,
        original_seq_len=4096,
    )


def _671b(
    moe_comm_backend: str,
    non_blocking_capacity_factor: float | None = None,
    num_mtp_layers: int = 0,
) -> DeepSeekV32Model.Config:
    # https://huggingface.co/deepseek-ai/DeepSeek-V3.2/raw/main/config.json
    geometry = DsaGeometry(
        dim=7168,
        n_layers=61,
        vocab_size=129280,
        n_heads=128,
        n_dense_layers=3,
        inter_dim=18432,
        moe_inter_dim=2048,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        index_n_heads=64,
        index_head_dim=128,
        index_topk=2048,
        num_experts=256,
        num_shared_experts=1,
        top_k=8,
        route_norm=True,
        route_scale=2.5,
    )
    return _build_model_from_geometry(
        geometry,
        options=DsaBuildOptions(
            moe_comm_backend=moe_comm_backend,
            non_blocking_capacity_factor=non_blocking_capacity_factor,
            router_num_expert_groups=8,
            router_num_limited_groups=4,
            rms_norm_eps=1e-6,
        ),
        rope=_yarn_rope(geometry, max_seq_len=163840),
        num_mtp_layers=num_mtp_layers,
    )


def _smoke(
    moe_comm_backend: str,
    non_blocking_capacity_factor: float | None = None,
    num_mtp_layers: int = 0,
) -> DeepSeekV32Model.Config:
    geometry = DsaGeometry(
        dim=64,
        n_layers=2,
        vocab_size=2048,
        n_heads=4,
        n_dense_layers=1,
        inter_dim=128,
        moe_inter_dim=32,
        q_lora_rank=32,
        kv_lora_rank=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        index_n_heads=4,
        index_head_dim=16,
        index_topk=16,
        num_experts=8,
        num_shared_experts=1,
        top_k=2,
        route_norm=True,
        route_scale=2.5,
    )
    return _build_model_from_geometry(
        geometry,
        options=DsaBuildOptions(
            moe_comm_backend=moe_comm_backend,
            non_blocking_capacity_factor=non_blocking_capacity_factor,
            rms_norm_eps=1e-6,
        ),
        rope=ComplexRoPE.Config(dim=geometry.qk_rope_head_dim, max_seq_len=64, theta=10000.0),
        num_mtp_layers=num_mtp_layers,
    )


deepseekv3_2_configs = {
    "debugmodel": _debugmodel_v3_2,
    "671b": _671b,
    "smoke": _smoke,
}


def _post_optimizer_build_fn(optimizers, model_parts, parallel_dims):
    register_moe_load_balancing_hook(optimizers, model_parts, parallel_dims)
    register_aux_loss_zero_hook(optimizers, model_parts, parallel_dims)


def model_registry(
    flavor: str,
    moe_comm_backend: str = "standard",
    non_blocking_capacity_factor: float | None = None,
    num_mtp_layers: int = 0,
    converters: list[ModelConfigConverter.Config] | None = None,
) -> ModelSpec:
    if flavor in ("671b", "smoke") and (type(num_mtp_layers) is not int or num_mtp_layers not in (0, 1)):
        raise ValueError("DeepSeek-V3.2 671b and smoke require num_mtp_layers to be 0 or 1.")
    config = deepseekv3_2_configs[flavor](
        moe_comm_backend=moe_comm_backend,
        non_blocking_capacity_factor=non_blocking_capacity_factor,
        num_mtp_layers=num_mtp_layers,
    )
    if converters is not None:
        validate_converter_order(converters)
        for c in converters:
            config = c.build().convert(config)
    return ModelSpec(
        name="deepseek_v3_2",
        flavor=flavor,
        model=config,
        parallelize_fn=parallelize_deepseek_v3_2,
        pipelining_fn=pipeline_llm,
        post_optimizer_build_fn=_post_optimizer_build_fn,
        state_dict_adapter=DeepSeekV32StateDictAdapter,
    )
