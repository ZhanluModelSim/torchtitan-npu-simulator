# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native training configurations for the BSA + Multi-Head-MoE decoder.

The reference geometry (``external_models/multi_head_moe``) is a 2.5T preview:
dim=8192, 80 layers, 32 MoE heads x 896 experts. The debug flavor shrinks the
geometry but keeps every structural path: front-2/back-2 dense layers with
Multi-Head-MoE layers in between, per-head gates over a flattened grouped
expert pool, and the shared expert.
"""

from dataclasses import dataclass
from functools import partial
from typing import Any, cast

import torch.nn as nn
from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.metrics import MetricsProcessor
from torchtitan.components.optimizer import LRSchedulersContainer, default_adamw
from torchtitan.config import TrainingConfig
from torchtitan.distributed.flex_shard import BucketConfig, ComputeLayout, Owned
from torch.distributed.tensor import Shard
from torchtitan.distributed.parallel_dims import MeshAxisName
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.hf_datasets.text_datasets import HuggingFaceTextDataLoader
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.embedding import Embedding
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.moe import GroupedExperts, LocalTokenDispatcher, RoutedExperts
from torchtitan.models.common.param_init import depth_scaled_std
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer
from torchtitan.config import derive
from torchtitan_npu.config import MuonOptimizerProfile, OptimizerConfig

from .model import (
    BSAAttention,
    InnerBlockBSA,
    MultiHeadGate,
    MultiHeadMoE,
    MultiHeadMoEModel,
    RMSNorm,
    RopeGeometry,
    TransformerBlock,
)

_LIN = Linear.Config


def _bsa_attention_config(
    *,
    dim: int,
    n_heads: int,
    head_dim: int,
    block_size: int,
    bsa_topk_blocks: int,
    norm_eps: float,
    rope_theta: float,
    max_seq_len: int,
) -> BSAAttention.Config:
    def _head_norm() -> RMSNorm.Config:
        return RMSNorm.Config(dim=head_dim, eps=norm_eps)

    def _head_linear() -> _LIN:
        return _LIN(in_features=dim, out_features=n_heads * head_dim, bias=False)

    return BSAAttention.Config(
        n_heads=n_heads,
        head_dim=head_dim,
        block_size=block_size,
        bsa_topk_blocks=bsa_topk_blocks,
        rope_theta=rope_theta,
        rope=RopeGeometry(max_seq_len=max_seq_len),
        to_q=_head_linear(),
        to_k=_head_linear(),
        to_v=_head_linear(),
        to_out=_LIN(in_features=n_heads * head_dim, out_features=dim, bias=False),
        norm_q=_head_norm(),
        norm_k=_head_norm(),
        inner=InnerBlockBSA.Config(
            d_head=head_dim,
            n_heads=n_heads,
            block_size=block_size,
        ),
    )


def _moe_config(
    *,
    layer_id: int,
    dim: int,
    moe_heads: int,
    head_hidden: int,
    experts_per_head: int,
    k_per_head: int,
    expert_inter_dim: int,
    shared_inter_dim: int,
) -> MultiHeadMoE.Config:
    head_total = moe_heads * head_hidden
    # Depth-scaled trunc-normal init on the stacked grouped-expert weights
    # (upstream convention; the patched GroupedExperts has no default init).
    std = depth_scaled_std(0.02, layer_id)
    experts_init = {
        "w1_EFD": partial(nn.init.trunc_normal_, std=std),
        "w2_EDF": partial(nn.init.trunc_normal_, std=std),
        "w3_EFD": partial(nn.init.trunc_normal_, std=std),
    }
    return MultiHeadMoE.Config(
        moe_heads=moe_heads,
        head_hidden=head_hidden,
        proj_in=_LIN(in_features=dim, out_features=head_total, bias=False),
        proj_out=_LIN(in_features=head_total, out_features=dim, bias=False),
        router=MultiHeadGate.Config(
            moe_heads=moe_heads,
            head_hidden=head_hidden,
            experts_per_head=experts_per_head,
            k_per_head=k_per_head,
        ),
        routed_experts=RoutedExperts.Config(
            inner_experts=GroupedExperts.Config(
                dim=head_hidden,
                hidden_dim=expert_inter_dim,
                num_experts=moe_heads * experts_per_head,
                param_init=experts_init,
            ),
            token_dispatcher=LocalTokenDispatcher.Config(
                num_experts=moe_heads * experts_per_head,
                top_k=k_per_head,
            ),
        ),
        shared_experts=FeedForward.Config(
            w1=_LIN(in_features=dim, out_features=shared_inter_dim, bias=False),
            w2=_LIN(in_features=shared_inter_dim, out_features=dim, bias=False),
            w3=_LIN(in_features=dim, out_features=shared_inter_dim, bias=False),
        ),
    )


def _layer_config(
    *,
    layer_idx: int,
    n_layers: int,
    dim: int,
    inter_dim: int,
    norm_eps: float,
    moe_kwargs: dict,
    attn_kwargs: dict,
) -> TransformerBlock.Config:
    """Front-2 / back-2 dense layers, Multi-Head MoE in between (reference rule)."""
    is_dense = layer_idx < 2 or layer_idx >= n_layers - 2
    return TransformerBlock.Config(
        attention=_bsa_attention_config(**attn_kwargs),
        attention_norm=RMSNorm.Config(dim=dim, eps=norm_eps),
        ffn_norm=RMSNorm.Config(dim=dim, eps=norm_eps),
        feed_forward=(
            FeedForward.Config(
                w1=_LIN(in_features=dim, out_features=inter_dim, bias=False),
                w2=_LIN(in_features=inter_dim, out_features=dim, bias=False),
                w3=_LIN(in_features=dim, out_features=inter_dim, bias=False),
            )
            if is_dense
            else None
        ),
        moe=None if is_dense else _moe_config(layer_id=layer_idx, **moe_kwargs),
    )


@dataclass(frozen=True)
class _Geometry:
    """Debug geometry: every structural path, shrunk numbers (BSA + Multi-Head MoE)."""

    dim: int = 256
    vocab_size: int = 102400
    n_layers: int = 8
    n_heads: int = 4
    head_dim: int = 64
    inter_dim: int = 512
    block_size: int = 64
    bsa_topk_blocks: int = 1
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    moe_heads: int = 4
    head_hidden: int = 64
    experts_per_head: int = 16
    k_per_head: int = 4
    expert_inter_dim: int = 128
    shared_inter_dim: int = 128
    max_seq_len: int = 4096


@dataclass(frozen=True)
class _MagiExtend1TGeometry(_Geometry):
    """Magi-Extend 1T geometry: MHA 64x128 (q_dim=8192, dim=4096), BSA 256x256 top-100 KV blocks,
    4 MoE heads x 768 experts/head, expert_dim=1536, top-20/head, 80 layers, 1080P 30s default=131072.
    """

    dim: int = 4096
    vocab_size: int = 102400
    n_layers: int = 80
    n_heads: int = 64
    head_dim: int = 128
    inter_dim: int = 12288
    block_size: int = 256
    bsa_topk_blocks: int = 100
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    moe_heads: int = 4
    head_hidden: int = 1024
    experts_per_head: int = 768
    k_per_head: int = 20
    expert_inter_dim: int = 1536
    shared_inter_dim: int = 4096
    max_seq_len: int = 131072


@dataclass(frozen=True)
class _Production2P5TGeometry(_Geometry):
    """Published 2.5T preview geometry adapted to BSA attention."""

    dim: int = 8192
    vocab_size: int = 102400
    n_layers: int = 80
    n_heads: int = 64
    head_dim: int = 128
    inter_dim: int = 16384
    block_size: int = 64
    bsa_topk_blocks: int = 1
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    moe_heads: int = 32
    head_hidden: int = 384
    experts_per_head: int = 896
    k_per_head: int = 16
    expert_inter_dim: int = 1536
    shared_inter_dim: int = 4096
    max_seq_len: int = 5_000_000


def _production_model_config() -> MultiHeadMoEModel.Config:
    return _model_config_from_geometry(_Production2P5TGeometry())


def _production_head_parallel_model_config() -> MultiHeadMoEModel.Config:
    config = _production_model_config()
    config.head_parallel = True
    return config


def _make_model_config(
    *,
    n_layers: int,
    dim: int,
    vocab_size: int,
    inter_dim: int,
    norm_eps: float,
    moe_kwargs: dict,
    attn_kwargs: dict,
) -> MultiHeadMoEModel.Config:
    return MultiHeadMoEModel.Config(
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=Embedding.Config(
            num_embeddings=vocab_size,
            embedding_dim=dim,
        ),
        norm=cast("Any", RMSNorm.Config(dim=dim, eps=norm_eps)),
        lm_head=_LIN(in_features=dim, out_features=vocab_size, bias=False),
        layers=[
            _layer_config(
                layer_idx=layer_idx,
                n_layers=n_layers,
                dim=dim,
                inter_dim=inter_dim,
                norm_eps=norm_eps,
                moe_kwargs=moe_kwargs,
                attn_kwargs=attn_kwargs,
            )
            for layer_idx in range(n_layers)
        ],
    )


def _model_config_from_geometry(g: _Geometry) -> MultiHeadMoEModel.Config:
    attn_kwargs = dict(
        dim=g.dim,
        n_heads=g.n_heads,
        head_dim=g.head_dim,
        block_size=g.block_size,
        bsa_topk_blocks=g.bsa_topk_blocks,
        norm_eps=g.norm_eps,
        rope_theta=g.rope_theta,
        max_seq_len=g.max_seq_len,
    )
    moe_kwargs = dict(
        dim=g.dim,
        moe_heads=g.moe_heads,
        head_hidden=g.head_hidden,
        experts_per_head=g.experts_per_head,
        k_per_head=g.k_per_head,
        expert_inter_dim=g.expert_inter_dim,
        shared_inter_dim=g.shared_inter_dim,
    )
    return _make_model_config(
        n_layers=g.n_layers,
        dim=g.dim,
        vocab_size=g.vocab_size,
        inter_dim=g.inter_dim,
        norm_eps=g.norm_eps,
        moe_kwargs=moe_kwargs,
        attn_kwargs=attn_kwargs,
    )


def _debugmodel_model_config() -> MultiHeadMoEModel.Config:
    return _model_config_from_geometry(_Geometry())


def _debugmodel_head_parallel_model_config() -> MultiHeadMoEModel.Config:
    config = _debugmodel_model_config()
    config.head_parallel = True
    return config


def _magi_extend_1t_model_config() -> MultiHeadMoEModel.Config:
    return _model_config_from_geometry(_MagiExtend1TGeometry())


def _magi_extend_1t_head_parallel_model_config() -> MultiHeadMoEModel.Config:
    config = _magi_extend_1t_model_config()
    config.head_parallel = True
    return config


multi_head_moe_configs = {
    "debugmodel": _debugmodel_model_config,
    "debugmodel-head-parallel": _debugmodel_head_parallel_model_config,
    "magi-extend-1t": _magi_extend_1t_model_config,
    "magi-extend-1t-head-parallel": _magi_extend_1t_head_parallel_model_config,
    "2p5t": _production_model_config,
    "2p5t-head-parallel": _production_head_parallel_model_config,
}


def model_registry(flavor: str) -> ModelSpec:
    from .parallelize import parallelize_multi_head_moe

    if flavor not in multi_head_moe_configs:
        raise ValueError(f"Unknown multi_head_moe flavor: {flavor}. Available: {list(multi_head_moe_configs)}")
    return ModelSpec(
        name="multi_head_moe",
        flavor=flavor,
        model=multi_head_moe_configs[flavor](),
        parallelize_fn=parallelize_multi_head_moe,
        pipelining_fn=None,
        post_optimizer_build_fn=None,
        state_dict_adapter=None,
    )


def multi_head_moe_debugmodel() -> Trainer.Config:
    model_spec = model_registry("debugmodel")
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec),
            ),
        ),
        hf_assets_path="./tests/assets/tokenizer",
        model_spec=model_spec,
                optimizer=derive(
            default_adamw(lr=8e-4),
            OptimizerConfig,
            name="AdamW",
            _muon_profile=_mhm_muon_profile(),
        ),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2,
            decay_ratio=0.8,
            decay_type="linear",
            min_lr_factor=0.0,
        ),
        training=TrainingConfig(
            local_batch_size=1,
            seq_len=128,
            steps=10,
        ),
        dataloader=HuggingFaceTextDataLoader.Config(
            dataset="c4_test",
        ),
        metrics=MetricsProcessor.Config(log_freq=1),
        checkpoint=CheckpointManager.Config(
            interval=10,
            last_save_model_only=False,
        ),
        activation_checkpoint=FullAC.Config(),
    )


def multi_head_moe_debugmodel_head_parallel() -> Trainer.Config:
    model_spec = model_registry("debugmodel-head-parallel")
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec),
            ),
        ),
        hf_assets_path="./tests/assets/tokenizer",
        model_spec=model_spec,
                optimizer=derive(
            default_adamw(lr=8e-4),
            OptimizerConfig,
            name="AdamW",
            _muon_profile=_mhm_muon_profile(),
        ),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2,
            decay_ratio=0.8,
            decay_type="linear",
            min_lr_factor=0.0,
        ),
        training=TrainingConfig(
            local_batch_size=1,
            seq_len=128,
            steps=10,
        ),
        dataloader=HuggingFaceTextDataLoader.Config(
            dataset="c4_test",
        ),
        metrics=MetricsProcessor.Config(log_freq=1),
        checkpoint=CheckpointManager.Config(
            interval=10,
            last_save_model_only=False,
        ),
        activation_checkpoint=FullAC.Config(),
    )


def multi_head_moe_magi_extend_1t() -> Trainer.Config:
    model_spec = model_registry("magi-extend-1t")
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec),
            ),
        ),
        hf_assets_path="./tests/assets/tokenizer",
        model_spec=model_spec,
        optimizer=default_adamw(lr=3e-4),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2,
            decay_ratio=0.8,
            decay_type="linear",
            min_lr_factor=0.0,
        ),
        training=TrainingConfig(
            local_batch_size=1,
            seq_len=131072,
            steps=10,
        ),
        dataloader=HuggingFaceTextDataLoader.Config(
            dataset="c4_test",
        ),
        metrics=MetricsProcessor.Config(log_freq=1),
        checkpoint=CheckpointManager.Config(
            interval=10,
            last_save_model_only=False,
        ),
        activation_checkpoint=FullAC.Config(),
    )


def multi_head_moe_magi_extend_1t_head_parallel() -> Trainer.Config:
    cfg = multi_head_moe_magi_extend_1t()
    cfg.model_spec = model_registry("magi-extend-1t-head-parallel")
    return cfg


def _mhm_muon_profile() -> MuonOptimizerProfile:
    """Muon recipe for Multi-Head-MoE (BSA) following the DSV4 class pattern."""
    dense_dp_axes = (
        MeshAxisName.DP_SHARD.value,
        f"{MeshAxisName.DP_SHARD.value}_{MeshAxisName.CP.value}",
        MeshAxisName.FSDP.value,
    )
    owned = ComputeLayout(shardings_by_mesh_axis={axis: Owned() for axis in dense_dp_axes})
    expert_sharding = ComputeLayout(
        shardings_by_mesh_axis={
            **{axis: Shard(0) for axis in dense_dp_axes},
            MeshAxisName.EFSDP.value: Shard(0),
            MeshAxisName.EP.value: Shard(0),
        },
        shard_order_by_tensor_dim={0: (MeshAxisName.EP.value, MeshAxisName.EFSDP.value)},
    )
    attn = ("to_q", "to_k", "to_v", "to_out")
    routed = ("w1_EFD", "w2_EDF", "w3_EFD")
    shared = ("w1", "w2", "w3")
    dense_ffn = ("w1", "w2", "w3")

    def shardings_for_layer(prefix: str) -> dict:
        s = {f"{prefix}.attention.{p}.weight": owned for p in attn}
        for p in routed:
            s[f"{prefix}.moe.routed_experts.inner_experts.{p}"] = expert_sharding
        for p in shared:
            s[f"{prefix}.moe.shared_experts.{p}.weight"] = owned
        for p in dense_ffn:
            s[f"{prefix}.feed_forward.{p}.weight"] = owned
        return s

    from torchtitan_npu.models.multi_head_moe.config_registry import multi_head_moe_2p5t as _ref
    n_layers = 80
    per_layer = tuple(shardings_for_layer(f"layers.{i}") for i in range(n_layers))
    by_fqn = {fqn: cs for ls in per_layer for fqn, cs in ls.items()}
    marker = ".moe.routed_experts.inner_experts."
    buckets = []
    for i, ls in enumerate(per_layer):
        layer_name = f"layers.{i}"
        routed = tuple(f for f in ls if marker in f)
        dense = tuple(f for f in ls if marker not in f)
        buckets.append(BucketConfig(name=layer_name, patterns=dense))
        buckets.append(BucketConfig(name=f"{layer_name}.routed-experts", patterns=routed))
    pattern = (
        r"(?:"
        rf"attention\.(?:{'|'.join(attn)})\.weight|"
        rf"moe\.routed_experts\.inner_experts\.(?:{'|'.join(routed)})|"
        rf"moe\.shared_experts\.(?:{'|'.join(shared)})\.weight|"
        rf"feed_forward\.(?:{'|'.join(dense_ffn)})\.weight"
        r")$"
    )
    return MuonOptimizerProfile(
        muon_pattern=pattern,
        optimizer_factory_kwargs={"DistMuon": {"compute_sharding_by_fqn": by_fqn, "bucket_configs": tuple(buckets)}},
    )



def multi_head_moe_2p5t() -> Trainer.Config:
    model_spec = model_registry("2p5t")
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec),
            ),
        ),
        hf_assets_path="./tests/assets/tokenizer",
        model_spec=model_spec,
                optimizer=derive(
            default_adamw(lr=8e-4),
            OptimizerConfig,
            name="AdamW",
            _muon_profile=_mhm_muon_profile(),
        ),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2,
            decay_ratio=0.8,
            decay_type="linear",
            min_lr_factor=0.0,
        ),
        training=TrainingConfig(
            local_batch_size=1,
            seq_len=4096,
            steps=10,
        ),
        dataloader=HuggingFaceTextDataLoader.Config(
            dataset="c4_test",
        ),
        metrics=MetricsProcessor.Config(log_freq=1),
        checkpoint=CheckpointManager.Config(
            interval=10,
            last_save_model_only=False,
        ),
        activation_checkpoint=FullAC.Config(),
    )


def multi_head_moe_2p5t_head_parallel() -> Trainer.Config:
    cfg = multi_head_moe_2p5t()
    cfg.model_spec = model_registry("2p5t-head-parallel")
    return cfg
