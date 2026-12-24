# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Rebuild both native DSA config trees with independent shape expectations."""

from collections import defaultdict

import pytest
import torch

from torchtitan_npu.models.deepseek_v3_2 import model_registry as deepseek_registry
from torchtitan_npu.models.deepseek_v3_2.geometry import DsaGeometry
from torchtitan_npu.models.glm5_2 import model_registry as glm_registry
from torchtitan_npu.patches.torchtitan.models.common.aux_loss import AuxLoss


@pytest.mark.parametrize("registry", [deepseek_registry, glm_registry], ids=["deepseek", "glm"])
def test_geometry_rebuild_preserves_preset_and_updates_all_dependent_weights(registry, monkeypatch):
    original = registry("smoke", num_mtp_layers=1).model
    original_geometry = original.geometry
    assert isinstance(original_geometry, DsaGeometry)
    rebuilt = original.rebuild_geometry(
        dim=96,
        n_layers=4,
        n_dense_layers=2,
        vocab_size=256,
        n_heads=6,
        inter_dim=160,
        moe_inter_dim=64,
        q_lora_rank=64,
        kv_lora_rank=32,
        qk_nope_head_dim=24,
        qk_rope_head_dim=16,
        v_head_dim=48,
        index_n_heads=6,
        index_head_dim=32,
        index_topk=8,
        num_experts=4,
        num_shared_experts=2,
        top_k=3,
        route_norm=False,
        route_scale=1.25,
    )
    assert type(rebuilt) is type(original)
    assert original.geometry is original_geometry
    assert original.dim == 64 and original.vocab_size == 2048
    assert len(original.layers) == original_geometry.n_layers
    assert original.layers[0].attention.rope.dim == 8

    assert rebuilt.geometry.n_layers == len(rebuilt.layers) == 4
    assert (rebuilt.geometry.dim, rebuilt.geometry.vocab_size) == (96, 256)
    assert [block.moe is None for block in rebuilt.layers] == [True, True, False, False]
    assert (
        rebuilt.layers[0].attention.rope.theta,
        rebuilt.layers[0].attention.rope.max_seq_len,
    ) == (
        original.layers[0].attention.rope.theta,
        original.layers[0].attention.rope.max_seq_len,
    )
    assert rebuilt.layers[0].attention.indexer.rope.dim == rebuilt.layers[0].attention.rope.dim == 16
    router = rebuilt.layers[2].moe.router
    assert (router.num_experts, router.top_k, router.route_norm, router.route_scale) == (4, 3, False, 1.25)
    dispatcher = rebuilt.layers[2].moe.routed_experts.token_dispatcher
    assert (dispatcher.num_experts, dispatcher.top_k) == (4, 3)

    monkeypatch.setattr(AuxLoss, "_group_counts", defaultdict(int))
    with torch.device("meta"):
        model = rebuilt.build()
    shapes = {name: tuple(parameter.shape) for name, parameter in model.named_parameters()}
    expected = {
        "tok_embeddings.weight": (256, 96),
        "lm_head.weight": (256, 96),
        "norm.weight": (96,),
        "layers.0.attention.wq_a.weight": (64, 96),
        "layers.0.attention.wq_b.weight": (240, 64),
        "layers.0.attention.wkv_a.weight": (48, 96),
        "layers.0.attention.w_uk.weight": (192, 24),
        "layers.0.attention.w_uv.weight": (288, 32),
        "layers.0.attention.wo.weight": (96, 288),
        "layers.0.attention.indexer.wq_b.weight": (192, 64),
        "layers.0.attention.indexer.wk.weight": (32, 96),
        "layers.0.attention.indexer.weights_proj.weight": (6, 96),
        "layers.0.feed_forward.w1.weight": (160, 96),
        "layers.2.moe.routed_experts.inner_experts.w1_EFD": (4, 64, 96),
        "layers.2.moe.shared_experts.w1.weight": (128, 96),
        "mtp_layers.0.eh_proj.weight": (96, 192),
        "mtp_layers.0.attention.indexer.wq_b.weight": (192, 64),
    }
    assert {name: shapes[name] for name in expected} == expected


@pytest.mark.parametrize("registry", [deepseek_registry, glm_registry], ids=["deepseek", "glm"])
def test_geometry_rebuild_preserves_communication_backend_after_all_dense_rebuild(registry):
    original = registry("smoke", moe_comm_backend="hybridep", non_blocking_capacity_factor=1.25).model
    original_dispatcher = original.layers[-1].moe.routed_experts.token_dispatcher
    dense = original.rebuild_geometry(n_layers=1, n_dense_layers=1)
    assert dense.layers[0].moe is None
    routed = dense.rebuild_geometry(n_dense_layers=0, num_shared_experts=0, dim=128, num_experts=16, top_k=4)
    block = routed.layers[0]
    assert block.feed_forward is None
    assert block.moe.shared_experts is None
    dispatcher = block.moe.routed_experts.token_dispatcher
    assert type(dispatcher) is type(original_dispatcher)
    assert (dispatcher.hidden_dim, dispatcher.num_experts, dispatcher.top_k) == (128, 16, 4)
    assert dispatcher.non_blocking_capacity_factor == 1.25


def test_deepseek_full_geometry_retains_grouped_router_and_yarn():
    source = deepseek_registry("671b", num_mtp_layers=1).model
    routed = source.rebuild_geometry(n_layers=2, n_dense_layers=0, num_experts=24, top_k=8)
    router = routed.layers[0].moe.router
    assert (router.num_expert_groups, router.num_limited_groups) == (8, 4)
    assert routed.layers[0].attention.rope.scaling == "yarn"
    assert routed.layers[0].attention.indexer.rope.rope_factor == 40
    assert routed.layers[0].attention_norm.eps == 1e-6
    with pytest.raises(ValueError, match="divisible by 8 router groups"):
        routed.rebuild_geometry(num_experts=22)
    with pytest.raises(ValueError, match="selected router groups"):
        routed.rebuild_geometry(num_experts=16, top_k=9)
    with pytest.raises(ValueError, match=r"only available for GLM-5\.2"):
        routed.rebuild_geometry(index_share_pattern=(1, 0))

    dense = source.rebuild_geometry(n_layers=2)
    assert dense.geometry.n_dense_layers == 2
    assert all(block.moe is None for block in dense.layers)
    assert dense.mtp_layers[0].moe is None
    assert dense.mtp_layers[0].attention.indexer is not None


def test_glm_index_pattern_follows_explicit_owners_and_keeps_mtp_independent():
    original = glm_registry("full", num_mtp_layers=1).model
    shortened = original.rebuild_geometry(n_layers=2)
    assert shortened.geometry.n_dense_layers == 2
    assert shortened.geometry.index_share_pattern == (1, 1)
    assert all(block.moe is None for block in shortened.layers)
    assert shortened.mtp_layers[0].moe is not None

    custom = original.rebuild_geometry(n_layers=4, index_share_pattern=(1, 0, 1, 0))
    owners = [i for i, layer in enumerate(custom.layers) if layer.attention.indexer is not None]
    assert owners == [0, 2]
    assert custom.layers[-1].attention.inner_attention.indexer_loss is None
    assert custom.mtp_layers[0].attention.indexer is not custom.layers[2].attention.indexer
    assert custom.mtp_layers[0].attention.inner_attention.indexer_loss is not None
    assert custom.rebuild_geometry(n_layers=7).geometry.index_share_pattern == (1, 1, 1, 0, 0, 0, 1)
    with pytest.raises(ValueError, match="one entry for each main layer"):
        shortened.rebuild_geometry(index_share_pattern=(1,))
    with pytest.raises(ValueError, match="begin with Full"):
        shortened.rebuild_geometry(index_share_pattern=(0, 1))
    with pytest.raises(ValueError, match="begin with Full"):
        shortened.rebuild_geometry(index_share_pattern=(1, True))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"n_layers": 0}, "n_layers"),
        ({"n_heads": True}, "n_heads"),
        ({"n_dense_layers": 3}, "n_dense_layers"),
        ({"num_shared_experts": -1}, "num_shared_experts"),
        ({"route_norm": 1}, "route_norm"),
        ({"route_scale": float("inf")}, "route_scale"),
        ({"top_k": 9}, "top_k"),
        ({"index_head_dim": 17}, "power of two"),
        ({"qk_rope_head_dim": 7}, "qk_rope_head_dim"),
        ({"qk_rope_head_dim": 18}, "qk_rope_head_dim"),
    ],
)
def test_geometry_rejects_invalid_values(overrides, message):
    config = deepseek_registry("smoke").model
    with pytest.raises(ValueError, match=message):
        config.rebuild_geometry(**overrides)
