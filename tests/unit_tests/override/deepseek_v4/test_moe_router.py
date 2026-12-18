# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TileLang router override capability, fallback and wiring tests."""

import contextlib
import warnings
from types import SimpleNamespace

import pytest
import torch
from torchtitan.config import OverrideConfig, apply_overrides, derive

from torchtitan_npu.models.deepseek_v4 import model_registry as deepseek_v4_model_registry
from torchtitan_npu.models.deepseek_v4_1 import model_registry
from torchtitan_npu.override.deepseek_v4 import moe_router
from torchtitan_npu.override.deepseek_v4.moe_router import (
    _MAX_FUSED_TOPK,
    _router_uses_fused_gate,
    TilelangHashRouter,
)


def _fused_gate_settings(**overrides):
    values = {
        "fused_moe_topk_gate": True,
        "hash": False,
        "score_func": "sqrtsoftplus",
        "route_norm": True,
        "num_expert_groups": None,
        "_debug_force_load_balance": False,
        "sorted_topk": True,
        "top_k": 6,
    }
    values.update(overrides)
    return values


def _fused_gate_supported(**overrides):
    return _router_uses_fused_gate(SimpleNamespace(**_fused_gate_settings(**overrides)))


def _router_config(**overrides):
    # torchtitan_npu installs the HashRouter patch before config_utils binds
    # TokenChoiceTopKRouter at module import time.
    from torchtitan.models.common.config_utils import make_router_config

    values = {
        "dim": 3,
        "num_experts": 8,
        "gate_param_init": {},
        "top_k": 2,
        "score_func": "sqrtsoftplus",
        "route_norm": True,
    }
    values.update(overrides)
    return make_router_config(**values)


def test_fused_gate_capability_accepts_supported_recipe():
    assert _fused_gate_supported()


def test_fused_gate_capability_rejects_unsupported_recipes():
    assert not _fused_gate_supported(fused_moe_topk_gate=False)
    assert not _fused_gate_supported(hash=True)
    assert not _fused_gate_supported(score_func="sigmoid")
    assert not _fused_gate_supported(route_norm=False)
    assert not _fused_gate_supported(num_expert_groups=2)
    assert not _fused_gate_supported(_debug_force_load_balance=True)
    assert not _fused_gate_supported(sorted_topk=False)
    assert not _fused_gate_supported(top_k=_MAX_FUSED_TOPK + 1)


def test_fused_gate_requires_explicit_descending_order():
    values = _fused_gate_settings()
    values.pop("sorted_topk")
    assert not _router_uses_fused_gate(SimpleNamespace(**values))


def test_fused_gate_fallback_warns_for_unsupported_recipe():
    config = _router_config(route_norm=False)
    with pytest.warns(UserWarning, match="route_norm=False"):
        derive(config, TilelangHashRouter.Config).build()


def test_fused_gate_fallback_warns_without_explicit_descending_order():
    config = _router_config()
    with pytest.warns(UserWarning, match="sorted_topk=True"):
        derive(config, TilelangHashRouter.Config).build()


def test_deepseek_v4_recipe_only_falls_back_for_explicit_descending_order():
    model = deepseek_v4_model_registry("deepseek_v4_flash_43layers_16experts").model

    apply_overrides(
        OverrideConfig(imports=["torchtitan_npu.override.deepseek_v4.moe_router.tilelang"]),
        model,
    )

    non_hash = next(layer.moe.router for layer in model.layers if not layer.moe.router.hash)
    assert isinstance(non_hash, TilelangHashRouter.Config)
    assert non_hash.route_norm is True
    assert non_hash.sorted_topk is False
    with pytest.warns(UserWarning, match="sorted_topk=True"):
        non_hash.build()


def test_fused_gate_opt_out_suppresses_fallback_warning():
    config = _router_config(route_norm=False)
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        router = derive(config, TilelangHashRouter.Config, fused_moe_topk_gate=False).build()
    assert router.fused_moe_topk_gate is False
    assert not [record for record in records if "fused_moe_topk_gate=True" in str(record.message)]


def test_tilelang_override_replaces_the_router_config():
    model = model_registry("deepseek_v4_1_debugmodel_text").model
    original = model.layers[0].moe.router

    apply_overrides(
        OverrideConfig(imports=["torchtitan_npu.override.deepseek_v4.moe_router.tilelang"]),
        model,
    )

    assert isinstance(model.layers[0].moe.router, TilelangHashRouter.Config)
    assert model.layers[0].moe.router.fused_moe_topk_gate is True
    assert original is not model.layers[0].moe.router


def test_tilelang_override_accepts_fused_gate_opt_out():
    model = model_registry("deepseek_v4_1_debugmodel_text").model

    apply_overrides(
        OverrideConfig(
            imports=[
                (
                    "torchtitan_npu.override.deepseek_v4.moe_router.tilelang",
                    {"fused_moe_topk_gate": False},
                )
            ]
        ),
        model,
    )

    router = model.layers[0].moe.router
    assert isinstance(router, TilelangHashRouter.Config)
    assert router.fused_moe_topk_gate is False


def test_tilelang_override_rejects_router_fields_outside_the_switch():
    model = model_registry("deepseek_v4_1_debugmodel_text").model

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        apply_overrides(
            OverrideConfig(
                imports=[
                    (
                        "torchtitan_npu.override.deepseek_v4.moe_router.tilelang",
                        {"sorted_topk": False},
                    )
                ]
            ),
            model,
        )


def test_fused_forward_bypasses_select_experts(monkeypatch):
    router = derive(_router_config(), TilelangHashRouter.Config, sorted_topk=True).build()
    x_bld = torch.randn(2, 3, 3, dtype=torch.float32)
    calls = []

    def fake_fused(logits, bias, image_bias, image_token_mask, num_topk, routed_scaling_factor):
        calls.append((tuple(logits.shape), num_topk, routed_scaling_factor))
        topk_idx = torch.zeros((logits.shape[0], num_topk), dtype=torch.int64)
        topk_weights = torch.ones((logits.shape[0], num_topk), dtype=torch.float32)
        scores = torch.nn.functional.softplus(logits).sqrt()
        return topk_idx, topk_weights, scores

    def fail_select_experts(*args, **kwargs):
        raise AssertionError("the fused gate must bypass the standalone topk_gate path")

    monkeypatch.setattr(moe_router, "tilelang_moe_topk_gate", fake_fused)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(router, "_select_experts", fail_select_experts)

    weights, indices, scores = router(x_bld)

    assert calls == [((6, 8), 2, 1.0)]
    assert weights.shape == (2, 3, 2)
    assert indices.shape == (2, 3, 2)
    assert scores.shape == (2, 3, 8)


def test_fused_forward_forwards_vision_bias_and_mask(monkeypatch):
    router = derive(
        _router_config(),
        TilelangHashRouter.Config,
        sorted_topk=True,
        vision_enabled=True,
    ).build()
    with torch.no_grad():
        router.bias_vl.copy_(torch.arange(router.num_experts, dtype=torch.float32))
    x_bld = torch.randn(2, 3, 3, dtype=torch.float32)
    image_mask = torch.tensor([[False, True, False], [True, False, True]])
    captured = {}

    def fake_fused(logits, bias, image_bias, image_token_mask, num_topk, routed_scaling_factor):
        captured.update(
            logits_shape=tuple(logits.shape),
            bias=bias,
            image_bias=image_bias,
            image_token_mask=image_token_mask,
        )
        return (
            torch.zeros((logits.shape[0], num_topk), dtype=torch.int64),
            torch.ones((logits.shape[0], num_topk), dtype=torch.float32),
            torch.zeros_like(logits),
        )

    monkeypatch.setattr(moe_router, "tilelang_moe_topk_gate", fake_fused)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: contextlib.nullcontext())

    router(x_bld, image_mask=image_mask)

    assert captured["logits_shape"] == (6, 8)
    assert captured["bias"] is None
    assert captured["image_bias"] is not None
    assert captured["image_bias"].shape == (router.num_experts,)
    torch.testing.assert_close(
        captured["image_bias"],
        torch.arange(router.num_experts, dtype=torch.float32),
    )
    assert captured["image_token_mask"] is not None
    assert captured["image_token_mask"].shape == (6,)
    assert torch.equal(captured["image_token_mask"], image_mask.reshape(-1))


@pytest.mark.parametrize(
    ("vision_enabled", "image_mask"),
    [
        (False, torch.tensor([[False, True], [True, False]])),
        (True, None),
    ],
    ids=["no-vision-bias", "no-image-mask"],
)
def test_fused_forward_omits_vision_arguments(monkeypatch, vision_enabled, image_mask):
    router = derive(
        _router_config(),
        TilelangHashRouter.Config,
        sorted_topk=True,
        vision_enabled=vision_enabled,
    ).build()
    x_bld = torch.randn(2, 2, 3, dtype=torch.float32)
    captured = {}

    def fake_fused(logits, bias, image_bias, image_token_mask, num_topk, routed_scaling_factor):
        captured.update(
            image_bias=image_bias,
            image_token_mask=image_token_mask,
        )
        return (
            torch.zeros((logits.shape[0], num_topk), dtype=torch.int64),
            torch.ones((logits.shape[0], num_topk), dtype=torch.float32),
            torch.zeros_like(logits),
        )

    monkeypatch.setattr(moe_router, "tilelang_moe_topk_gate", fake_fused)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: contextlib.nullcontext())

    router(x_bld, image_mask=image_mask)

    assert captured["image_bias"] is None
    assert captured["image_token_mask"] is None


def test_fused_gate_opt_out_falls_back_to_select_experts(monkeypatch):
    router = derive(
        _router_config(),
        TilelangHashRouter.Config,
        sorted_topk=True,
        fused_moe_topk_gate=False,
    ).build()
    x_bld = torch.randn(2, 3, 3, dtype=torch.float32)
    calls = []

    def fake_select_experts(scores_for_choice):
        calls.append(tuple(scores_for_choice.shape))
        return torch.zeros(
            (*scores_for_choice.shape[:-1], router.top_k),
            dtype=torch.int64,
        )

    def fail_fused(*args, **kwargs):
        raise AssertionError("the fused gate is disabled and must not run")

    monkeypatch.setattr(moe_router, "tilelang_moe_topk_gate", fail_fused)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(router, "_select_experts", fake_select_experts)

    weights, indices, scores = router(x_bld)

    assert calls == [(2, 3, 8)]
    assert weights.shape == (2, 3, 2)
    assert indices.shape == (2, 3, 2)
    assert scores.shape == (2, 3, 8)
