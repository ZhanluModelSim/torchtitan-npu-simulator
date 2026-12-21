# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Text and multimodal model structure, routing and recipe configuration."""

import dataclasses
import importlib

import pytest
import torch
import torch.nn as nn
import torch_remat
from torchtitan.components.data import GrainDataLoader
from torchtitan.config.parallelism import ParallelismConfig

from tests.unit_tests.models.mtp_test_utils import build_cpu_model
from torchtitan_npu.models.deepseek_v4_1.model import (
    DeepSeekV41Model,
    DeepSeekV41MultimodalModel,
    DeepSeekV41TransformerBlock,
)


@pytest.fixture(scope="module")
def registry():
    return importlib.import_module("torchtitan_npu.models.deepseek_v4_1.flavors")


@pytest.fixture(scope="module")
def recipes():
    return importlib.import_module("torchtitan_npu_recipes.tests.models.deepseek_v4_1")


def _flavors(registry):
    return {
        "text": registry.build_model_config("deepseek_v4_1_debugmodel_text"),
        "multimodal": registry.build_model_config("deepseek_v4_1_debugmodel"),
    }


def test_only_the_multimodal_half_carries_vision_parameters(registry):
    """`bias_vl` and the vision widths are the vision half's, not the text half's.

    The block itself declares no modality: it takes an ``image_mask`` and defaults it to
    ``None``, which is what a text-only forward passes, so a per-layer enable flag would
    be a second way to say what the argument already says.
    """
    text, multimodal = _flavors(registry).values()
    assert not any(layer.feed_forward.router.vision_enabled for layer in text.layers)
    assert all(layer.feed_forward.router.vision_enabled for layer in multimodal.layers)
    assert "vision_enabled" not in {field.name for field in dataclasses.fields(DeepSeekV41TransformerBlock.Config)}
    assert not hasattr(text, "vision_encoder")
    assert multimodal.vision_encoder.dim == 128


def test_multimodal_rejects_context_parallel(registry, recipes):
    parallelism = ParallelismConfig(context_parallel_degree=2)
    config = registry.build_model_config("deepseek_v4_1_debugmodel", parallelism=parallelism, seq_len=512)
    with torch.device("meta"):
        model = config.build()
    with pytest.raises(NotImplementedError, match="TP=CP=PP=1"):
        model.parallelize(parallelism=parallelism)


def test_text_recipe_builds_the_text_stack_and_loader(recipes):
    """The text flavor constructor pairs the text model with the text loader and its alignment."""
    trainer = recipes._make_trainer_config("deepseek_v4_1_debugmodel_text")
    assert isinstance(trainer.model, DeepSeekV41Model.Config)
    assert not isinstance(trainer.model, DeepSeekV41MultimodalModel.Config)
    assert type(trainer.dataloader).__name__ == "Config"
    assert isinstance(trainer.dataloader, GrainDataLoader.Config)
    assert trainer.dataloader.dataset.dataset.processor.per_doc_alignment == 2

    multimodal = recipes.deepseek_v4_1_debugmodel_multimodal()
    assert isinstance(multimodal.model, DeepSeekV41MultimodalModel.Config)
    assert multimodal.dataloader.dataset.processor.per_doc_alignment == 2


@pytest.mark.parametrize(
    ("flavor", "multimodal"),
    [
        ("deepseek_v4_1_debugmodel", True),
        ("deepseek_v4_1_debugmodel_text", False),
        ("deepseek_v4_1_flash_40layers_16experts_vision", True),
        ("deepseek_v4_1_flash_40layers_16experts_text", False),
        ("deepseek_v4_1_flash_40layers_24experts_multimodal", True),
        ("deepseek_v4_1_flash_40layers_24experts_text", False),
    ],
)
def test_every_registered_flavor_declares_its_modality(registry, flavor, multimodal):
    """A flavor name and the class it builds cannot drift apart silently."""
    assert flavor in registry.MODEL_FLAVORS, sorted(registry.MODEL_FLAVORS)
    config = registry.MODEL_FLAVORS[flavor]()
    assert isinstance(config, DeepSeekV41MultimodalModel.Config) is multimodal, flavor
    assert ("_text" in flavor) is not multimodal, flavor


_FLASH_FLAVORS = {
    (16, "multimodal"): "deepseek_v4_1_flash_40layers_16experts_vision",
    (16, "text"): "deepseek_v4_1_flash_40layers_16experts_text",
    (24, "multimodal"): "deepseek_v4_1_flash_40layers_24experts_multimodal",
    (24, "text"): "deepseek_v4_1_flash_40layers_24experts_text",
}


@pytest.mark.parametrize("num_experts", [16, 24], ids=["16experts", "24experts"])
@pytest.mark.parametrize("modality", ["multimodal", "text"])
def test_flash_recipe_sets_expert_count_in_every_layer(registry, num_experts, modality):
    config = registry.MODEL_FLAVORS[_FLASH_FLAVORS[num_experts, modality]]()

    assert len(config.layers) == 40
    assert isinstance(config, DeepSeekV41MultimodalModel.Config) is (modality == "multimodal")
    for layer in config.layers:
        assert layer.feed_forward.num_experts == num_experts
        assert layer.feed_forward.router.num_experts == num_experts
        assert layer.feed_forward.router.gate.out_features == num_experts
        assert layer.feed_forward.routed_experts.w13.group_size == num_experts
        assert layer.feed_forward.routed_experts.w2.group_size == num_experts


class _RecordedHooks(nn.Module):
    """Stands in for a text model during ``parallelize``.

    Deliberately *not* a :class:`DeepSeekV41MultimodalModel`: a text stack cannot satisfy
    the multimodal branch, so the hooks must never be reached.  An ``nn.Module`` because
    the sharding validation walks the model it is handed.
    """

    def __init__(self):
        super().__init__()
        self.calls: list[str] = []
        # The sharding validation walks the decoder layers, so the stand-in needs the
        # attribute even though it has none of its own.
        self.layers = nn.ModuleDict()

    def apply_activation_checkpointing_extensions(self, policy) -> None:
        self.calls.append("ac")

    def apply_fsdp_extensions(self, **kwargs) -> None:
        self.calls.append("fsdp")


@pytest.fixture
def parallelize_deps(monkeypatch):
    """Neutralize the distributed half of ``parallelize_deepseek_v4_1``.

    The model-side dispatch is what is under test, so everything needing a real process
    group is replaced; ``isinstance`` on the model class is what decides the hooks.
    """
    from unittest.mock import Mock

    from torchtitan_npu.models.deepseek_v4_1 import parallelize as par

    # ``apply_activation_checkpointing`` is left real: the policy walk is cheap on a CPU
    # model, and it is the function whose dispatch is under test.
    for name in ("_shard_engram_tables", "apply_fsdp_to_decoder"):
        monkeypatch.setattr(par, name, Mock(name=name, return_value=set()))
    monkeypatch.setattr(par, "resolve_fsdp_mesh", lambda context: (None, ()))
    monkeypatch.setattr(par, "resolve_sparse_fsdp_mesh", lambda context: (None, ()))
    parallel_dims = Mock()
    parallel_dims.ep = 1
    parallel_dims.ep_enabled = False
    parallel_dims.pp_enabled = False
    parallel_dims.get_mesh.return_value = Mock()
    return par, parallel_dims


def test_parallelize_never_asks_the_text_stack_for_the_hooks(registry, recipes, parallelize_deps):
    """A text run reaches both dispatch points without the hooks existing.

    A stand-in that is deliberately *not* the multimodal class exercises the same branch
    a real text model takes; if the dispatch regressed to an unconditional call this
    raises ``AttributeError`` instead of passing.
    """
    par, parallel_dims = parallelize_deps
    model = _RecordedHooks()
    trainer = recipes._make_trainer_config("deepseek_v4_1_debugmodel_text")
    par.apply_deepseek_v4_1_fsdp(
        model,
        parallelism_context=parallel_dims,
        training=trainer.training,
        parallelism=trainer.parallelism,
    )
    assert model.calls == []


def test_multimodal_parallelize_wraps_each_vision_block_before_fsdp(monkeypatch, recipes, single_rank_spmd):
    trainer = recipes.deepseek_v4_1_debugmodel_multimodal()
    model = build_cpu_model(trainer.model)
    wrapped = {}
    original_checkpoint = torch_remat.checkpoint

    def record_checkpoint(*, region_name, **kwargs):
        checkpoint = original_checkpoint(region_name=region_name, **kwargs)

        def wrap(forward):
            wrapped[region_name] = checkpoint(forward)
            return wrapped[region_name]

        return wrap

    events: list[str] = []
    original_parallelize_inner = model._parallelize

    def record_parallelize(ctx):
        events.append("parallelize")
        return original_parallelize_inner(ctx)

    original_ac_ext = model.apply_activation_checkpointing_extensions

    def record_ac_ext(policy, *, saved_tensors_hooks=None):
        events.append("vision_remat")
        return original_ac_ext(policy, saved_tensors_hooks=saved_tensors_hooks)

    sharded = []

    def check_vision_before_fsdp(**kwargs):
        events.append("fsdp")
        expected = {
            f"vision_encoder.blocks.{name}": block.forward
            for name, block in model.vision_encoder.blocks.named_children()
        }
        assert len(expected) == 32
        assert all(wrapped.get(name) is forward for name, forward in expected.items())
        sharded.append(model)

    monkeypatch.setattr(torch_remat, "checkpoint", record_checkpoint)
    monkeypatch.setattr(model, "_parallelize", record_parallelize)
    monkeypatch.setattr(model, "apply_activation_checkpointing_extensions", record_ac_ext)
    monkeypatch.setattr(model, "_apply_fsdp", check_vision_before_fsdp)
    result = model.parallelize(
        parallelism_context=single_rank_spmd,
        training=trainer.training,
        parallelism=trainer.parallelism,
        local_compile_regions=[],
        activation_remat=trainer.activation_remat,
        dump_folder=".",
    )
    assert result is model
    assert sharded == [model]
    assert events == ["parallelize", "vision_remat", "fsdp"]


def test_multimodal_ac_extension_validates_policy_and_warns_on_offload(monkeypatch, recipes, caplog):
    import logging

    from torchtitan.distributed.activation_remat import FullActivationRematConfig

    from torchtitan_npu.extensions.cpu_offload.activation_offload import (
        ActivationOffloadManager,
        OffloadedFullRemat,
    )

    trainer = recipes.deepseek_v4_1_debugmodel_multimodal()
    model = build_cpu_model(trainer.model)

    with pytest.raises(TypeError, match="ActivationRematConfig"):
        model.apply_activation_checkpointing_extensions(object())  # type: ignore[arg-type]

    policy = OffloadedFullRemat()
    policy.manager = ActivationOffloadManager()
    seen_hooks = []

    def record_checkpoint(*, region_name, saved_tensors_hooks=None, **kwargs):
        seen_hooks.append((region_name, saved_tensors_hooks))
        return lambda fn: fn

    monkeypatch.setattr(torch_remat, "checkpoint", record_checkpoint)
    with caplog.at_level(logging.WARNING):
        model.apply_activation_checkpointing_extensions(policy)

    assert len(seen_hooks) == 32
    assert all(hooks is None for _, hooks in seen_hooks)
    assert any("vision_encoder" in rec.message and "not yet supported" in rec.message for rec in caplog.records)

    seen_hooks.clear()

    def explicit_hooks(_block, _fqn):
        return (lambda t: t, lambda t: t)

    model.apply_activation_checkpointing_extensions(FullActivationRematConfig(), saved_tensors_hooks=explicit_hooks)
    assert len(seen_hooks) == 32
    assert all(hooks is not None for _, hooks in seen_hooks)


def test_block_compile_warns_under_unsupported_cp_and_avoids_double_compile(monkeypatch, recipes, caplog):
    import logging
    from types import SimpleNamespace

    from torchtitan_npu.config import ModelCompileConfig
    from torchtitan_npu.models.deepseek_v4_1 import model as model_module
    from torchtitan_npu.models.deepseek_v4_1 import parallelize as par

    trainer = recipes.deepseek_v4_1_debugmodel_text()
    trainer.model.block_compile = ModelCompileConfig()
    model = build_cpu_model(trainer.model)

    compile_calls = []
    monkeypatch.setattr(par, "_apply_compile_v4_1", lambda m, *, compile_config: compile_calls.append(compile_config))
    monkeypatch.setattr(par, "apply_deepseek_v4_1_fsdp", lambda m, **kwargs: None)
    monkeypatch.setattr(model_module, "compiles_under_cp", lambda ctx: False)

    with caplog.at_level(logging.WARNING):
        model._apply_fsdp(
            parallelism_context=SimpleNamespace(cp=2),
            training=trainer.training,
            parallelism=trainer.parallelism,
        )
    assert compile_calls == []
    assert "Skipping block_compile" in caplog.text

    monkeypatch.setattr(model_module, "compiles_under_cp", lambda ctx: True)
    model._apply_fsdp(
        parallelism_context=SimpleNamespace(cp=1),
        training=trainer.training,
        parallelism=trainer.parallelism,
    )
    model._apply_fsdp(
        parallelism_context=SimpleNamespace(cp=1),
        training=trainer.training,
        parallelism=trainer.parallelism,
    )
    assert len(compile_calls) == 1


def test_apply_compile_v41_detects_round_robin_with_dense_layers_and_upstream_router(monkeypatch):
    from types import SimpleNamespace

    from torchtitan.models.common.moe import RoundRobinTokenChoiceTopKRouter

    from torchtitan_npu.config import ModelCompileConfig
    from torchtitan_npu.models.deepseek_v4_1 import parallelize as par
    from torchtitan_npu.override.common import token_dispatcher as td_override

    compile_kwargs = []

    class _FakeBlock(nn.Module):
        def __init__(self, router=None):
            super().__init__()
            self.feed_forward = SimpleNamespace() if router is None else SimpleNamespace(router=router)

        def compile(self, **kwargs):
            compile_kwargs.append(kwargs)

    dense_block = _FakeBlock(router=None)
    moe_block = _FakeBlock(router=object.__new__(RoundRobinTokenChoiceTopKRouter))
    fake_model = SimpleNamespace(layers=nn.ModuleDict({"0": dense_block, "1": moe_block}))

    eager_flags = []
    monkeypatch.setattr(par, "configure_model_compile", lambda: None)
    monkeypatch.setattr(
        td_override,
        "configure_dispatchers_for_compile",
        lambda _model, *, eager_all_to_all: eager_flags.append(eager_all_to_all),
    )

    par._apply_compile_v4_1(fake_model, compile_config=ModelCompileConfig(backend="inductor", fullgraph=True))

    assert eager_flags == [False]
    assert len(compile_kwargs) == 2
    assert all(call["fullgraph"] is True for call in compile_kwargs)
