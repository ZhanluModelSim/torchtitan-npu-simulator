# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Text and multimodal model structure, routing and recipe configuration."""

import dataclasses
import importlib

import pytest
import spmd_types as spmd
import torch
import torch.nn as nn
from torchtitan.components.data import GrainDataLoader
from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.decoder_sharding import dense_activation_placement, dense_param_placement
from torchtitan.models.common.multimodal import MultimodalModel

from tests.unit_tests.models.mtp_test_utils import build_cpu_model
from torchtitan_npu.models.deepseek_v4_1.model import (
    DeepSeekV41Model,
    DeepSeekV41MultimodalModel,
    DeepSeekV41TransformerBlock,
)
from torchtitan_npu.models.deepseek_v4_1.vision.data import DeepSeekVisionProcessor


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
    assert issubclass(DeepSeekV41MultimodalModel, MultimodalModel)
    assert DeepSeekV41MultimodalModel.multimodal_encoder_fqns == ("vision_encoder", "aligner")


def test_image_special_embeddings_are_explicitly_replicated(registry):
    config = registry.build_model_config("deepseek_v4_1_debugmodel")
    sharding = config.image_special_embeddings.sharding_config
    assert sharding is not None
    assert set(sharding.state_shardings) == {"weight"}
    assert sharding.state_shardings["weight"] == dense_param_placement(tp=spmd.R)


def test_multimodal_accepts_context_parallel(registry, monkeypatch):
    from torchtitan.config.configs import TrainingConfig
    from torchtitan.models.common.attention.cp_attention import CPInnerAttention

    from torchtitan_npu.models.deepseek_v4_1.parallelize import validate_deepseek_v4_1_parallelism
    from torchtitan_npu.override.deepseek_v4 import context_parallel as cp_module
    from torchtitan_npu.override.deepseek_v4.context_parallel import (
        _V41DocumentCPModel,
        _V41MultimodalDocumentCPModel,
        configure_context_parallel,
    )

    parallelism = ParallelismConfig(context_parallel_degree=2)
    config = registry.build_model_config("deepseek_v4_1_debugmodel", parallelism=parallelism, seq_len=512)
    with pytest.raises(ValueError, match="document CP model config"):
        validate_deepseek_v4_1_parallelism(config, training=TrainingConfig(), parallelism=parallelism)
    # Keep the Engram layer and trim the model so the transformed model builds
    # quickly on CPU for the history-path assertions below.
    config.layers = config.layers[:2]
    config.n_layers = len(config.layers)
    config.compress_ratios = config.compress_ratios[: config.n_layers]
    config.kv_source_layers = tuple(i for i in config.kv_source_layers if i < config.n_layers)
    config.index_source_layers = tuple(i for i in config.index_source_layers if i < config.n_layers)
    config.candidate_source_layer = -1
    transformed = configure_context_parallel(config, parallelism)
    validate_deepseek_v4_1_parallelism(transformed, training=TrainingConfig(), parallelism=parallelism)
    assert type(transformed) is _V41MultimodalDocumentCPModel.Config
    assert isinstance(transformed, DeepSeekV41MultimodalModel.Config)
    assert isinstance(transformed, _V41DocumentCPModel.Config)
    assert all(isinstance(layer.attention.inner_attention, CPInnerAttention.Config) for layer in transformed.layers)
    assert transformed.vision_encoder is config.vision_encoder

    model = transformed.build()
    model.init_states(buffer_device=torch.device("cpu"))
    assert model.engram_history_size == 3
    assert model._engram_table().pad_id == 2

    base = 129280
    special_tokens = {
        "image_id": base,
        "vision_start_id": base + 1,
        "vision_end_id": base + 2,
        "image_newline_id": base + 3,
    }
    tokens = torch.tensor([4, 5, base, base + 1, 8, base + 2, 10, 11, base + 3, 99999], dtype=torch.int64)
    padding_mask = torch.zeros(10, dtype=torch.bool)
    padding_mask[9] = True
    input_dict = {"input": tokens, "padding_mask": padding_mask, "special_tokens": special_tokens}
    captured = {}

    def fake_shard_documents(input_dict, input_shardings, parallelism):
        captured["history"] = input_dict["engram_token_history"]
        captured["sharding"] = input_shardings["engram_token_history"]
        return input_dict

    monkeypatch.setattr(cp_module, "_shard_documents", fake_shard_documents)
    model._cp_shard(input_dict, {}, None, parallelism)
    expected_history = torch.tensor(
        [
            [2, 2, 2],
            [4, 2, 2],
            [2, 2, 2],
            [2, 2, 2],
            [2, 2, 2],
            [2, 2, 2],
            [2, 2, 2],
            [10, 2, 2],
            [2, 2, 2],
            [2, 2, 2],
        ],
        dtype=torch.int64,
    )
    torch.testing.assert_close(captured["history"], expected_history, rtol=0, atol=0)
    assert captured["sharding"] == dense_activation_placement(tp=spmd.R, cp=spmd.S(0))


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
    assert isinstance(multimodal.dataloader, GrainDataLoader.Config)
    assert isinstance(multimodal.dataloader.collator, MultiModalCollator.Config)
    assert isinstance(multimodal.dataloader.dataset.processor, DeepSeekVisionProcessor.Config)
    assert multimodal.dataloader.dataset.processor.per_doc_alignment == 2
    assert multimodal.dataloader.collator.patch_size == 14
    assert multimodal.dataloader.collator.temporal_patch_size == 1
    assert multimodal.dataloader.collator.spatial_merge_size == 1
    assert multimodal.dataloader.collator.patch_order == "raster"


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
