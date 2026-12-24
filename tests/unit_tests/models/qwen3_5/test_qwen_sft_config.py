# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise recipe selection, CLI conversion, and override ownership together."""

import pytest
import torch
from torchtitan import config as titan_config
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.config import OverrideConfig
from torchtitan.config.manager import ConfigManager
from torchtitan.hf_datasets.text_datasets import ChatDataLoader
from torchtitan.models.common.attention import VarlenAttention

from torchtitan_npu.config import OptimizerConfig, TrainingConfig
from torchtitan_npu.models.qwen3_5 import config_registry as recipes
from torchtitan_npu.models.qwen3_5 import model_registry
from torchtitan_npu.models.qwen3_5.state_dict_adapter import Qwen35StateDictAdapter
from torchtitan_npu.override.qwen3_5.gated_delta import (
    ContextParallelGatedDeltaNet,
    TritonGatedDeltaKernel,
)
from torchtitan_npu.override.qwen3_5.varlen_attention import AscVarlenAttention

pytestmark = pytest.mark.cpu

_MODULE = "torchtitan_npu.models.qwen3_5"
_4K = "qwen35_27b_4k_sft"
_LONG = "qwen35_27b_long_text_sft"
_ASC_CP = "torchtitan_npu.override.qwen3_5.varlen_attention.asc_cp"
_GDN = "torchtitan_npu.override.qwen3_5.gated_delta"


@pytest.fixture(autouse=True)
def data_files(tmp_path, monkeypatch):
    files = (tmp_path / "one.jsonl", tmp_path / "two.jsonl")
    monkeypatch.setenv("DATA_FILES", ",".join(str(path) for path in files))
    return files


def _load(recipe, flags=(), *, module=_MODULE):
    return ConfigManager().parse_args(["--module", module, "--config", recipe, *flags])


def _attention_configs(config):
    return [layer.attention.inner_attention for layer in config.model_spec.model.layers if layer.attention is not None]


def _delta_configs(config):
    return [layer.delta_net for layer in config.model_spec.model.layers if layer.delta_net is not None]


@pytest.mark.parametrize("module", [_MODULE, f"{_MODULE}.config_registry"])
def test_launcher_module_paths_use_the_same_npu_recipe(module, data_files):
    config = _load(_4K, module=module)

    assert config.model_spec.name == "qwen3_5"
    assert config.model_spec.flavor == "27B"
    assert len(config.model_spec.model.layers) == 64
    assert isinstance(config.training, TrainingConfig)
    assert isinstance(config.optimizer, OptimizerConfig)
    assert isinstance(config.dataloader, ChatDataLoader.Config)
    assert config.dataloader.load_dataset_kwargs["data_files"] == ",".join(str(path) for path in data_files)
    assert config.training.seq_len == 4096
    assert config.training.local_batch_size == 1
    assert isinstance(config.loss, ChunkedLossWrapper.Config)
    assert config.parallelism.context_parallel_degree == 1


def test_long_recipe_config_preserves_source_files_and_default_cp_layout(data_files):
    config = _load(_LONG)

    assert config.training.seq_len == 32768
    assert config.training.max_norm == 1
    assert isinstance(config.loss, ChunkedLossWrapper.Config)
    assert config.parallelism.context_parallel_degree == 4
    assert config.parallelism.context_parallel_load_balancer is None
    assert config.dataloader.load_dataset_kwargs == {"data_files": list(map(str, data_files)), "split": "train"}
    assert config.dataloader.infinite
    assert config.override.imports[-2:] == [_ASC_CP, f"{_GDN}.context_parallel"]
    assert config.checkpoint.last_save_model_only
    assert config.checkpoint.last_save_in_hf
    assert config.checkpoint.export_dtype == "bfloat16"
    assert all(type(inner) is VarlenAttention.Config for inner in _attention_configs(config))


def test_recipe_invocations_do_not_share_nested_override_and_data_lists(data_files):
    changed = recipes.qwen35_27b_long_text_sft()
    changed.override.imports.clear()
    changed.dataloader.load_dataset_kwargs["data_files"].append("other.jsonl")
    changed.training.seq_len = 128

    config = recipes.qwen35_27b_long_text_sft()

    assert config.training.seq_len == 32768
    assert config.override.imports[-2:] == [_ASC_CP, f"{_GDN}.context_parallel"]
    assert config.dataloader.load_dataset_kwargs["data_files"] == list(map(str, data_files))


def test_native_cp_overrides_address_both_hybrid_branches():
    cfg = recipes.qwen35_27b_long_text_sft()
    quadratic = len(_attention_configs(cfg))
    linear = len(_delta_configs(cfg))

    replacements = titan_config.apply_overrides(cfg.override, cfg)

    assert quadratic == 16 and linear == 48
    assert len(replacements) == quadratic + linear
    assert all(isinstance(inner, AscVarlenAttention.Config) for inner in _attention_configs(cfg))
    assert all(isinstance(delta, ContextParallelGatedDeltaNet.Config) for delta in _delta_configs(cfg))
    assert all(isinstance(delta.kernel, TritonGatedDeltaKernel.Config) for delta in _delta_configs(cfg))
    assert all((layer.attention is None) != (layer.delta_net is None) for layer in cfg.model_spec.model.layers)


def test_short_launcher_override_replaces_gdn_kernel_without_selecting_cp():
    cfg = _load(_4K, ["--override.imports", f"{_GDN}.triton"])
    attention_configs = _attention_configs(cfg)

    replacements = titan_config.apply_overrides(cfg.override, cfg)

    assert len(replacements) == 48
    assert _attention_configs(cfg) == attention_configs
    assert all(not isinstance(delta, ContextParallelGatedDeltaNet.Config) for delta in _delta_configs(cfg))
    assert all(isinstance(delta.kernel, TritonGatedDeltaKernel.Config) for delta in _delta_configs(cfg))


def test_debug_recipe_preserves_npu_adapter_with_explicit_varlen_backend():
    spec = model_registry("debugmodel", attn_backend="varlen")
    layers = spec.model.layers

    assert spec.name == "qwen3_5"
    assert spec.flavor == "debugmodel"
    assert isinstance(spec.state_dict_adapter(spec.model, None), Qwen35StateDictAdapter)
    assert any(layer.delta_net for layer in layers)
    assert any(
        layer.attention and isinstance(layer.attention.inner_attention, VarlenAttention.Config) for layer in layers
    )


@pytest.mark.parametrize("with_explicit_tokens", [False, True])
def test_text_recipe_injects_placeholder_ids_only_when_call_did_not_supply_them(monkeypatch, with_explicit_tokens):
    model = torch.nn.Identity()
    cfg = recipes.qwen35_27b_4k_sft()
    # Keep the real recipe pre-hook. Replace only the downstream parallelizer
    # and embedding boundary, so the test does not require a device mesh.
    monkeypatch.setattr(recipes, "parallelize_qwen3_5", lambda _model, **kw: _model)
    monkeypatch.setattr(model, "forward", lambda *args, **kwargs: kwargs.copy())
    cfg.model_spec.parallelize_fn(model)
    supplied = {"image_id": 11, "video_id": 12}
    kwargs = {"special_tokens": supplied} if with_explicit_tokens else {}

    actual = model(torch.zeros(1, 4, dtype=torch.long), **kwargs)

    assert actual["special_tokens"] == (supplied if with_explicit_tokens else {"image_id": -1, "video_id": -1})
    if with_explicit_tokens:
        assert actual["special_tokens"] is supplied


def test_overrides_resolve_against_each_fresh_recipe():
    cfg = recipes.qwen35_27b_long_text_sft()
    titan_config.apply_overrides(OverrideConfig(imports=[_ASC_CP]), cfg)
    other = recipes.qwen35_27b_long_text_sft()

    assert all(isinstance(inner, AscVarlenAttention.Config) for inner in _attention_configs(cfg))
    assert all(type(inner) is VarlenAttention.Config for inner in _attention_configs(other))
    assert other.model_spec is not cfg.model_spec
