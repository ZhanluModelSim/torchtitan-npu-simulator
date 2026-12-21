# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU contract tests verifying DeepSeek-V4 and V4.1 recipe ``override.imports``.

Covers the 10 runnable DeepSeek-V4 / V4.1 recipe modules under ``torchtitan_npu_recipes``.
Modules gated on optional dependencies or mandatory cluster env vars are intentionally
outside ``_RECIPE_MODULES``:
- ``torchtitan_npu_recipes.torchft.deepseek_v4`` and
  ``torchtitan_npu_recipes.tests.torchft.deepseek_v4`` (require optional ``torchft`` package)
- ``torchtitan_npu_recipes.models.deepseek_v4_1_packed_64k`` (requires ``HF_ASSETS_PATH`` /
  ``EXPERT_PLACEMENT_PATH`` env vars at construction time)
"""

from __future__ import annotations

import importlib
import inspect
from itertools import count

import pytest
import torch
from torchtitan.config import Configurable, apply_overrides

_RECIPE_MODULES = (
    "torchtitan_npu_recipes.models.deepseek_v4",
    "torchtitan_npu_recipes.models.deepseek_v4_1",
    "torchtitan_npu_recipes.graph_trainer.deepseek_v4",
    "torchtitan_npu_recipes.graph_trainer.deepseek_v4_1",
    "torchtitan_npu_recipes.tests.ci.deepseek_v4",
    "torchtitan_npu_recipes.tests.ci.deepseek_v4_1",
    "torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4",
    "torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4_1",
    "torchtitan_npu_recipes.tests.models.deepseek_v4",
    "torchtitan_npu_recipes.tests.models.deepseek_v4_1",
)

# Recipes gated on deferred CP migration or mandatory external dataset/asset env vars.
_SKIPPED_RECIPES = frozenset(
    {
        ("torchtitan_npu_recipes.tests.ci.deepseek_v4", "deepseek_v4_flash_cp"),
        ("torchtitan_npu_recipes.tests.ci.deepseek_v4", "deepseek_v4_flash_cp_cpt"),
        ("torchtitan_npu_recipes.tests.ci.deepseek_v4_1", "deepseek_v4_1_debugmodel_multimodal_sft"),
        ("torchtitan_npu_recipes.tests.ci.deepseek_v4_1", "dsv41_multimodal_sft_reference_ep2_fsdp2"),
    }
)

# Public non-zero-arg helpers living alongside zero-arg recipe factories in these modules.
_NON_ZERO_ARG_PUBLIC_HELPERS = frozenset(
    {
        ("torchtitan_npu_recipes.tests.ci.deepseek_v4_1", "lora_rope_workaround"),
        ("torchtitan_npu_recipes.tests.models.deepseek_v4_1", "deepseek_v4_1_flash_4layers_24experts_text_a5"),
    }
)

# Ratchet baseline of recipes whose shared override lists include entries that do not match
# any node on that specific variant:
# - Text-only V4.1 recipes inherit ``common.rope.asc_half_rotation`` from ``_flash_overrides``
#   even though ``HalfRotation.Config`` only exists in the vision tower.
# - LoRA recipes wrap frozen modules into ``Frozen*`` Config subclasses, which do not match
#   ``exact=True`` overrides (``token_dispatcher.asc``, ``mhc.asc_hc_{pre,post}``).
# Exact-equality checking prevents any new silent no-op and forces shrinking this table when
# upstream recipes/overrides fix these mismatches.
_KNOWN_UNMATCHED_OVERRIDES: dict[tuple[str, str], frozenset[str]] = {
    ("torchtitan_npu_recipes.models.deepseek_v4", "deepseek_v4_flash_lora_4k_a3"): frozenset(
        {
            "torchtitan_npu.override.common.token_dispatcher.asc",
            "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_post",
            "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_pre",
        }
    ),
    ("torchtitan_npu_recipes.models.deepseek_v4_1", "deepseek_v4_1_flash_lora_4k_a3"): frozenset(
        {
            "torchtitan_npu.override.common.rope.asc_half_rotation",
            "torchtitan_npu.override.common.token_dispatcher.asc",
            "torchtitan_npu.override.deepseek_v4_1.mhc.asc_hc_post",
        }
    ),
    (
        "torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4_1",
        "graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a3",
    ): frozenset({"torchtitan_npu.override.common.rope.asc_half_rotation"}),
    (
        "torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4_1",
        "graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a3_hmc_megamoe",
    ): frozenset({"torchtitan_npu.override.common.rope.asc_half_rotation"}),
    (
        "torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4_1",
        "graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a5",
    ): frozenset({"torchtitan_npu.override.common.rope.asc_half_rotation"}),
    (
        "torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4_1",
        "graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a5_hmc_megamoe",
    ): frozenset({"torchtitan_npu.override.common.rope.asc_half_rotation"}),
    (
        "torchtitan_npu_recipes.tests.models.deepseek_v4_1",
        "deepseek_v4_1_flash_40layers_16experts_text",
    ): frozenset({"torchtitan_npu.override.common.rope.asc_half_rotation"}),
    (
        "torchtitan_npu_recipes.tests.models.deepseek_v4_1",
        "deepseek_v4_1_flash_40layers_16experts_text_hmc_megamoe",
    ): frozenset({"torchtitan_npu.override.common.rope.asc_half_rotation"}),
    (
        "torchtitan_npu_recipes.tests.models.deepseek_v4_1",
        "deepseek_v4_1_flash_40layers_16experts_text_mega_moe",
    ): frozenset({"torchtitan_npu.override.common.rope.asc_half_rotation"}),
    (
        "torchtitan_npu_recipes.tests.models.deepseek_v4_1",
        "deepseek_v4_1_flash_40layers_24experts_text_bf16_a5_hmc_megamoe",
    ): frozenset({"torchtitan_npu.override.common.rope.asc_half_rotation"}),
}

_PREMIX_SCHEMA = (
    "mhc_pre_sinkhorn(Tensor x, Tensor phi, Tensor alpha, Tensor bias, "
    "int hcMult, int numIters, float hcEps, float normEps, bool outFlag, "
    "Tensor? pre_mix=None, *, bool enable_hf32=True) -> "
    "(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
)
_PREMIX_NAMESPACES = count()


_RecipeKey = tuple[str, str]


def _discover_public_functions() -> tuple[list[_RecipeKey], set[_RecipeKey], list[tuple[str, str, list[str]]]]:
    discovered: list[tuple[str, str]] = []
    all_public: set[tuple[str, str]] = set()
    unexpected_required: list[tuple[str, str, list[str]]] = []
    for mod_name in _RECIPE_MODULES:
        mod = importlib.import_module(mod_name)
        for fn_name, obj in inspect.getmembers(mod, inspect.isfunction):
            if obj.__module__ != mod_name or fn_name.startswith("_"):
                continue
            key = (mod_name, fn_name)
            all_public.add(key)
            if key in _SKIPPED_RECIPES or key in _NON_ZERO_ARG_PUBLIC_HELPERS:
                continue
            sig = inspect.signature(obj)
            required = [
                param.name
                for param in sig.parameters.values()
                if param.default is inspect.Parameter.empty
                and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            ]
            if required:
                unexpected_required.append((mod_name, fn_name, required))
                continue
            discovered.append(key)
    return discovered, all_public, unexpected_required


def _installed_override_config_types(config: Configurable.Config) -> set[str]:
    return {
        f"{type(node).__module__}.{type(node).__qualname__}"
        for _, node, _, _ in config.traverse(Configurable.Config, recurse=True)
        if type(node).__module__.startswith("torchtitan_npu.override.")
    }


def _replaced_override_targets(replacements: list[str]) -> set[str]:
    return {line.split(": ", 1)[0].removeprefix("[Override] ") for line in replacements}


@pytest.fixture(scope="module")
def premix_capable_cann_ops():
    """Provide the V4.1 premix op surface locally without mutating shared ``conftest``."""
    namespace = f"torchtitan_npu_test_recipe_premix_{next(_PREMIX_NAMESPACES)}"
    lib = torch.library.Library(namespace, "FRAGMENT")
    lib.define(_PREMIX_SCHEMA)
    premix_op = getattr(torch.ops, namespace).mhc_pre_sinkhorn
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.ops.cann_ops_transformer, "mhc_pre_sinkhorn", premix_op)
        patch.setattr(
            torch.ops.cann_ops_transformer,
            "mhc_pre_sinkhorn_backward_v2",
            lambda *args, **kwargs: None,
            raising=False,
        )
        yield lib


_ALL_DEEPSEEK_RECIPES, _ALL_PUBLIC_FUNCTIONS, _UNEXPECTED_REQUIRED_ARG_FUNCTIONS = _discover_public_functions()


def test_recipe_discovery_allowlists_stay_in_sync():
    """Fail if skipped/helper/unmatched allowlists drift or a recipe silently adds required args."""
    stale_skipped = sorted(_SKIPPED_RECIPES - _ALL_PUBLIC_FUNCTIONS)
    assert not stale_skipped, f"stale entries in _SKIPPED_RECIPES: {stale_skipped}"

    stale_helpers = sorted(_NON_ZERO_ARG_PUBLIC_HELPERS - _ALL_PUBLIC_FUNCTIONS)
    assert not stale_helpers, f"stale entries in _NON_ZERO_ARG_PUBLIC_HELPERS: {stale_helpers}"

    assert not _UNEXPECTED_REQUIRED_ARG_FUNCTIONS, (
        f"public recipe functions unexpectedly require arguments: {_UNEXPECTED_REQUIRED_ARG_FUNCTIONS}"
    )

    discovered_set = set(_ALL_DEEPSEEK_RECIPES)
    stale_unmatched = sorted(set(_KNOWN_UNMATCHED_OVERRIDES) - discovered_set)
    assert not stale_unmatched, f"stale entries in _KNOWN_UNMATCHED_OVERRIDES: {stale_unmatched}"


@pytest.mark.parametrize(
    ("module_name", "recipe_name"),
    _ALL_DEEPSEEK_RECIPES,
    ids=[f"{mod.removeprefix('torchtitan_npu_recipes.')}.{fn}" for mod, fn in _ALL_DEEPSEEK_RECIPES],
)
def test_deepseek_recipe_overrides_apply_cleanly(premix_capable_cann_ops, module_name, recipe_name):
    del premix_capable_cann_ops
    factory = getattr(importlib.import_module(module_name), recipe_name)
    cfg = factory()
    imports = list(cfg.override.imports)
    assert imports, f"{module_name}.{recipe_name} unexpectedly has empty override.imports"

    entry_names = [entry[0] if isinstance(entry, tuple) else entry for entry in imports]
    assert len(entry_names) == len(set(entry_names)), (
        f"duplicate override.imports in {module_name}.{recipe_name}: {entry_names}"
    )

    replacements = apply_overrides(cfg.override, cfg)
    replaced_targets = _replaced_override_targets(replacements)
    actual_unmatched = frozenset(entry_names) - replaced_targets
    expected_unmatched = _KNOWN_UNMATCHED_OVERRIDES.get((module_name, recipe_name), frozenset())
    assert actual_unmatched == expected_unmatched, (
        f"{module_name}.{recipe_name} unmatched override drift: "
        f"actual={sorted(actual_unmatched)}, expected={sorted(expected_unmatched)}"
    )

    installed = _installed_override_config_types(cfg)
    assert installed, f"apply_overrides installed no override Config nodes for {module_name}.{recipe_name}"


_REPRESENTATIVE_RECIPE_CONTRACTS = [
    pytest.param(
        "torchtitan_npu_recipes.models.deepseek_v4",
        "deepseek_v4_flash_cpt_4k_a5",
        {
            "torchtitan_npu.override.common.rms_norm.AscRMSNorm.Config",
            "torchtitan_npu.override.common.rope.AscComplexRoPE.Config",
            "torchtitan_npu.override.common.rope.AscPartialComplexRoPE.Config",
            "torchtitan_npu.override.common.swiglu_group.ascendc.AscSwiGLU.Config",
            "torchtitan_npu.override.common.token_dispatcher.AscDeepEPTokenDispatcher.Config",
            "torchtitan_npu.override.deepseek_v4.compressor.ascendc.AscCompressor.Config",
            "torchtitan_npu.override.deepseek_v4.lightning_indexer.ascendc.AscInnerIndexer.Config",
            "torchtitan_npu.override.deepseek_v4.mhc.ascendc.AscHcPost.Config",
            "torchtitan_npu.override.deepseek_v4.mhc.ascendc.AscHcPre.Config",
            "torchtitan_npu.override.deepseek_v4.sparse_attn.ascendc.AscCompressedSparseInnerAttention.Config",
        },
        id="v4_cpt_4k_a5",
    ),
    pytest.param(
        "torchtitan_npu_recipes.models.deepseek_v4",
        "deepseek_v4_flash_cpt_4k_a3",
        {
            "torchtitan_npu.override.common.optimizer.OptimizerStateSwapContainer.Config",
            "torchtitan_npu.override.common.rms_norm.AscRMSNorm.Config",
            "torchtitan_npu.override.common.rope.AscComplexRoPE.Config",
            "torchtitan_npu.override.common.token_dispatcher.AscAllToAllTokenDispatcher.Config",
            "torchtitan_npu.override.deepseek_v4.lightning_indexer.ascendc.AscInnerIndexer.Config",
            "torchtitan_npu.override.deepseek_v4.mhc.ascendc.AscHcPost.Config",
            "torchtitan_npu.override.deepseek_v4.mhc.ascendc.AscHcPre.Config",
            "torchtitan_npu.override.deepseek_v4.sparse_attn.ascendc.AscCompressedSparseInnerAttention.Config",
        },
        id="v4_cpt_4k_a3",
    ),
    pytest.param(
        "torchtitan_npu_recipes.models.deepseek_v4_1",
        "deepseek_v4_1_flash_cpt_4k_a5",
        {
            "torchtitan_npu.override.common.optimizer.HostSparseOptimizerStateSwapContainer.Config",
            "torchtitan_npu.override.common.rms_norm.AscRMSNorm.Config",
            "torchtitan_npu.override.common.rope.AscHalfRotation.Config",
            "torchtitan_npu.override.common.rope.AscPartialComplexRoPE.Config",
            "torchtitan_npu.override.common.swiglu_group.ascendc.AscSwiGLU.Config",
            "torchtitan_npu.override.common.token_dispatcher.AscAllToAllTokenDispatcher.Config",
            "torchtitan_npu.override.deepseek_v4_1.lightning_indexer.ascendc.AscInnerIndexer.Config",
            "torchtitan_npu.override.deepseek_v4_1.mhc.AscV41HcPost.Config",
            "torchtitan_npu.override.deepseek_v4_1.mhc.AscV41HcPrePremix.Config",
            "torchtitan_npu.override.deepseek_v4_1.sparse_attn.ascendc.AscV41SparseAttention.Config",
        },
        id="v41_cpt_4k_a5",
    ),
    pytest.param(
        "torchtitan_npu_recipes.models.deepseek_v4_1",
        "deepseek_v4_1_flash_cpt_4k_a3",
        {
            "torchtitan_npu.override.common.optimizer.HostSparseOptimizerStateSwapContainer.Config",
            "torchtitan_npu.override.common.rms_norm.AscRMSNorm.Config",
            "torchtitan_npu.override.common.rope.AscComplexRoPE.Config",
            "torchtitan_npu.override.common.rope.AscHalfRotation.Config",
            "torchtitan_npu.override.common.token_dispatcher.AscAllToAllTokenDispatcher.Config",
            "torchtitan_npu.override.deepseek_v4_1.mhc.AscV41HcPost.Config",
        },
        id="v41_cpt_4k_a3",
    ),
    pytest.param(
        "torchtitan_npu_recipes.tests.models.deepseek_v4",
        "deepseek_v4_flash_43layers_16experts_mega_moe_bf16",
        {
            "torchtitan_npu.override.common.mega_moe.MegaMoE.Config",
            "torchtitan_npu.override.common.mega_moe.MegaMoECompute.Config",
            "torchtitan_npu.override.common.optimizer.OptimizerStateSwapContainer.Config",
            "torchtitan_npu.override.common.rms_norm.AscRMSNorm.Config",
            "torchtitan_npu.override.common.rope.AscComplexRoPE.Config",
            "torchtitan_npu.override.deepseek_v4.lightning_indexer.ascendc.AscInnerIndexer.Config",
            "torchtitan_npu.override.deepseek_v4.mhc.ascendc.AscHcPost.Config",
            "torchtitan_npu.override.deepseek_v4.mhc.ascendc.AscHcPre.Config",
            "torchtitan_npu.override.deepseek_v4.sparse_attn.ascendc.AscCompressedSparseInnerAttention.Config",
        },
        id="v4_mega_moe_bf16",
    ),
    pytest.param(
        "torchtitan_npu_recipes.tests.models.deepseek_v4_1",
        "deepseek_v4_1_flash_40layers_24experts_text_bf16_a5_hmc_megamoe",
        {
            "torchtitan_npu.override.common.hmc_megamoe.MegaMoeRoutedExperts.Config",
            "torchtitan_npu.override.common.optimizer.HostSparseOptimizerStateSwapContainer.Config",
            "torchtitan_npu.override.common.rms_norm.AscRMSNorm.Config",
            "torchtitan_npu.override.common.rope.AscPartialComplexRoPE.Config",
            "torchtitan_npu.override.common.swiglu_group.ascendc.AscSwiGLU.Config",
            "torchtitan_npu.override.deepseek_v4_1.lightning_indexer.ascendc.AscInnerIndexer.Config",
            "torchtitan_npu.override.deepseek_v4_1.mhc.AscV41HcPost.Config",
            "torchtitan_npu.override.deepseek_v4_1.mhc.AscV41HcPrePremix.Config",
            "torchtitan_npu.override.deepseek_v4_1.sparse_attn.ascendc.AscV41SparseAttention.Config",
        },
        id="v41_text_a5_hmc_megamoe",
    ),
]


@pytest.mark.parametrize(
    ("module_name", "recipe_name", "expected_types"),
    _REPRESENTATIVE_RECIPE_CONTRACTS,
)
def test_representative_recipes_install_expected_override_nodes(
    premix_capable_cann_ops,
    module_name,
    recipe_name,
    expected_types,
):
    del premix_capable_cann_ops
    cfg = getattr(importlib.import_module(module_name), recipe_name)()
    apply_overrides(cfg.override, cfg)

    assert _installed_override_config_types(cfg) == expected_types


_KWARGS_OVERRIDE_CONTRACTS = [
    pytest.param(
        "torchtitan_npu_recipes.tests.models.deepseek_v4",
        "deepseek_v4_flash_1p_2k",
        "torchtitan_npu.override.deepseek_v4.sparse_attn.ascendc.AscCompressedSparseInnerAttention.Config",
        {"num_heads": 16, "index_num_heads": 8},
        id="v4_1p_2k_sparse_attn_kwargs",
    ),
    pytest.param(
        "torchtitan_npu_recipes.tests.models.deepseek_v4",
        "deepseek_v4_flash_43layers_16experts_mega_moe_bf16",
        "torchtitan_npu.override.common.mega_moe.MegaMoE.Config",
        {"num_max_tokens_per_rank": 4096},
        id="v4_mega_moe_capacity_kwargs",
    ),
    pytest.param(
        "torchtitan_npu_recipes.tests.models.deepseek_v4_1",
        "deepseek_v4_1_flash_40layers_16experts_text_mega_moe",
        "torchtitan_npu.override.common.mega_moe.MegaMoE.Config",
        {"num_max_tokens_per_rank": 2048},
        id="v41_mega_moe_capacity_kwargs",
    ),
]


@pytest.mark.parametrize(
    ("module_name", "recipe_name", "target_config_type", "expected_attrs"),
    _KWARGS_OVERRIDE_CONTRACTS,
)
def test_parameterized_override_imports_propagate_kwargs(
    premix_capable_cann_ops,
    module_name,
    recipe_name,
    target_config_type,
    expected_attrs,
):
    """Tuple override entries with kwargs must apply parsed field values onto replaced nodes."""
    del premix_capable_cann_ops
    cfg = getattr(importlib.import_module(module_name), recipe_name)()
    apply_overrides(cfg.override, cfg)

    matched = [
        node
        for _, node, _, _ in cfg.traverse(Configurable.Config, recurse=True)
        if f"{type(node).__module__}.{type(node).__qualname__}" == target_config_type
    ]
    assert matched, f"missing {target_config_type} nodes after apply_overrides on {module_name}.{recipe_name}"
    for attr_name, expected_value in expected_attrs.items():
        actual_values = {getattr(node, attr_name) for node in matched}
        assert actual_values == {expected_value}, (
            f"{module_name}.{recipe_name} {target_config_type}.{attr_name}: "
            f"expected {{{expected_value!r}}}, got {actual_values!r}"
        )
