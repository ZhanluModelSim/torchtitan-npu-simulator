# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Resolve V4.1 example policies through the real Python configuration loader."""

from pathlib import Path

import pytest
from torchtitan.config.loader import ConfigLoader

import torchtitan_npu  # noqa: F401
from torchtitan_npu.models.deepseek_v4_1.optimizer import EngramTableOptimizerConfig

_MODULE = "torchtitan_npu_recipes.models.deepseek_v4_1"
_EAGER_MODULE = "torchtitan_npu_recipes.tests.models.deepseek_v4_1"
_GRAPH_MODULE = "torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4_1"


@pytest.fixture
def example_environment(monkeypatch):
    for name in (
        "WORLD_SIZE",
        "NGPU",
        "NNODES",
        "NODE_IPS",
        "EP",
        "CP",
        "DP_SHARD",
        "STEPS",
        "USE_GOLDEN",
        "USE_TILELANG",
        "CLI_OVERRIDES",
        "OPTIMIZER_OVERRIDES",
        "DATALOADER_OVERRIDES",
        "MHC_POST_OVERRIDE",
        "DATA_FILES",
        "DATASET_PATH",
        "HF_ASSETS_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_ASSETS_PATH", str(Path(__file__).resolve().parents[3] / "tests/assets/deepseek_v3"))
    return monkeypatch


@pytest.mark.cpu
def test_python_recipe_uses_canonical_multimodal_loader():
    from torchtitan.components.data import GrainDataLoader
    from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator

    from torchtitan_npu.models.deepseek_v4_1.vision.data import DeepSeekVisionProcessor

    config = ConfigLoader().load(["--module", _EAGER_MODULE, "--config", "deepseek_v4_1_debugmodel_multimodal"])
    assert isinstance(config.dataloader, GrainDataLoader.Config)
    assert isinstance(config.dataloader.collator, MultiModalCollator.Config)
    assert isinstance(config.dataloader.dataset.processor, DeepSeekVisionProcessor.Config)
    assert config.dataloader.collator.patch_size == 14
    assert config.dataloader.collator.temporal_patch_size == 1
    assert config.dataloader.collator.spatial_merge_size == 1
    assert config.dataloader.collator.patch_order == "raster"
    assert config.dataloader.dataset.source.path == "tests/assets/cc12m_test"


@pytest.fixture
def cpu_override_environment(example_environment):
    # CPU recipe validation exercises factories and conflict detection, not
    # the CANN JIT loader; device execution belongs to NPU smoke/ST.
    example_environment.setattr("torchtitan_npu.override.common.swiglu_group._ensure_cann_ops_loaded", lambda: None)
    # The CPU mock registers the legacy nine-argument mHC operator, so the
    # premix factory's schema probe is stubbed here as well.
    example_environment.setattr("torchtitan_npu.override.deepseek_v4_1.mhc._require_premix_operator", lambda: None)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "variant,dispatcher",
    [
        ("bf16", "asc_deepep"),
        ("bf16_moonep", "asc_moonep"),
        ("bf16_moonep_compile", "asc_moonep"),
        ("block_fp8", "asc_deepep"),
        ("block_fp8_compile", "asc_deepep"),
    ],
)
def test_24expert_recipe_selects_one_dispatcher(cpu_override_environment, variant, dispatcher):
    from torchtitan.config import apply_overrides
    from torchtitan.models.common.moe.token_dispatcher import DeepEPTokenDispatcher

    from torchtitan_npu.override.common.moonep import MoonEPRoutedExperts
    from torchtitan_npu.override.common.swiglu_group import AscSwiGLU
    from torchtitan_npu.override.common.token_dispatcher import AscDeepEPTokenDispatcher, AscMoonEPTokenDispatcher

    module = "torchtitan_npu_recipes.tests.models.deepseek_v4_1"
    name = f"deepseek_v4_1_flash_40layers_24experts_multimodal_{variant}"
    config = ConfigLoader().load(["--module", module, "--config", name])
    prefix = "torchtitan_npu.override.common.token_dispatcher."
    paths = [entry if isinstance(entry, str) else entry[0] for entry in config.override.imports]
    assert [path for path in paths if path.startswith(prefix)] == [prefix + dispatcher]

    is_moonep = dispatcher == "asc_moonep"
    if is_moonep:
        assert not config.extension.quantization.enable_quantized_training
        assert (config.model.block_compile is not None) == variant.endswith("_compile")
    if variant == "bf16_moonep_compile":
        assert config.model.block_compile.backend == "inductor"
        assert config.training.steps == 10
        assert not config.extension.quantization.enable_mxfp4_qat
        assert config.extension.quantization.all_to_all_quant_format is None
    assert len(config.model.layers) == 40
    for layer in config.model.layers:
        experts = layer.feed_forward.routed_experts
        cfg = experts.token_dispatcher
        assert type(cfg) is DeepEPTokenDispatcher.Config
        assert cfg.hidden_dim == experts.w13.in_features
        assert cfg.absorb_router_scores

    apply_overrides(config.override, config)
    expected = AscMoonEPTokenDispatcher if dispatcher == "asc_moonep" else AscDeepEPTokenDispatcher
    for layer in config.model.layers:
        experts = layer.feed_forward.routed_experts
        assert isinstance(experts, MoonEPRoutedExperts.Config) == is_moonep
        assert type(experts.activation_fn) is AscSwiGLU.Config
        cfg = experts.token_dispatcher
        assert type(cfg) is expected.Config
        assert cfg.num_max_tokens_per_rank == config.training.num_tokens_per_microbatch_per_dp_rank


@pytest.mark.cpu
@pytest.mark.parametrize("precision", ["bf16", "block_fp8"])
def test_a5_flash_text_recipe_limits_muon_to_four_layers(example_environment, precision):
    config = ConfigLoader().load(
        [
            "--module",
            "tests.integration_tests.v4_optional_recipes",
            "--config",
            f"dsv41_flash_a5_4p_ep4_eager_{precision}",
        ]
    )
    assert config.model.n_layers == len(config.model.layers) == 4
    assert config.model.kv_source_layers == config.model.index_source_layers == (2,)
    assert config.model.candidate_source_layer == -1
    muon = next(group for group in config.optim.optimizer.optimizers if hasattr(group, "compute_sharding_by_fqn"))
    assert {int(fqn.split(".")[1]) for fqn in muon.compute_sharding_by_fqn} == {0, 1, 2, 3}
    assert len(muon.bucket_configs) == 4
    assert {fqn for bucket in muon.bucket_configs for fqn in bucket.patterns} == set(muon.compute_sharding_by_fqn)

    quantization = config.extension.quantization
    assert quantization.enable_quantized_training == (precision == "block_fp8")
    if precision == "block_fp8":
        assert quantization.recipe == "all_block_fp8"
        assert quantization.enable_fsdp_prequantize
        assert ".attention.indexer.wq_b" in quantization.fsdp_prequantize_fqns
        assert ".engram.gate.wkv" not in quantization.fsdp_prequantize_fqns


@pytest.mark.cpu
def test_a5_eight_rank_multimodal_qat_recipe(example_environment):
    config = ConfigLoader().load(
        [
            "--module",
            "torchtitan_npu_recipes.tests.models.deepseek_v4_1",
            "--config",
            "deepseek_v4_1_flash_40layers_24experts_multimodal_qat",
        ]
    )

    quantization = config.extension.quantization
    assert quantization.enable_quantized_training
    assert quantization.recipe == "all_block_fp8"
    assert quantization.enable_fsdp_prequantize
    assert quantization.enable_mxfp4_qat
    assert quantization.li_quantization == "mxfp4"
    assert quantization.enable_sparse_attention_quantization
    assert config.parallelism.data_parallel_shard_degree == config.parallelism.expert_parallel_degree == 8
    assert config.training.num_tokens_per_train_step == 64 * config.training.max_context_length
    assert "torchtitan_npu.override.common.token_dispatcher.asc_deepep" in config.override.imports
    assert "torchtitan_npu.override.deepseek_v4_1.mhc.asc_sinkhorn" not in config.override.imports


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("suffix", "expected"),
    [
        ("mega_moe", ("torchtitan_npu.override.common.mega_moe.asc", {"num_max_tokens_per_rank": 2048})),
        ("hmc_megamoe", "torchtitan_npu.override.common.mega_moe.hmc"),
    ],
    ids=["cann", "hyper-multicore"],
)
def test_mega_moe_text_recipe_selects_one_backend(example_environment, suffix, expected):
    config = ConfigLoader().load(
        [
            "--module",
            "torchtitan_npu_recipes.tests.models.deepseek_v4_1",
            "--config",
            f"deepseek_v4_1_flash_40layers_16experts_text_{suffix}",
        ]
    )

    overrides = [
        entry
        for entry in config.override.imports
        if (entry[0] if isinstance(entry, tuple) else entry).startswith(
            (
                "torchtitan_npu.override.common.mega_moe.",
                "torchtitan_npu.override.common.token_dispatcher.",
            )
        )
    ]
    assert overrides == [expected]


@pytest.mark.cpu
def test_compiled_a5_engram_projection_round_trips_hf_weight(example_environment):
    import torch

    from torchtitan_npu.models.deepseek_v4_1.state_dict_adapter import DeepSeekV41StateDictAdapter

    config = ConfigLoader().load(
        [
            "--module",
            "torchtitan_npu_recipes.tests.models.deepseek_v4_1",
            "--config",
            "deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_compile",
        ]
    )
    adapter = DeepSeekV41StateDictAdapter(config.model, None)
    hf_key = "layers.1.engram.wkv.weight"
    native_key = "layers.1.engram.gate.wkv.weight"
    weight = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    native = adapter.from_hf({hf_key: weight})
    torch.testing.assert_close(native[native_key], weight, rtol=0, atol=0)
    torch.testing.assert_close(adapter.to_hf(native)[hf_key], weight, rtol=0, atol=0)
    muon = next(group for group in config.optim.optimizer.optimizers if hasattr(group, "compute_sharding_by_fqn"))
    assert native_key in muon.compute_sharding_by_fqn


@pytest.mark.cpu
@pytest.mark.parametrize("graph", [False, True], ids=["eager", "graph-trainer"])
@pytest.mark.parametrize("multimodal", [False, True], ids=["text", "multimodal"])
def test_a5_hmc_megamoe_recipes_only_replace_routed_experts(example_environment, graph, multimodal):
    from torchtitan.config import apply_overrides

    from torchtitan_npu.override.common.mega_moe import MegaMoeRoutedExperts
    from torchtitan_npu.override.common.swiglu_group import AscSwiGLU

    example_environment.setattr("torchtitan_npu.override.common.swiglu_group._ensure_cann_ops_loaded", lambda: None)
    example_environment.setattr("torchtitan_npu.override.deepseek_v4_1.mhc._require_premix_operator", lambda: None)

    if graph:
        module = _GRAPH_MODULE
        name = "graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a5"
        if multimodal:
            name += "_multimodal"
        name += "_hmc_megamoe"
    else:
        module = _EAGER_MODULE
        mode = "multimodal" if multimodal else "text"
        name = f"deepseek_v4_1_flash_40layers_24experts_{mode}_bf16_a5_hmc_megamoe"
    config = ConfigLoader().load(["--module", module, "--config", name])

    assert config.parallelism.data_parallel_shard_degree == config.parallelism.expert_parallel_degree == 8
    assert config.model.max_context_length == 4096
    assert not config.extension.quantization.enable_quantized_training
    assert "torchtitan_npu.override.deepseek_v4_1.mhc.asc_hc_premix" in config.override.imports
    assert "torchtitan_npu.override.deepseek_v4_1.mhc.asc_hc_post" in config.override.imports
    if graph:
        assert not config.compile.ep_overlap.enabled
        assert config.compile.pass_pipeline == "mutation-functionalization"
        assert config.compile.memory_policy == "full"
        assert config.training.num_tokens_per_train_step == -1
    apply_overrides(config.override, config)
    moe = config.model.layers[0].feed_forward
    assert moe.router.num_experts == 24
    assert isinstance(moe.routed_experts, MegaMoeRoutedExperts.Config)
    assert moe.routed_experts.use_fx == graph
    assert isinstance(moe.shared_experts.activation_fn, AscSwiGLU.Config)


@pytest.mark.cpu
@pytest.mark.parametrize("dispatcher", ["asc", "asc_deepep"])
def test_hmc_replaces_tuple_overrides_for_routed_experts_only(dispatcher):
    from torchtitan_npu_recipes.tests._mega_moe import with_hmc_megamoe
    from torchtitan_npu_recipes.tests.models.deepseek_v4_1 import deepseek_v4_1_debugmodel_text

    cfg = deepseek_v4_1_debugmodel_text()
    prefix = "torchtitan_npu.override.common."
    shared = (prefix + "swiglu_group.asc_shared_experts", {})
    cfg.override.imports = [
        (f"{prefix}token_dispatcher.{dispatcher}", {}),
        (prefix + "swiglu_group.asc", {}),
        shared,
    ]

    with_hmc_megamoe(cfg)

    assert cfg.override.imports == [shared, prefix + "mega_moe.hmc"]


@pytest.mark.cpu
def test_multimodal_block_fp8_hmc_preserves_a5_recipe(example_environment):
    pytest.importorskip("torchao")
    pytest.importorskip("torchao_npu")
    from torchtitan.config import apply_overrides

    from torchtitan_npu.extensions.adaptor.torchao.converter import apply_quantization_converter
    from torchtitan_npu.override.common.mega_moe import MegaMoeRoutedExperts
    from torchtitan_npu.override.common.swiglu_group import AscSwiGLU

    example_environment.setattr("torchtitan_npu.override.common.swiglu_group._ensure_cann_ops_loaded", lambda: None)
    example_environment.setattr("torchtitan_npu.override.deepseek_v4_1.mhc._require_premix_operator", lambda: None)
    name = "deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8"
    base = ConfigLoader().load(["--module", _EAGER_MODULE, "--config", name])
    cfg = ConfigLoader().load(["--module", _EAGER_MODULE, "--config", f"{name}_hmc_megamoe"])
    quant = cfg.extension.quantization
    assert quant.enable_quantized_training and quant.recipe == "all_block_fp8"
    assert quant == base.extension.quantization
    assert cfg.training == base.training
    assert cfg.parallelism == base.parallelism
    assert cfg.parallelism.expert_parallel_degree == 8
    assert "torchtitan_npu.override.common.token_dispatcher.asc_deepep" in base.override.imports
    targets = [entry[0] if isinstance(entry, tuple) else entry for entry in cfg.override.imports]
    assert not any(target.startswith("torchtitan_npu.override.common.token_dispatcher.") for target in targets)
    cfg.model = apply_quantization_converter(cfg.model, quant, override_config=cfg.override)
    apply_overrides(cfg.override, cfg)
    assert len(cfg.model.layers) == 40
    for layer in cfg.model.layers:
        moe = layer.feed_forward
        assert isinstance(moe.routed_experts, MegaMoeRoutedExperts.Config)
        assert moe.routed_experts.precision == "block_fp8" and not moe.routed_experts.use_fx
        assert isinstance(moe.shared_experts.activation_fn, AscSwiGLU.Config)


@pytest.mark.cpu
def test_long_context_recipe_uses_document_cp_and_full_recomputation():
    from torchtitan.distributed.activation_remat import FullActivationRematConfig
    from torchtitan.models.common.attention.cp_attention import CPInnerAttention

    config = ConfigLoader().load(["--module", _MODULE, "--config", "deepseek_v4_1_flash_cpt_1m_a5"])
    assert config.parallelism.context_parallel_degree == 128
    assert config.dataloader.dataset.dataset.processor.per_doc_alignment == 256
    assert isinstance(config.model.layers[0].attention.inner_attention, CPInnerAttention.Config)
    assert isinstance(config.activation_remat, FullActivationRematConfig)
    assert not config.engram_enabled


@pytest.mark.cpu
@pytest.mark.parametrize(
    "a5,multimodal",
    [(False, False), (False, True), (True, False), (True, True)],
    ids=["a3-text", "a3-multimodal", "a5-text", "a5-multimodal"],
)
def test_graph_recipe_preserves_model_owner_selects_pipeline_and_applies_overrides(
    cpu_override_environment, a5, multimodal
):
    from torchtitan.config import apply_overrides

    from torchtitan_npu.models.deepseek_v4_1.model import (
        GraphTrainerDeepSeekV41Model,
        GraphTrainerDeepSeekV41MultimodalModel,
    )
    from torchtitan_npu.models.deepseek_v4_1.trainer import DeepSeekV41GraphTrainer
    from torchtitan_npu.override.common.rope import AscComplexRoPE, AscPartialComplexRoPE
    from torchtitan_npu.override.common.token_dispatcher import AscAllToAllTokenDispatcher, AscDeepEPTokenDispatcher

    name = f"graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_{'a5' if a5 else 'a3'}" + ("_multimodal" if multimodal else "")
    config = ConfigLoader().load(["--module", _GRAPH_MODULE, "--config", name])

    assert type(config) is DeepSeekV41GraphTrainer.Config
    model_cls = GraphTrainerDeepSeekV41MultimodalModel if multimodal else GraphTrainerDeepSeekV41Model
    assert type(config.model) is model_cls.Config
    assert config.engram_enabled
    assert [i for i, layer in enumerate(config.model.layers) if layer.engram is not None] == [1, 14]
    assert any(isinstance(group, EngramTableOptimizerConfig) for group in config.optim.optimizer.optimizers)
    assert config.training.num_tokens_per_train_step == -1
    assert config.training.num_tokens_per_microbatch_per_dp_rank == config.model.max_context_length == 4096
    assert not config.compile.ep_overlap.enabled
    assert config.compile.ep_overlap.module_fqn == "layers.*.feed_forward"
    assert config.compile.ep_overlap.chunk_dim == "seq"
    assert config.compile.pass_pipeline == "mutation-functionalization"
    from torchtitan.experiments.graph_trainer.registry import PASS_PIPELINE_REGISTRY

    assert callable(PASS_PIPELINE_REGISTRY[config.compile.pass_pipeline])
    assert callable(PASS_PIPELINE_REGISTRY["mutation-functionalization+npu_auto_overlap"])
    assert config.model.layers[0].feed_forward.router.num_experts == (24 if a5 else 16)
    assert config.extension.quantization.enable_quantized_training == a5
    if a5:
        assert config.extension.quantization.recipe == "all_block_fp8"
        assert "torchtitan_npu.override.common.swiglu_group.asc" in config.override.imports
        assert "torchtitan_npu.override.common.swiglu_group.asc_shared_experts" in config.override.imports
        assert "torchtitan_npu.override.common.rope.asc_partial" in config.override.imports

    # Trainer applies the complete list to the root, so matching different
    # implementation names must not leave conflicting claims on the same node.
    apply_overrides(config.override, config)
    dispatcher_cls = AscDeepEPTokenDispatcher if a5 else AscAllToAllTokenDispatcher
    for layer in config.model.layers:
        dispatcher = layer.feed_forward.routed_experts.token_dispatcher
        assert type(dispatcher) is dispatcher_cls.Config
        if a5:
            assert dispatcher.num_max_tokens_per_rank == config.training.num_tokens_per_microbatch_per_dp_rank
            assert dispatcher.absorb_router_scores
    rope_cls = AscPartialComplexRoPE if a5 else AscComplexRoPE
    assert type(config.model.layers[0].attention.rope) is rope_cls.Config
    if a5:
        from torchtitan_npu.override.common.swiglu_group import AscSwiGLU

        assert type(config.model.layers[0].feed_forward.routed_experts.activation_fn) is AscSwiGLU.Config
        assert type(config.model.layers[0].feed_forward.shared_experts.activation_fn) is AscSwiGLU.Config


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("variant", "microbatch_tokens"),
    [
        ("block_fp8_compile", 8192),
        ("bf16_moonep_compile", 4096),
        ("block_fp8_compile_hmc_megamoe", 8192),
        ("block_fp8_compile_no_load_balance", 8192),
        ("all_block_fp8_moonep_all_to_all_compile", 8192),
        ("all_block_fp8_moonep_no_all_to_all_compile", 8192),
    ],
    ids=["fp8", "moonep", "fp8-hmc-megamoe", "fp8-learned-routing", "fp8-moonep-mxfp8", "fp8-moonep-bf16"],
)
def test_compiled_multimodal_recipes_set_fixed_document_capacity(example_environment, variant, microbatch_tokens):
    from torchtitan.components.data import GrainDataLoader

    from torchtitan_npu.models.deepseek_v4_1.vision.data import DeepSeekVisionProcessor

    example_environment.setenv("HCCL_ALGO", "")
    name = f"deepseek_v4_1_flash_40layers_24experts_multimodal_{variant}"
    config = ConfigLoader().load(["--module", _EAGER_MODULE, "--config", name])

    assert config.model.block_compile is not None
    assert config.training.max_context_length == 4096
    assert config.training.num_tokens_per_microbatch_per_dp_rank == microbatch_tokens
    assert isinstance(config.dataloader, GrainDataLoader.Config)
    assert isinstance(config.dataloader.dataset.processor, DeepSeekVisionProcessor.Config)
    assert config.dataloader.dataset.processor.per_doc_alignment == 2
    assert config.dataloader.max_num_documents == 1


@pytest.mark.cpu
def test_a5_multimodal_compile_keeps_capacity_after_dataset_override(example_environment):
    example_environment.delenv("DSV41_HF_ASSETS_PATH", raising=False)
    example_environment.setenv("HCCL_ALGO", "")
    example_environment.setenv("DATASET_PATH", "custom/cc12m")
    config = ConfigLoader().load(
        ["--module", "tests.integration_tests.training_cases.recipes", "--config", "dsv41_flash_a5_8p_cp1_ep8_compile"]
    )

    assert config.compile.model.backend == "inductor"
    assert config.dataloader.dataset.source.path == "custom/cc12m"
    assert config.dataloader.dataset.processor.per_doc_alignment == 2
    assert config.dataloader.max_num_documents == 1


def test_graph_recipe_preserves_base_extension_configuration(example_environment, monkeypatch):
    from torchtitan_npu_recipes.graph_trainer import deepseek_v4_1 as recipes

    factory = recipes._make_trainer_config
    base = None

    def configured_base(*args, **kwargs):
        nonlocal base
        base = factory(*args, **kwargs)
        base.extension.quantization.enable_quantized_training = True
        base.extension.quantization.recipe = "all_block_fp8"
        return base

    monkeypatch.setattr(recipes, "_make_trainer_config", configured_base)
    config = recipes.graph_trainer_deepseek_v4_1_flash_40layers_16experts_text()
    assert config.extension is base.extension
    assert config.extension.quantization.enable_quantized_training
    assert config.extension.quantization.recipe == "all_block_fp8"


@pytest.mark.cpu
def test_compiled_a5_block_fp8_recipe_uses_selective_remat_and_activation_offload(example_environment):
    from torchtitan.distributed.activation_remat import ActivationRematConfig

    from torchtitan_npu.extensions.cpu_offload.activation_offload import (
        OffloadedActivationRemat,
        configure_offload,
    )

    config = ConfigLoader().load(
        [
            "--module",
            _EAGER_MODULE,
            "--config",
            "deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_compile",
        ]
    )
    assert type(config.activation_remat) is ActivationRematConfig
    assert config.activation_remat.save_regions == [
        "*attention.wo_b.*",
        "*attention.wq_a.*",
        "*attention.wkv.*",
        "*attention.compressor.*",
        "*attention.indexer.*",
        "*engram.gate.wkv.*",
        "*shared_experts.w13.*",
        "*shared_experts.w2.*",
    ]
    assert config.training.enable_activation_offload is True
    assert config.training.activation_offload_block_input is True
    assert config.training.activation_offload_regions == []
    assert config.training.activation_offload_keep_last_n_blocks == 1

    policy = configure_offload(config)
    assert isinstance(policy, OffloadedActivationRemat)
    assert policy.save_regions == config.activation_remat.save_regions
    assert policy.manager.offload_block_input is True
    assert policy.manager.offload_regions == ()


@pytest.mark.cpu
def test_lora_multimodal_training_budget_covers_all_dp_ranks(example_environment):
    from tests.integration_tests.v41_lora_config import deepseek_v4_1_lora_multimodal_training

    config = deepseek_v4_1_lora_multimodal_training()
    per_step = config.parallelism.data_parallel_shard_degree * config.training.num_tokens_per_microbatch_per_dp_rank
    assert config.training.num_tokens_per_train_step == per_step == 1024
