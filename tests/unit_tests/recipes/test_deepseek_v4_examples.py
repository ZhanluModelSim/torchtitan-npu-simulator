# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Resolve example recipes through the production configuration loader."""

import pytest
from torchtitan.config import apply_overrides
from torchtitan.config.loader import ConfigLoader

import torchtitan_npu  # noqa: F401
from torchtitan_npu.override.common.mega_moe import MegaMoeRoutedExperts

pytestmark = pytest.mark.cpu


@pytest.fixture(autouse=True)
def example_environment(monkeypatch):
    for name in (
        "CLI_OVERRIDES",
        "OPTIMIZER_OVERRIDES",
        "WORLD_SIZE",
        "NGPU",
        "NNODES",
        "NODE_IPS",
        "CP",
        "TP",
        "PP",
        "EP",
        "DP_SHARD",
        "HF_ASSETS_PATH",
        "DATA_FILES",
        "DATASET_PATH",
        "DSV4_SFT_DATASET",
        "DSV4_PER_DOC_ALIGNMENT",
        "USE_GOLDEN",
        "STEPS",
        "CKPT_SAVE_LOAD_PATH",
        "CKPT_INIT_LOAD_PATH",
    ):
        monkeypatch.delenv(name, raising=False)


def _load(name, *, recipe_module=None):
    if recipe_module is not None:
        return ConfigLoader().load(["--module", recipe_module, "--config", name])
    if name.removesuffix("_reference") in {
        "deepseek_v4_debugmodel",
        "deepseek_v4_flash_43layers_16experts_block_fp8_compile",
        "deepseek_v4_flash_43layers_16experts_eager_bf16",
        "deepseek_v4_flash_43layers_16experts_eager_fp8",
        "deepseek_v4_flash_43layers_16experts_eager_fp8_qat",
        "deepseek_v4_flash_43layers_16experts_mega_moe_bf16",
        "deepseek_v4_flash_43layers_16experts_mega_moe_block_fp8_compile",
        "deepseek_v4_flash_1p_2k",
    }:
        return ConfigLoader().load(["--module", "torchtitan_npu_recipes.tests.models.deepseek_v4", "--config", name])
    return ConfigLoader().load(["--module", "torchtitan_npu_recipes.models.deepseek_v4", "--config", name])


def test_reduced_dsv4_recipe_surface_contains_only_verified_entries():
    from torchtitan_npu_recipes.tests.models import deepseek_v4

    assert {
        name for name, value in vars(deepseek_v4).items() if name.startswith("deepseek_v4_") and callable(value)
    } == {
        "deepseek_v4_debugmodel",
        "deepseek_v4_flash_43layers_16experts_block_fp8_compile",
        "deepseek_v4_flash_43layers_16experts_eager_bf16",
        "deepseek_v4_flash_43layers_16experts_eager_bf16_hmc_megamoe",
        "deepseek_v4_flash_43layers_16experts_eager_block_fp8_hmc_megamoe",
        "deepseek_v4_flash_43layers_16experts_eager_fp8",
        "deepseek_v4_flash_43layers_16experts_eager_fp8_qat",
        "deepseek_v4_flash_43layers_16experts_local_compile_bf16_a5",
        "deepseek_v4_flash_43layers_16experts_local_compile_bf16_a5_hmc_megamoe",
        "deepseek_v4_flash_43layers_16experts_mega_moe_bf16",
        "deepseek_v4_flash_43layers_16experts_mega_moe_block_fp8_compile",
        "deepseek_v4_flash_1p_2k",
    }


def test_hmc_eager_recipe_uses_default_override():
    config = _load("dsv4_hmc_megamoe_ep2_fsdp2", recipe_module="torchtitan_npu_recipes.tests.ci.deepseek_v4")
    assert "torchtitan_npu.override.common.mega_moe.hmc" in config.override.imports
    apply_overrides(config.override, config)
    experts = config.model.layers[0].feed_forward.routed_experts
    assert isinstance(experts, MegaMoeRoutedExperts.Config)
    assert experts.precision == "bf16" and not experts.use_fx


def test_a5_graph_hmc_megamoe_reuses_graph_baseline_configuration(monkeypatch):
    module = "torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4"
    name = "graph_trainer_deepseek_v4_flash_8p_cpt_4k_a5"
    baseline = _load(name, recipe_module=module)
    megamoe = _load(f"{name}_hmc_megamoe", recipe_module=module)
    monkeypatch.setattr("torchtitan_npu.override.common.swiglu_group._ensure_cann_ops_loaded", lambda: None)

    assert megamoe.training == baseline.training
    assert megamoe.optim == baseline.optim
    assert megamoe.parallelism == baseline.parallelism
    assert megamoe.debug.seed == baseline.debug.seed
    assert megamoe.override.imports == [
        entry
        for entry in baseline.override.imports
        if entry
        not in {
            "torchtitan_npu.override.common.token_dispatcher.asc",
            "torchtitan_npu.override.common.swiglu_group.asc",
        }
    ] + [("torchtitan_npu.override.common.mega_moe.hmc", {"use_fx": True})]
    assert not megamoe.extension.quantization.enable_quantized_training
    assert not megamoe.compile.ep_overlap.enabled
    assert megamoe.compile.pass_pipeline == "mutation-functionalization"
    assert megamoe.compile.memory_policy == "full"

    apply_overrides(megamoe.override, megamoe)
    assert isinstance(megamoe.model.layers[0].feed_forward.routed_experts, MegaMoeRoutedExperts.Config)


def test_a5_graph_block_fp8_hmc_matches_eight_rank_baseline():
    module = "torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4"
    name = "graph_trainer_deepseek_v4_flash_8p_cpt_4k_a5"
    base = _load(name, recipe_module=module)
    hmc = _load(f"{name}_fp8_hmc_megamoe", recipe_module=module)
    assert hmc.training == base.training
    assert hmc.optim == base.optim
    assert hmc.parallelism == base.parallelism
    assert hmc.extension.quantization == base.extension.quantization
    assert hmc.extension.quantization.recipe == "all_block_fp8"
    assert base.compile.ep_overlap.enabled and not hmc.compile.ep_overlap.enabled
    assert base.compile.pass_pipeline == hmc.compile.pass_pipeline + "+npu_auto_overlap"
    assert base.compile.memory_policy == hmc.compile.memory_policy == "dsv4-mhc-moe-save"
    imports = list(base.override.imports)
    imports.remove("torchtitan_npu.override.common.token_dispatcher.asc")
    imports.remove("torchtitan_npu.override.common.swiglu_group.asc")
    assert hmc.override.imports == [
        *imports,
        ("torchtitan_npu.override.common.mega_moe.hmc", {"precision": "block_fp8", "use_fx": True}),
    ]


def test_eager_fp8_recipe_pins_quantization_and_prequantize_whitelist():
    """The 8P eager FP8 sample carries the quantized-training knobs and its pre-quantize whitelist."""
    config = _load("deepseek_v4_flash_43layers_16experts_eager_fp8")

    quantization = config.extension.quantization
    assert quantization.enable_quantized_training
    assert quantization.recipe == "all_block_fp8"
    assert quantization.enable_fsdp_prequantize
    assert quantization.fsdp_prequantize_fqns == [
        ".attention.wq_a",
        ".attention.wq_b",
        ".attention.wkv",
        ".attention.wo_a",
        ".attention.wo_b",
        ".attention.indexer.wq_b",
        ".feed_forward.shared_experts.w2",
    ]
    assert quantization.li_quantization == "fp8"
    assert quantization.kv_norm_quantization.format == "mxfp8"
    assert quantization.kv_norm_quantization.fqns == [
        ".attention.kv_norm",
        ".attention.compressor.norm",
        ".attention.compressor_128.norm",
    ]
    from torchtitan_npu.patches.torchtitan.models.common.token_dispatcher import DeepEPTokenDispatcher

    assert quantization.kv_norm_quantization.block_size == 64
    assert config.parallelism.expert_parallel_degree == 8
    assert config.parallelism.data_parallel_shard_degree == 8
    for layer in config.model.layers:
        dispatcher = layer.feed_forward.routed_experts.token_dispatcher
        assert isinstance(dispatcher, DeepEPTokenDispatcher.Config)
        assert dispatcher.num_max_tokens_per_rank == 8192
        assert dispatcher.hidden_dim == 4096
        assert dispatcher.absorb_router_scores
    assert config.override.imports == [
        "torchtitan_npu.override.deepseek_v4.common.rms_norm",
        "torchtitan_npu.override.deepseek_v4.lightning_indexer.asc",
        "torchtitan_npu.override.deepseek_v4.sparse_attn.asc",
        "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_pre",
        "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_post",
        "torchtitan_npu.override.deepseek_v4.common.rope_partial",
        "torchtitan_npu.override.deepseek_v4.compressor.asc",
        "torchtitan_npu.override.common.swiglu_group.asc",
        "torchtitan_npu.override.common.swiglu_group.asc_shared_experts",
        "torchtitan_npu.override.common.token_dispatcher.asc_deepep",
    ]


def test_eager_fp8_recipe_ep1_keeps_base_dispatcher_without_deepep_override():
    """Passing expert_parallel_degree=1 preserves the non-DeepEP dispatcher and asc override."""
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher

    from torchtitan_npu.patches.torchtitan.models.common.token_dispatcher import DeepEPTokenDispatcher
    from torchtitan_npu_recipes.tests.models.deepseek_v4 import deepseek_v4_flash_43layers_16experts_eager_fp8

    config = deepseek_v4_flash_43layers_16experts_eager_fp8(
        parallelism=ParallelismConfig(expert_parallel_degree=1),
    )

    assert config.parallelism.expert_parallel_degree == 1
    for layer in config.model.layers:
        dispatcher = layer.feed_forward.routed_experts.token_dispatcher
        assert type(dispatcher) is AllToAllTokenDispatcher.Config
        assert not isinstance(dispatcher, DeepEPTokenDispatcher.Config)
    assert "torchtitan_npu.override.common.token_dispatcher.asc" in config.override.imports
    assert "torchtitan_npu.override.common.token_dispatcher.asc_deepep" not in config.override.imports


def test_mega_moe_recipe_swaps_the_dispatcher_override_for_the_fused_op():
    """MegaMoE does its own dispatch, so its entry replaces the dispatcher override."""
    config = _load("deepseek_v4_flash_43layers_16experts_mega_moe_bf16")

    assert (
        "torchtitan_npu.override.common.mega_moe.asc",
        {"num_max_tokens_per_rank": 4096},
    ) in config.override.imports
    assert "torchtitan_npu.override.common.token_dispatcher.asc" not in config.override.imports


def test_block_fp8_compile_recipe_enables_block_compile_round_robin_and_selective_remat(monkeypatch):
    """The compiled 8P FP8 recipe turns on block_compile, round-robin routing, and selective GEMM remat."""
    from torchtitan.distributed.activation_remat import ActivationRematConfig

    from torchtitan_npu.config import ModelCompileConfig
    from torchtitan_npu.models.deepseek_v4.moe import RoundRobinDeepSeekV4Router

    monkeypatch.setenv("HF_ASSETS_PATH", "/custom/dsv4_tokenizer")
    config = _load("deepseek_v4_flash_43layers_16experts_block_fp8_compile")

    assert config.hf_assets_path == "/custom/dsv4_tokenizer"
    assert config.model.block_compile == ModelCompileConfig()
    assert config.extension.quantization.enable_quantized_training
    assert config.extension.quantization.recipe == "all_block_fp8"
    assert config.activation_remat == ActivationRematConfig(
        save_regions=["*"],
        recompute_regions=[
            "*attention.wq_b*",
            "*attention.wo_a*",
            "*routed_experts.w13*",
        ],
    )
    for layer in config.model.layers:
        assert isinstance(layer.feed_forward.router, RoundRobinDeepSeekV4Router.Config)


def test_eager_fp8_qat_recipe_only_adds_mxfp4_qat():
    """The QAT variant keeps the 8P FP8 policy, flips on MXFP4 QAT and moves LI to MXFP4."""
    config = _load("deepseek_v4_flash_43layers_16experts_eager_fp8_qat")

    quantization = config.extension.quantization
    assert quantization.enable_mxfp4_qat
    assert quantization.li_quantization == "mxfp4"
    assert quantization.recipe == "all_block_fp8"
    assert quantization.enable_fsdp_prequantize
    assert ".attention.wq_a" in quantization.fsdp_prequantize_fqns
    assert config.parallelism.data_parallel_shard_degree == 8


def test_full_a5_recipe_keeps_explicit_resources_and_prequantization_contract(monkeypatch):
    monkeypatch.setenv("CKPT_INIT_LOAD_PATH", "/hf-base")
    monkeypatch.setenv("CKPT_SAVE_LOAD_PATH", "/native-checkpoints")
    config = _load("deepseek_v4_flash_cpt_4k_a5")

    assert config.parallelism.expert_parallel_degree == 128
    assert config.parallelism.data_parallel_shard_degree == 128
    assert config.training.num_tokens_per_train_step == 4194304
    assert config.checkpointer.load_only
    assert config.checkpointer.folder == "/path/to/save_ckpt"
    assert config.checkpointer.initial_load_path == "/path/to/init_load_ckpt"
    assert config.checkpointer.initial_load_in_hf
    assert config.extension.quantization.fsdp_prequantize_fqns == [
        ".attention.wq_b",
        ".attention.wo_a",
        ".attention.indexer.wq_b",
        ".feed_forward.routed_experts.w13",
        ".feed_forward.routed_experts.w2",
    ]
    kv = config.extension.quantization.kv_norm_quantization
    assert kv.format == "mxfp8" and kv.block_size == 64
    assert kv.fqns == [
        ".attention.kv_norm",
        ".attention.compressor.norm",
        ".attention.compressor_128.norm",
    ]


def test_qat_recipe_preserves_inherited_a5_policy_and_adds_mxfp4():
    config = _load("deepseek_v4_flash_qat_4k_a5")

    assert config.extension.quantization.enable_mxfp4_qat
    assert config.extension.quantization.li_quantization == "mxfp4"
    assert config.extension.quantization.enable_fsdp_prequantize
    assert config.training.num_tokens_per_microbatch_per_dp_rank == 8192


def test_long_context_recipe_uses_bf16_document_cp():
    config = _load("deepseek_v4_flash_cpt_1024k_a5")

    assert config.parallelism.context_parallel_degree == 128
    assert config.training.max_context_length == 1048576
    assert config.dataloader.dataset.dataset.processor.per_doc_alignment == 128 * 128
    assert not config.extension.quantization.enable_quantized_training


@pytest.mark.parametrize(
    "name",
    [
        "deepseek_v4_flash_cpt_4k_a3",
        "deepseek_v4_flash_cpt_4k_a5",
        "deepseek_v4_flash_qat_4k_a5",
        "deepseek_v4_flash_sft_4k_a3",
        "deepseek_v4_flash_lora_4k_a3",
    ],
)
def test_full_model_recipes_load_master_training_defaults(name):
    from torchtitan.distributed.activation_remat import DefaultActivationRematConfig, FullActivationRematConfig

    config = _load(name)
    assert config.model.n_layers == 43
    assert config.training.max_context_length == 4096
    assert config.training.num_tokens_per_train_step == 1024 * 4096
    assert config.training.steps == 100
    assert config.parallelism.expert_parallel_degree == 128
    assert config.parallelism.data_parallel_shard_degree == 128
    assert config.parallelism.data_parallel_replicate_degree == 1
    from torchtitan.components.optim import AdamW

    from torchtitan_npu.extensions.torchtitan.components.optimizer.muon import DistMuon

    optimizer = config.optim.optimizer
    muon = next(group for group in optimizer.optimizers if isinstance(group, DistMuon.Config))
    adamw = next(group for group in optimizer.optimizers if isinstance(group, AdamW.Config))
    assert (muon.lr, muon.momentum, muon.ns_steps) == (1e-5, 0.95, 10)
    assert (adamw.lr, adamw.betas, adamw.eps) == (1e-5, (0.9, 0.95), 1e-8)
    assert adamw.weight_decay == 0.1
    assert config.compile is None
    assert config.model.local_compile_regions == []
    assert config.comm.init_timeout_seconds == 7200
    assert config.comm.train_timeout_seconds == 600
    assert config.override.imports[0] == (
        "torchtitan_npu.override.deepseek_v4.common.rms_norm"
        if name.endswith("a5")
        else "torchtitan_npu.override.common.rms_norm.asc"
    )
    assert config.override.imports[1:5] == [
        "torchtitan_npu.override.deepseek_v4.lightning_indexer.asc",
        "torchtitan_npu.override.deepseek_v4.sparse_attn.asc",
        "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_pre",
        "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_post",
    ]
    if name.endswith("a5"):
        from torchtitan_npu.patches.torchtitan.models.common.token_dispatcher import DeepEPTokenDispatcher

        for layer in config.model.layers:
            dispatcher = layer.feed_forward.routed_experts.token_dispatcher
            assert isinstance(dispatcher, DeepEPTokenDispatcher.Config)
            assert dispatcher.num_max_tokens_per_rank == 8192
            assert dispatcher.hidden_dim == 4096
            assert dispatcher.absorb_router_scores
        assert isinstance(config.activation_remat, DefaultActivationRematConfig)
        assert config.override.imports[-2:] == [
            "torchtitan_npu.override.common.swiglu_group.asc_shared_experts",
            "torchtitan_npu.override.common.token_dispatcher.asc_deepep",
        ]
        assert not any("swap_optimizer" in item for item in config.override.imports)
    else:
        from torchtitan_npu.patches.torchtitan.models.common.token_dispatcher import AllToAllTokenDispatcher

        assert isinstance(
            config.model.layers[0].feed_forward.routed_experts.token_dispatcher, AllToAllTokenDispatcher.Config
        )
        assert isinstance(config.activation_remat, FullActivationRematConfig)
        assert config.override.imports[5:] == [
            "torchtitan_npu.override.common.optimizer.swap_optimizer",
            "torchtitan_npu.override.common.rope.asc_complex",
            "torchtitan_npu.override.common.token_dispatcher.asc",
        ]
    assert config.checkpointer.load_only == ("sft" not in name and "lora" not in name)


def test_full_recipes_allow_resource_edits_without_affecting_later_configs():
    first = _load("deepseek_v4_flash_cpt_4k_a5")
    first.hf_assets_path = "/tokenizer"
    first.dataloader.dataset.dataset.source.load_dataset_kwargs["data_files"] = "/data.jsonl"
    first.checkpointer.folder = "/checkpoints"
    first.checkpointer.initial_load_path = "/weights"
    first.override.imports.clear()
    first.extension.quantization.fsdp_prequantize_fqns.clear()

    second = _load("deepseek_v4_flash_cpt_4k_a5")
    assert second.hf_assets_path == "/path/to/DeepSeekV4_tokenizer"
    assert (
        second.dataloader.dataset.dataset.source.load_dataset_kwargs["data_files"] == "tests/assets/c4_test/data.json"
    )
    assert second.checkpointer.folder == "/path/to/save_ckpt"
    assert second.checkpointer.initial_load_path == "/path/to/init_load_ckpt"
    assert second.override.imports
    assert second.extension.quantization.fsdp_prequantize_fqns
