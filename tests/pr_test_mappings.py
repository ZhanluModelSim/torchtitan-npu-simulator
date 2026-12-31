# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""File, folder and integration case mappings for PR test selection.

A trailing slash covers descendants. The closest rule wins, so an exception
lists every feature it still covers. A source and a case match on any feature.
NPU_TARGETS lists exact file exceptions for smoke and integration jobs.
"""

from functools import partial
from pathlib import Path

V4_MODEL = "torchtitan_npu/models/deepseek_v4"
TORCHAO = "experiments/torchao-npu/torchao_npu"
V41_SWAP = f"{TORCHAO}/configs/module_swap_configs/deepseek_v4_1"
GRAPH_PATCHES = "patches/torchtitan/experiments/graph_trainer"
COMMON_PATCHES = "patches/torchtitan/models/common"
TORCHAO_ADAPTOR = "extensions/adaptor/torchao"
TITAN_COMPONENTS = "extensions/torchtitan/components"
TOKENIZER_FILES = ("tests/assets/deepseek_v3/tokenizer.json", "tests/assets/deepseek_v3/tokenizer_config.json")
FILE_SUITES = {
    "unit": Path("tests/unit_tests"),
    "smoke": Path("tests/smoke_tests"),
    "torchao_cpu": Path("experiments/torchao-npu/tests/unit_tests"),
}

# A representative distributed run on each architecture exercises the shared runtime.
_CONFIG = {"config", "config_format", "config_override", "dependencies"}
_RUNTIME = _CONFIG | {"trainer", "dist_init", "device", "device_copy"}
_DISTRIBUTED = _RUNTIME | {"fsdp", "ep_group", "optimizer", "grad_clip", "activation_checkpoint", "determinism"}
_GRAPH_RUNTIME = {"grad_accum", "cpu_offload", "inductor_estimate", "profiler", "peak_flops"}


def _modules(root: str, tags: set[str], *names: str) -> dict[str, set[str]]:
    return {f"{root}/{name}.py": tags for name in names}


# Repository-relative. A path without a matching rule contributes no features.
SOURCE_FEATURES = {
    "torchtitan_npu_recipes/models/deepseek_v4_1_packed_64k.py": {"packed_64k"},
    **_modules("torchtitan_npu_recipes", {"qwen"}, "models/qwen3_5", "tests/models/qwen3_5"),
    **_modules("torchtitan_npu_recipes", {"v4", "torchft"}, "torchft/deepseek_v4", "tests/torchft/deepseek_v4"),
    "torchtitan_npu_recipes/qwen_sft.py": {"qwen_sft"},
    "examples/qwen3_5/run_qwen_sft.sh": {"qwen_sft_launcher"},
    "torchtitan_npu/__init__.py": {"trainer", "config", "device"},
    "torchtitan_npu/patches/__init__.py": {"trainer", "device", "fsdp"},
    "torchtitan_npu/patches/torch_npu/__init__.py": {"device", "determinism", "device_copy", "remat_placeholder"},
    "torchtitan_npu/patches/torchtitan/__init__.py": {"trainer", "config", "moe_patch", "fsdp"},
    **_modules("torchtitan_npu", {"moonep"}, "ops/ascendc/moonep", "override/common/moonep"),
    "torchtitan_npu/ops/pypto/compressed_sparse_attention/": {"pypto_csa"},
    "torchtitan_npu/override/deepseek_v4_1/sparse_attn/pypto.py": {"pypto_csa"},
    "torchtitan_npu/ops/tilelang/": {"tilelang"},
    "torchtitan_npu/extensions/distributed/__init__.py": {"grad_clip", "grad_accum"},
    "torchtitan_npu/models/bert/": {"bert"},
    "torchtitan_npu_recipes/models/bert.py": {"bert"},
    "torchtitan_npu/override/bert/": {"bert"},
    "tests/integration_tests/bert.py": {"bert"},
    "tests/integration_tests/bert_train.sh": {"bert"},
    "examples/bert/bert_train.sh": {"bert", "launchers"},
    "examples/bert/bert_1p_squad.sh": {"bert", "launchers"},
    **{
        f"examples/bert/bert_base_squad_{version}{precision}.sh": {"bert", "launchers"}
        for version in ("v1", "v2")
        for precision in ("", "_w8a8")
    },
    f"torchtitan_npu/{TORCHAO_ADAPTOR}/configs/bert.py": {"bert"},
    f"{TORCHAO}/wrapper_tensors/int8_wrapper_tensor.py": {"bert_int8"},
    f"{TORCHAO}/quantization/quant_primitives/int8.py": {"bert_int8"},
    f"{TORCHAO}/ops/int8_ops.py": {"bert_int8"},
    "torchtitan_npu/ops/ascendc/mhc.py": {"v4", "v41"},
    "torchtitan_npu/ops/triton/mhc/": {"mhc_triton"},
    "torchtitan_npu/override/common/swiglu_group/ascendc.py": {"swiglu_group"},
    **_modules("torchtitan_npu", {"sdc"}, "extensions/compile/sdc_checksum", "ops/misc/sdc_checksum"),
    "tests/smoke_tests/override/mega_moe_ep_worker.py": {"mega_moe"},
    "torchtitan_npu/models/deepseek_v4_1/vision/": {"v41", "vision"},
    **_modules(V4_MODEL, {"v4", "v41"}, "indexer_loss", "lora", "peft", "peft_adapter"),
    **_modules(V4_MODEL, {"v4", "v4_cp"}, "attention", "compressor", "metadata", "model"),
    **_modules("torchtitan_npu/override/deepseek_v4", {"v4", "v41"}, "context_parallel", "cp_metadata", "metadata"),
    "torchtitan_npu/override/deepseek_v4/lightning_indexer/": {"v4", "v41"},
    "torchtitan_npu/override/deepseek_v4/sparse_attn/": {"v4", "v41"},
    "torchtitan_npu/extensions/cpu_offload/activation_offload.py": {"cpu_offload", "activation_offload"},
    "torchtitan_npu/extensions/components/sdc/": {"sdc"},
    "torchtitan_npu/extensions/torchtitan/experiments/graph_trainer/graph_sdc.py": {"graph", "sdc"},
    f"torchtitan_npu/{TORCHAO_ADAPTOR}/components/deepseek_v4.py": {"v4_indexer", "mx_kv_norm"},
    f"torchtitan_npu/{TORCHAO_ADAPTOR}/configs/deepseek_v4.py": {"block_fp8"},
    f"torchtitan_npu/{TORCHAO_ADAPTOR}/standard_token_dispatcher.py": {"mxfp8_alltoall"},
    f"torchtitan_npu/{TORCHAO_ADAPTOR}/token_dispatcher.py": {"deepep_mxfp8"},
    f"{TORCHAO}/configs/module_swap_configs/deepseek_v4/quant_lightning_indexer.py": {"v4_indexer"},
    f"{TORCHAO}/ops/li_ops.py": {"v4_indexer"},
    f"{TORCHAO}/ops/block_mx_ops.py": {"block_fp8"},
    f"{TORCHAO}/quantization/quant_primitives/block_mx.py": {"block_fp8"},
    f"{TORCHAO}/quantized_tensors/block_mx_tensor.py": {"block_fp8"},
    f"{TORCHAO}/ops/mxfp8_all_to_all.py": {"mxfp8_alltoall"},
    f"{TORCHAO}/quantization/quant_primitives/mx_bf16.py": {"mx_bf16", "kv_fake_quant"},
    # Shared components select their registered consumers.
    "torchtitan_npu/config/": {"config"},
    "torchtitan_npu/patches/torchtitan/trainer.py": {"trainer"},
    "torchtitan_npu/patches/torchtitan/config/": {"config"},
    **_modules("torchtitan_npu/patches/torchtitan/distributed/flex_shard", {"muon"}, "dist_muon", "replica_dedup"),
    "torchtitan_npu/patches/torchtitan/distributed/flex_shard/": {"optimizer"},
    f"torchtitan_npu/{GRAPH_PATCHES}/extra_passes.py": {"graph"},
    **_modules("torchtitan_npu", {"muon"}, "extensions/torchtitan/components/optimizer/muon", "models/common/muon"),
    "torchtitan_npu/extensions/torchtitan/components/optimizer/": {"optimizer"},
    **_modules("torchtitan_npu", {"optimizer"}, "patches/torchtitan/components/optimizer", "override/common/optimizer"),
    "torchtitan_npu/extensions/distributed/grad_clip.py": {"grad_clip"},
    "torchtitan_npu/models/common/sft_shard.py": {"sft_shard"},
    "torchtitan_npu/extensions/novaswap/": {"novaswap"},
    "torchtitan_npu/override/common/fp32_master_adamw.py": {"novaswap"},
    "torchtitan_npu/patches/torchtitan/distributed/checkpoint/": {"checkpoint"},
    "torchtitan_npu/extensions/torchtitan/components/torch_checkpointing_backend.py": {"torch_checkpointing"},
    "torchtitan_npu/tools/checkpoint_conversion/convert_to_hf.py": {"hf_export"},
    **_modules(TORCHAO, {"quant_config"}, "configs/param_swap", "quantization/quant_configs"),
    "torchtitan_npu/patches/torch/utils/checkpoint.py": {"activation_checkpoint"},
    "torchtitan_npu/patches/torchft/torchft-0.2.0-lighthouse-preemption.patch": {"torchft"},
    "torchtitan_npu/extensions/torchtitan/tools/utils.py": {"peak_flops"},
    # Helpers run only their CPU consumers, independently of the model's NPU recipes.
    "torchtitan_npu_recipes/tests/_mega_moe.py": {"mega_moe", "recipe_overrides", "v4", "v41"},
    "tests/unit_tests/subprocess_probe.py": {"subprocess_probe"},
    "tests/unit_tests/models/spmd_test_utils.py": {"spmd"},
    "torchtitan_npu/patches/torchtitan/models/deepseek_v3/mtp.py": {"mtp_utils"},
    "tests/unit_tests/models/mtp_test_utils.py": {"mtp_utils"},
    "tests/unit_tests/models/common/text_data_utils.py": {"text_data"},
    "tests/unit_tests/models/deepseek_v4/lora_test_utils.py": {"lora_utils"},
    **_modules("tests/unit_tests/models/deepseek_v4_1", {"mhc_reference"}, "mhc_boundary_utils", "mhc_reference"),
    "tests/unit_tests/models/deepseek_v4_1/preprocess_utils.py": {"preprocess"},
    "tests/unit_tests/models/deepseek_v4_1/engram_hf_worker.py": {"engram_hf"},
    "tests/unit_tests/rope_test_utils.py": {"rope_utils"},
    "tests/unit_tests/extensions/torchtitan/experiments/torchft/service_helpers.py": {"torchft"},
    "experiments/torchao-npu/tests/_support/testing_utils.py": {"ao_utils"},
    "experiments/torchao-npu/tests/_support/reference_moe.py": {"ao_reference"},
    "tests/assets/c4_test/data.json": {"c4"},
    **{path: {"tokenizer"} for path in TOKENIZER_FILES},
    "tests/integration_tests/tools/lite_actions/entrypoint.py": {"workflows"},
    "tests/integration_tests/tools/lite_actions/runner.py": {"workflows"},
    "tests/integration_tests/tools/lite_actions/suites.py": {"workflows"},
    "tests/integration_tests/training_cases/": {"workflows"},
    ".github/ci/suites.json": {"workflows"},
    **_modules("tests/integration_tests/nightly_all_models_test", {"workflows"}, "a3_8p_tests", "a3_16p_tests"),
    "scripts/check_architecture_boundaries.py": {"architecture_check"},
    "requirements.txt": {"dependencies"},
    "pyproject.toml": {"dependencies"},
    "scripts/numerical_alignment/deepseek_v4/transformers_dsv4_patch.py": {"hf_attention"},
    "scripts/lora/merge_adapter.py": {"lora_merge"},
    "scripts/numerical_alignment/deepseek_v4/config.py": {"hf_import"},
    **_modules("scripts/numerical_alignment", {"loss_compare"}, "loss_compare", "train"),
    "scripts/run_train_multinodes.sh": {"launchers"},
    ".agents/skills/memory-snapshot-analysis/scripts/interactive_report.html": {"memory_snapshot"},
    ".gitcode/PULL_REQUEST_TEMPLATE/PULL_REQUEST_TEMPLATE.md": {"pr_template"},
    ".agents/skills/training-log-visualization/scripts/train_log_plot.py": {"log_parser"},
}

for model, tag in (("deepseek_v4", "v4"), ("deepseek_v4_1", "v41")):
    recipe = {tag, "recipe_overrides"}
    SOURCE_FEATURES[f"torchtitan_npu_recipes/tests/ci/{model}.py"] = recipe
    for root in ("torchtitan_npu_recipes", "torchtitan_npu_recipes/tests"):
        SOURCE_FEATURES[f"{root}/models/{model}.py"] = recipe
        SOURCE_FEATURES[f"{root}/graph_trainer/{model}.py"] = recipe | {"graph"}
V4_QUANT = {"v4_indexer", "mx_kv_norm", "block_fp8"}
TORCHAO_COMMON = V4_QUANT | {"v4", "v41", "mxfp8_alltoall"}
CONVERTER = {"adaptor_config", "adaptor_filters", "bert", "kv_fake_quant", "torchao_recipes", "v41_quant_compressor"}
TORCHAO_OPS = {"block_fp8", "mx_kv_norm", "mxfp8_alltoall"}
CPU_OFFLOAD = {"cpu_offload", "v4", "v41", "grad_clip", "muon", "fsdp"}
MOE_OFFLOAD = {"v4", "v41", "cpu_offload", "novaswap"}
ASCENDC = {"v4", "v41", "mxfp8_alltoall"}
COMMON_OVERRIDES = {"v4", "v41", "qwen", "graph", "cpu_offload", "novaswap", "optimizer", "grad_clip"}
V4_OVERRIDES = {"v4", "v41", "pypto_pro", "a3_workaround"}
DOCUMENT_CP = V4_OVERRIDES | {"metadata", "intervals"}
V41_OVERRIDES = {"v41", "v4_cp", "a3_workaround"}
GRAPH_TRAINER = {"graph", "v4", "v41"}
MODEL_PATCHES = {"v4", "v41", "qwen", "graph"}
COMMON_MODELS = {"v4", "v41", "graph", "qwen", "muon", "fsdp"}
DISPATCH = {"dispatcher_patch", "token_dispatcher"}
QUANTIZATION = V4_QUANT | {"mxfp8_alltoall"}
QUANTIZED_TENSORS = {"block_fp8", "mx_kv_norm"}
MTP = {"mtp_utils", "tokenizer"}
PREPROCESS = MTP | {"preprocess"}
V41_RECIPE = {"v41", "graph", "block_fp8", "mega_moe", "muon"}
V41_METADATA = {"v41", "v41_quant_metadata", "module_swap"}
V41_INDEXER = V41_METADATA | {"v41_quant_indexer"}
AO_HELPERS = {"ao_reference", "ao_utils", "quant_filters"}

# File keys are relative to each suite. Integration keys are runner case names.
CASES = {
    "unit": {
        # Ignored tests retain ownership in case pytest enables them again.
        "config/test_configs.py": {"config", "trainer", "graph", "sdc", "profiler"} | V4_QUANT,
        "tools/checkpoint_conversion/test_parallel_file_system_reader.py": {"hf_export", "ema", "checkpoint"},
        "config/test_config_loader.py": {"config", "trainer", "ema"},
        "config/test_muon_profile_contract.py": {"config", "muon", "v4", "v41"},
        "models/test_mtp_cp_chunk_loss.py": {"v4", "v4_cp"},
        "extensions/test_novaswap_group.py": {"novaswap", "cpu_offload"},
        f"{TITAN_COMPONENTS}/test_fp32_master_adamw.py": {"novaswap", "optimizer", "config"},
        "patches/torchtitan/components/test_optimizer_patch.py": {"optimizer", "checkpoint"},
        f"{TITAN_COMPONENTS}/test_checkpoint_engram_v04.py": {"checkpoint", "optimizer", "v41", "text_data"},
        f"{TITAN_COMPONENTS}/test_checkpoint_hf_v04.py": {"checkpoint", "optimizer", "mx_loading", "v4", "v41"},
        f"{TITAN_COMPONENTS}/test_checkpoint_v04.py": {"checkpoint", "moe_patch", "rope_patch", "dispatcher_patch"},
        "tools/checkpoint_conversion/test_export_dtype.py": {"hf_export"},
        "patches/torch/distributed/fsdp/test_fsdp_compute_stream.py": {"fsdp", "grad_accum"},
        "patches/torch/test_checkpoint_effect_predicate.py": {"activation_checkpoint"},
        "extensions/torchtitan/tools/test_peak_flops.py": {"peak_flops"},
        "tooling/test_dsv4_transformers_attention_patch.py": {"hf_attention", "gather_attn"},
        "tooling/test_loss_compare.py": {"loss_compare"},
        "tooling/training_log_visualization/": {"log_parser"},
        f"{TORCHAO_ADAPTOR}/": TORCHAO_COMMON,
        f"{TORCHAO_ADAPTOR}/test_mx_quantize.py": TORCHAO_COMMON | {"mx_quant"},
        f"{TORCHAO_ADAPTOR}/test_torchao_converter_prequantize.py": TORCHAO_COMMON
        | {"bert", "rms_norm", "torchao_converter"},
        f"{TORCHAO_ADAPTOR}/test_standard_mxfp8_permutation.py": {"mxfp8_alltoall", "mx_tensor"},
        f"{TORCHAO_ADAPTOR}/test_deepep_mxfp8_converter.py": DISPATCH
        | {"mxfp8_alltoall", "deepep_mxfp8", "torchao_converter"},
        "extensions/cpu_offload/test_muon_overlap_and_pinned.py": CPU_OFFLOAD | {"optimizer"},
        "extensions/cpu_offload/test_no_optimizer_state.py": CPU_OFFLOAD | {"cpu_dtensor_init"},
        "extensions/cpu_offload/test_grad_accum_and_clip_batch.py": CPU_OFFLOAD | {"grad_accum"},
        "extensions/cpu_offload/test_activation_offload.py": CPU_OFFLOAD | {"packed_64k"},
        "extensions/experiment/moe_offload/test_legacy_packed.py": MOE_OFFLOAD | {"deepseek_lora"},
        "extensions/experiment/moe_offload/test_packed_experts.py": MOE_OFFLOAD | {"mx_quant"},
        "extensions/mx_storage_reader/test_mx_loader.py": {"mx_loading", "v4", "v41", "quantized_export"},
        "extensions/experiment/anticipatory_routing/test_router_dtensor.py": {"anticipatory", "v4", "v41"},
        "extensions/torchtitan/experiments/graph_trainer/test_context_parallel.py": GRAPH_TRAINER
        | {"metadata", "a3_workaround", "tokenizer"},
        "models/qwen3_5/test_qwen3_5_npu_adapter.py": {"qwen_adapter", "qwen", "cpu_offload"},
        "models/common/": COMMON_MODELS,
        "models/common/test_aligned_grain_data.py": COMMON_MODELS | {"text_data"},
        "models/common/test_alignment_context.py": COMMON_MODELS | {"alignment", "text_data"},
        "models/common/test_expert_replication.py": COMMON_MODELS | {"expert_replication"},
        "models/common/test_lora_rope.py": COMMON_MODELS | {"deepseek_lora", "rope_override"},
        "models/common/test_reference_rope.py": COMMON_MODELS | {"model_rope", "rope_override"},
        "models/deepseek_v4/test_chat_processor.py": {"v4", "tokenizer"},
        **_modules("models/deepseek_v4", {"v4", "lora_utils"}, "test_lora", "test_lora_state_dict_adapter"),
        "models/deepseek_v4/test_lora_training.py": {"v4", "lora_utils", "attention_metadata", "batched_linear"},
        "models/deepseek_v4/test_parallelize_policy.py": MTP | {"v4"},
        **_modules("models/deepseek_v4", {"v4", "lora_utils"}, "test_peft_publication", "test_state_dict_adapter"),
        "models/deepseek_v4/test_deepseek_v4_mtp_model.py": MTP | {"shared_linear", "v4"},
        "models/deepseek_v4/test_import_order.py": {"activation", "v4"},
        "models/deepseek_v4/test_lora_layers.py": {"batched_linear", "deepseek_lora", "v4", "lora_utils"},
        "models/deepseek_v4/test_chat_dataloader.py": {"v4", "sft_shard", "tokenizer"},
        "models/deepseek_v4/test_lora_merge.py": {"v4", "lora_merge", "lora_utils"},
        "models/deepseek_v4/test_peft.py": {"v4", "v41", "block_fp8", "torchao_converter", "lora_utils"},
        "models/deepseek_v4/test_peft_load.py": {"v4", "v41", "manifest", "lora_utils"},
        "models/deepseek_v4/test_dsv4_config.py": {"v4", "profiler", "alignment", "text_data"},
        "models/deepseek_v4/test_graph_trainer_parallelize.py": {"v4", "graph", "spmd"},
        "models/deepseek_v4_1/test_attention_threading.py": PREPROCESS | {"v41"},
        "models/deepseek_v4_1/test_baseline_contract.py": MTP | {"v41"},
        "models/deepseek_v4_1/test_grain_metadata.py": {"v41", "text_data"},
        "models/deepseek_v4_1/test_indexer_normalization.py": PREPROCESS | {"v41"},
        **_modules("models/deepseek_v4_1", {"v41", "mhc_reference"}, "test_mhc_backbone", "test_mhc_v4_1"),
        **_modules("models/deepseek_v4_1", {"v41", "tokenizer"}, "test_migration_config"),
        "models/deepseek_v4_1/test_parallelize_policy.py": {"v41", "spmd", "tokenizer"},
        "models/deepseek_v4_1/test_independence.py": PREPROCESS | {"rope_override", "spmd", "v41"},
        "models/deepseek_v4_1/test_rms_norm.py": {"rms_norm", "v41"},
        "models/deepseek_v4_1/test_text_dataloader.py": PREPROCESS | {"alignment", "c4", "spmd", "text_data", "v41"},
        "models/deepseek_v4_1/test_v41_rope.py": {"model_rope", "rope_override", "token_dispatcher", "v41"},
        "models/deepseek_v4_1/test_muon_profile.py": {"v41", "muon"},
        "models/deepseek_v4_1/test_engram_graph.py": PREPROCESS | {"graph", "v41"},
        "models/deepseek_v4_1/test_engram.py": {"v41", "muon", "tokenizer"},
        "models/deepseek_v4_1/test_engram_host.py": {"v41", "grad_clip"},
        "models/deepseek_v4_1/test_state_dict_adapter.py": {"v41", "mx_loading", "engram_hf"},
        "models/deepseek_v4_1/test_graph_trainer_parallelize.py": PREPROCESS
        | {"graph", "spmd", "v41", "dispatcher_capacity", "attention_metadata", "batched_linear"},
        "models/deepseek_v4_1/test_engram_sdc_replayer.py": PREPROCESS | {"sdc", "v41"},
        "models/deepseek_v4_1/test_model_split.py": MTP | {"cpu_offload", "spmd", "token_dispatcher", "v41"},
        "ops/ascendc/": ASCENDC,
        "ops/ascendc/test_moonep_fake.py": {"moonep"},
        "ops/ascendc/test_compressor_fake.py": ASCENDC | {"compressor"},
        "ops/ascendc/test_deepep_dispatch_clone.py": ASCENDC | {"deepep"},
        "override/common/": COMMON_OVERRIDES,
        "override/common/test_moe_score_absorption.py": COMMON_OVERRIDES | DISPATCH | {"moe_patch", "moe_routing"},
        "override/common/test_partial_rope.py": COMMON_OVERRIDES | {"partial_rotary", "rope_override", "rope_utils"},
        "override/common/test_rms_norm_buffer.py": COMMON_OVERRIDES | {"rms_norm"},
        "override/common/test_rope_compile.py": COMMON_OVERRIDES | {"rope_override", "rope_utils"},
        "override/common/test_swap_optimizer.py": COMMON_OVERRIDES | {"cpu_dtensor_init"},
        "override/common/test_swiglu_group.py": COMMON_OVERRIDES | {"moe_patch", "token_dispatcher", "swiglu_group"},
        "override/common/test_token_dispatch_ops.py": COMMON_OVERRIDES | {"moe_routing", "token_dispatcher"},
        "override/common/test_deepep_mxfp8_dispatch.py": DISPATCH | {"mxfp8_alltoall"},
        "override/qwen3_5/test_cp_config.py": {"qwen", "qwen_sft"},
        "override/test_recipe_override_contracts.py": {"recipe_overrides", "swiglu_group"},
        "override/deepseek_v4/test_mhc_ascendc.py": V4_OVERRIDES | {"tilelang", "mhc_triton", "subprocess_probe"},
        "override/deepseek_v4/test_moe_router.py": V4_OVERRIDES | {"tilelang"},
        "override/deepseek_v4_1/test_tilelang_mhc.py": V41_OVERRIDES | {"tilelang", "mhc_pre_v41"},
        **_modules("override/deepseek_v4", DOCUMENT_CP, "test_document_cp", "test_dynamic_cp_metadata"),
        "override/deepseek_v4/test_native_compressor.py": V4_OVERRIDES | {"rms_norm", "rope_override"},
        "override/deepseek_v4/test_sparse_attention.py": V4_OVERRIDES
        | {"recompute_mutations", "rope_override", "rope_utils"},
        "override/deepseek_v4/test_components.py": V4_QUANT
        | {"dispatcher_patch", "rms_norm", "rope_override", "torchao_converter", "v4"},
        "override/deepseek_v4_1/test_smla_teacher.py": V41_OVERRIDES | MTP,
        "override/deepseek_v4_1/test_a3_csa.py": V41_OVERRIDES | {"metadata", "pypto_csa"},
        "override/deepseek_v4_1/test_lightning_indexer_fused.py": V41_OVERRIDES
        | PREPROCESS
        | {"metadata", "rms_norm", "rope_override", "spmd"},
        f"{GRAPH_PATCHES}/": GRAPH_TRAINER,
        f"{GRAPH_PATCHES}/test_rope_recompute_integration.py": GRAPH_TRAINER
        | {"partial_rotary", "recompute_mutations", "rope_override", "rope_utils"},
        f"{COMMON_PATCHES}/": MODEL_PATCHES,
        f"{COMMON_PATCHES}/test_cossin_split_rope.py": MODEL_PATCHES | {"rope_patch"},
        f"{COMMON_PATCHES}/test_hash_moe_counts.py": MODEL_PATCHES | {"dispatcher_patch", "moe_patch"},
        f"{COMMON_PATCHES}/test_token_dispatcher_ep_mesh.py": MODEL_PATCHES | {"dispatcher_patch"},
        "recipes/test_qwen_examples.py": {"qwen", "qwen_adapter", "hf_export", "qwen_sft", "qwen_sft_launcher"},
        "recipes/test_bert_examples.py": {"bert"},
        "recipes/test_deepseek_v4_examples.py": V4_QUANT
        | {"dispatcher_patch", "graph", "mega_moe", "muon", "v4", "c4"},
        "recipes/test_deepseek_v4_1_examples.py": V41_RECIPE | {"moonep", "rope_override", "tokenizer"},
        "test_sdc.py": {"sdc", "graph"},
        "test_dsv4_muon.py": {"v4", "v41", "muon", "novaswap"},
    },
    "smoke": {
        "test_remat_placeholder.py": {"remat_placeholder"},
        "anticipatory_routing/": {"anticipatory", "v4"},
        "checkpoint/": {"v4", "mx_loading", "checkpoint", "torch_checkpointing", "ema"},
        "cpu_offload/test_activation_offload_smoke.py": {"activation_offload"},
        "extensions/cpu_offload/test_pinned_pool.py": {"cpu_offload"},
        "extensions/distributed/test_grad_accum_block_mx.py": {
            "cpu_offload",
            "grad_accum",
            "fsdp",
            "block_fp8",
        },
        "ops/test_bert_training_ops.py": {"bert", "bert_int8", "quant_config"},
        "ops/test_block_mx_scale_reconstruction.py": {"block_fp8"},
        "ops/test_mhc_meta_registration.py": {"v4", "v41", "dependencies", "device"},
        "ops/test_pypto_compressed_sparse_attention.py": {"pypto_csa"},
        "ops/test_mhc_triton.py": {"v4", "mhc_triton"},
        "ops/test_qwen3_5_npu_runtime.py": {"qwen"},
        "ops/test_swiglu_group_cann_boundary.py": {"v4", "swiglu_group"},
        "override/test_mega_moe.py": {"mega_moe"},
        "sdc/": {"graph", "sdc"},
    },
    "torchao_cpu": {
        "configs/": TORCHAO_COMMON,
        "configs/test_param_swap.py": TORCHAO_COMMON | {"quant_filters", "module_swap"},
        "serialization/": TORCHAO_COMMON,
        "quantized_modules/deepseek_v4_1/": {"v41"},
        "quantization/": QUANTIZATION,
        "quantization/quant_primitives/test_mx_bf16.py": QUANTIZATION | {"mx_bf16"},
        "quantized_tensors/": QUANTIZED_TENSORS,
        "wrapper_tensors/": {"block_fp8"},
        "ops/": TORCHAO_OPS,
    },
    # Cases can exercise several components. In particular V4 CP imports V4.1
    # attention and the V4.1 fused backward uses V4's indexer loss.
    "models": {
        "dsv4_grain_sft": {"v4"},
        "dsv4_anticipatory_recovery": {"v4", "anticipatory", "checkpoint", "torch_checkpointing", "manifest", "ema"},
        "dsv4_lora_ep2_fsdp2": {"v4"},
        "dsv4_golden_1rank": {"v4"},
        "dsv4_golden_ep2_fsdp2": _DISTRIBUTED | {"v4", "a3_workaround", "gather_attn"},
        "dsv4_smla_1rank_aot_eager": {"v4"},
        "dsv4_smla_ep2_fsdp2": {"v4"},
        "dsv4_graph_cp2_chunk": {"v4", "v41", "graph"},
        "dsv41_lora_engram_ep2_fsdp2": {"v41"},
        "dsv41_lora_multimodal_ep2_fsdp2": {"v41"},
        "dsv41_text_no_engram_adamw_1p": {"v41"},
        "dsv41_text_engram_adamw_1p": {"v41"},
        "dsv41_text_engram_adamw_ep2_fsdp2_noac": {"v41"},
        "dsv41_text_engram_adamw_ep2_fsdp2": {"v41"},
        "dsv41_golden_2p_ep2_fsdp2": {"v41"},
        "dsv41_multimodal_cpt_reference_ep2_fsdp2": {"v41"},
        "dsv41_multimodal_sft_reference_ep2_fsdp2": {"v41"},
        "dsv41_graph_cp2_engram_ga2": _GRAPH_RUNTIME | {"v41", "graph", "v4_cp", "muon", "novaswap"},
        "dsv41_cp2_pypto": {"v41", "pypto_csa", "a3_workaround"},
        "qwen3_5_debugmodel_1rank": {"qwen"},
        "qwen3_5_packed_sft_cp2": {"qwen"},
        "bert_base_squad_v1": {"bert"},
        "bert_base_squad_v2_w8a8": {"bert", "bert_int8", "quant_config"},
    },
    "a5": {
        "dsv4_prequantize_fallback_fsdp4": {"v4", "block_fp8", "quant_config", "torchao_converter", "fsdp", "trainer"},
        "dsv4_flash_a5_4p_ep4_eager": V4_QUANT | {"v4", "v4_cp", "muon", "quant_config"},
        "dsv4_flash_a5_4p_ep4_eager_bf16": {"v4", "v4_cp", "muon"},
        "dsv41_flash_a5_4p_ep4_eager_bf16": _DISTRIBUTED | {"v41", "muon", "novaswap", "cpu_offload"},
        "dsv41_flash_a5_4p_ep4_eager_block_fp8": {"v41", "muon", "novaswap", "block_fp8", "quant_config"},
    },
}

# Shared entry points run every mapped case in each affected suite.
_COMMON_INPUTS = {".ci/pr_filelist.sh", "tests/__init__.py", "tests/pr_test_mappings.py", "tests/pr_test_selection.py"}
_CPU_RUNNERS = _COMMON_INPUTS | {".ci/unit_test.sh", ".gitcode/scripts/torchtitan-npu_ut.sh", "tests/conftest.py"}
_AO_TEST_INPUTS = ("conftest", "_support/__init__", "_support/compat")
CPU_INPUTS = {
    "unit": _CPU_RUNNERS | {"tests/unit_tests/conftest.py"},
    "torchao_cpu": _CPU_RUNNERS
    | {"experiments/torchao-npu/pyproject.toml", "experiments/torchao-npu/scripts/run_tests.sh"}
    | {f"experiments/torchao-npu/tests/{name}.py" for name in _AO_TEST_INPUTS},
}

# Targets are CASES keys. The runner determines which of them are available.
NPU_SUITES = {"smoke", "models", "a5"}
_SMOKE = set(CASES["smoke"])
_A3 = set(CASES["models"])
_A5 = set(CASES["a5"])
_TRAINING = _A3 | _A5
_ALL_NPU = _SMOKE | _TRAINING

_ROUTING = {"anticipatory_routing/"}
_LOADING = {"checkpoint/"}
_VISION = set()
_MHC = {"ops/test_mhc_meta_registration.py"}
_TRITON = {"ops/test_mhc_triton.py"}
_GDN = {"ops/test_qwen3_5_npu_runtime.py"}
_SWIGLU = {"ops/test_swiglu_group_cann_boundary.py"}
_MEGA = {"override/test_mega_moe.py"}
_SDC = {"sdc/"}

_RECOVERY = {"dsv4_anticipatory_recovery"}
_V4_CI = _RECOVERY | {name for name in _A3 if name.startswith(("dsv4_golden_", "dsv4_smla_"))}
_V4_GRAPH = {"dsv4_graph_cp2_chunk"}
_V41_GRAPH = {"dsv41_graph_cp2_engram_ga2"}
_GRAPH = _V4_GRAPH | _V41_GRAPH
_V4_LORA = {"dsv4_lora_ep2_fsdp2"}
_V41_LORA = {"dsv41_lora_engram_ep2_fsdp2", "dsv41_lora_multimodal_ep2_fsdp2"}
_LORA = _V4_LORA | _V41_LORA
_QWEN = {name for name in _A3 if name.startswith("qwen")}
_V4_SFT = {"dsv4_grain_sft"}
_V41_VISION = {name for name in _A3 if "multimodal" in name}
_V4_MODELS = _V4_CI | _V4_LORA | _V4_SFT
_V41_MODELS = {name for name in _A3 if name.startswith("dsv41_")}
_V41_CI = _V41_MODELS - _V41_GRAPH
_SINGLE_RANK = {name for name in _A3 if name.endswith(("_1p", "_1rank")) or "_1rank_" in name}
_MULTI_RANK = _TRAINING - _RECOVERY - _V4_SFT - _SINGLE_RANK
_A5_V4 = {name for name, tags in CASES["a5"].items() if "v4" in tags}
_A5_V41 = {name for name, tags in CASES["a5"].items() if "v41" in tags}
_A5_FP8 = {name for name, tags in CASES["a5"].items() if "block_fp8" in tags}
_A5_INDEXER = {name for name, tags in CASES["a5"].items() if "v4_indexer" in tags}
_V4_SHARED = _V4_MODELS | _V41_LORA | _GRAPH | _A5
_V41_SHARED = _V41_MODELS | _V4_GRAPH | _A5
_MOE = _ROUTING | _SWIGLU | _MEGA | _TRAINING
_V41_TEXT = _V41_MODELS | _V4_GRAPH | _A5_V41
_OPTIMIZER = (_V41_MODELS - _V41_LORA - {"dsv41_text_no_engram_adamw_1p"}) | _A5_V41

# Pair each CPU feature with the exact smoke and integration cases for that source.
_SHARED_TARGETS = {
    f"torchtitan_npu/{TORCHAO_ADAPTOR}/components/deepseek_v4_1.py": ("adaptor_config", _A5_FP8),
    f"torchtitan_npu/{TORCHAO_ADAPTOR}/configs/deepseek_v4_1.py": ("adaptor_config", _A5_FP8),
    f"torchtitan_npu/{TORCHAO_ADAPTOR}/param_swaps.py": ("adaptor_config", _A5_FP8),
    f"{TORCHAO}/configs/module_swap.py": ("module_swap", _A5_FP8),
    "torchtitan_npu/models/common/attention_metadata.py": ("attention_metadata", _SWIGLU | _TRAINING),
    "torchtitan_npu/extensions/torchtitan/eager_flex.py": ("qwen_adapter", _VISION | _GDN | _TRAINING),
    "torchtitan_npu/models/common/document_intervals.py": ("intervals", _SWIGLU | _V4_MODELS | _GRAPH | _A5_V4),
    "torchtitan_npu/models/common/moe.py": ("dispatcher_capacity", _MOE),
    f"torchtitan_npu/{COMMON_PATCHES}/linear.py": ("batched_linear", _VISION | _SWIGLU | _V4_LORA | _V41_SHARED),
    "torchtitan_npu/patches/torchtitan/models/qwen3_5/vision_encoder.py": ("qwen_adapter", _QWEN),
    "torchtitan_npu/train.py": ("launchers", _TRAINING - _RECOVERY),
    f"{V41_SWAP}/quant_lightning_indexer.py": ("quant_li", _A5_FP8),
    f"{V41_SWAP}/quant_sparse_attention.py": ("quant_sparse_attention", _A5_FP8),
    f"torchtitan_npu/{TORCHAO_ADAPTOR}/recipes.py": ("torchao_recipes", _A5_FP8),
    "torchtitan_npu/models/common/activation.py": ("activation", _MOE),
    "torchtitan_npu/models/common/deepseek_lora.py": ("deepseek_lora", _LORA),
    "torchtitan_npu/models/common/fsdp.py": ("expert_replication", _SWIGLU | _TRAINING),
    "torchtitan_npu/models/common/metadata.py": ("metadata", _SWIGLU | _TRAINING),
    "torchtitan_npu/ops/ascendc/compressor.py": ("compressor", _A5_V4),
    "torchtitan_npu/ops/ascendc/deepep.py": ("deepep", _A5),
    "torchtitan_npu/ops/ascendc/inplace_partial_rotary_mul.py": ("partial_rotary", _A5_V41),
    "torchtitan_npu/ops/ascendc/moe_re_routing.py": ("moe_routing", _ROUTING | _MEGA | _MULTI_RANK),
    "torchtitan_npu/override/common/rms_norm.py": ("rms_norm", _V41_GRAPH | _A5),
    "torchtitan_npu/override/common/token_dispatcher.py": ("token_dispatcher", _MEGA | _V41_GRAPH | _A5),
    "torchtitan_npu/patches/torch_npu/cpu_dtensor_init.py": ("cpu_dtensor_init", _ROUTING | _TRAINING),
    f"torchtitan_npu/{GRAPH_PATCHES}/functionalize_recompute_mutations.py": ("recompute_mutations", _SDC | _GRAPH),
    f"torchtitan_npu/{COMMON_PATCHES}/moe.py": ("moe_patch", _MOE),
    f"torchtitan_npu/{COMMON_PATCHES}/rope.py": ("rope_patch", _VISION | _SWIGLU | _TRAINING),
    f"torchtitan_npu/{COMMON_PATCHES}/token_dispatcher.py": ("dispatcher_patch", _ROUTING | _MEGA | _TRAINING),
}
SOURCE_FEATURES.update({path: {feature} for path, (feature, _) in _SHARED_TARGETS.items()})

NPU_TARGETS = {
    **{path: targets for path, (_, targets) in _SHARED_TARGETS.items()},
    # The integration runner reads each golden loss file by case name.
    **{f"tests/assets/losses/{name}.txt": {name} for name in _A3 if "_golden_" in name},
    "tests/assets/c4_test/data.json": _V4_CI | _GRAPH | _A5_V4,
    **dict.fromkeys(TOKENIZER_FILES, _TRAINING - _QWEN - _V4_SFT),
    "tests/assets/cc12m_test/cc12m-train-0000.tar": {"dsv41_multimodal_cpt_reference_ep2_fsdp2"},
    ".ci/integration_test.sh": _TRAINING,
    **dict.fromkeys(_COMMON_INPUTS, _ALL_NPU),
    ".ci/setup_torchtitan.sh": _ALL_NPU,
    ".ci/smoke_test.sh": _SMOKE,
    ".gitcode/scripts/torchtitan-npu_smoke.sh": _SMOKE,
    **_modules(TORCHAO, _A5_FP8, "ops/hif8_ops", "ops/mx_ops"),
    f"{V41_SWAP}/quant_compressor.py": _A5_FP8,
    **_modules(f"{TORCHAO}/quantization/quant_primitives", _A5_INDEXER, "fp8", "hif8"),
    f"{TORCHAO}/wrapper_tensors/hif8_wrapper_tensor.py": _A5_FP8,
    "scripts/run_train.sh": _TRAINING,
    **_modules("tests/integration_tests", _TRAINING, "loss_compare", "run_tests", "__init__"),
    "tests/smoke_tests/conftest.py": _SMOKE,
    # Integration providers, recipes and probes. V4.1 reuses the V4 LoRA trainer.
    "tests/integration_tests/a5.py": _A5,
    "tests/integration_tests/anticipatory_routing.py": _RECOVERY,
    "tests/integration_tests/ci_recipes.py": _V4_CI,
    "tests/integration_tests/deepseek_cp.py": _V4_GRAPH | {"dsv41_cp2_pypto"},
    "tests/integration_tests/deepseek_v4.py": _V4_MODELS,
    "tests/integration_tests/deepseek_v4_1.py": _V41_MODELS,
    "tests/integration_tests/engram_graph.py": _V41_GRAPH,
    "tests/integration_tests/lora_config.py": _LORA,
    "tests/integration_tests/qwen3_5.py": _QWEN,
    "tests/integration_tests/v41_lora_config.py": _V41_LORA,
    "tests/integration_tests/v4_optional_recipes.py": _A5 | _V4_SFT,
    f"torchtitan_npu/{TORCHAO_ADAPTOR}/logging_utils.py": _A5_FP8,
    "torchtitan_npu/extensions/compile/dynamo_config.py": _VISION | _SDC | _GRAPH,
    "torchtitan_npu/extensions/torchtitan/components/metrics.py": _ROUTING | _TRAINING,
    "torchtitan_npu/models/common/sft_shard.py": _V4_SFT | _V41_VISION,
    **_modules("torchtitan_npu/patches/torch_npu", _ALL_NPU, "assert_async", "multiprocessing_reductions"),
    "torchtitan_npu/patches/torch_npu/inductor_benchmarking.py": _GRAPH,
    "torchtitan_npu/patches/torchtitan/components/metrics.py": _ROUTING | _TRAINING,
    f"torchtitan_npu/{GRAPH_PATCHES}/chunked_loss.py": _GRAPH,
    f"torchtitan_npu/{GRAPH_PATCHES}/memory_policy.py": _V4_GRAPH,
    "torchtitan_npu/patches/torchtitan/models/base/module.py": _ALL_NPU,
    "torchtitan_npu/patches/torchtitan/models/deepseek_v4/precision.py": _MHC | _TRITON | _TRAINING,
    "torchtitan_npu/patches/torchtitan/observability/sdc_replayer.py": _SDC,
    "tests/conftest.py": _SMOKE,
    "torchtitan_npu/__init__.py": _ALL_NPU,
    "torchtitan_npu_recipes/__init__.py": _SWIGLU | _TRAINING,
    "torchtitan_npu_recipes/graph_trainer/__init__.py": _GRAPH,
    "torchtitan_npu_recipes/models/__init__.py": _SWIGLU | _V4_MODELS | _V41_LORA | _V4_GRAPH | _A5 | _QWEN,
    "torchtitan_npu_recipes/tests/__init__.py": _SWIGLU | _TRAINING,
    "torchtitan_npu_recipes/tests/ci/__init__.py": _V41_CI | _A5,
    "torchtitan_npu_recipes/tests/models/__init__.py": _SWIGLU | _TRAINING,
    f"{TORCHAO}/__init__.py": _A5_FP8,
    f"{TORCHAO}/configs/module_swap_configs/deepseek_v4/__init__.py": _A5_INDEXER,
    f"{TORCHAO}/quantized_modules/deepseek_v4/__init__.py": _A5_INDEXER,
}


# Group only package initializers. Sibling modules need their own feature.
def _packages(root: str, targets: set[str], packages: str) -> None:
    NPU_TARGETS.update({f"{root}/{name}/__init__.py": targets for name in packages.split()})


_packages(TORCHAO, _A5_FP8, "configs ops quantization quantization/quant_primitives quantized_modules")
_packages(TORCHAO, _A5_FP8, "quantized_tensors wrapper_tensors configs/module_swap_configs")
_packages(f"{TORCHAO}/configs/module_swap_configs", _A5_FP8, "deepseek_v4_1")
_packages("torchtitan_npu", _ALL_NPU, "config extensions models ops ops/ascendc patches")
_EXT = "torchtitan_npu/extensions"
_packages(_EXT, _ALL_NPU, "components torchtitan")
_packages(f"{_EXT}/torchtitan", _ALL_NPU, "components distributed models models/common tools")
_packages(_EXT, _A5_FP8, "adaptor adaptor/torchao adaptor/torchao/components adaptor/torchao/configs")
_packages(_EXT, _ROUTING | _RECOVERY, "experiment experiment/anticipatory_routing")
_packages(_EXT, _OPTIMIZER, "cpu_offload novaswap")
_packages(_EXT, _LOADING, "mx_storage_reader")
_packages(_EXT, _SWIGLU | _TRAINING, "torchtitan/components/optimizer")
_packages(_EXT, _SDC, "components/sdc")
_PATCH = "torchtitan_npu/patches"
_packages(_PATCH, _ALL_NPU, "attn_gym torch torch/distributed torch/distributed/fsdp torch/utils torch_npu torchtitan")
_packages(f"{_PATCH}/torchtitan", _ALL_NPU, "components config distributed distributed/flex_shard")
_packages(f"{_PATCH}/torchtitan", _ALL_NPU, "models models/base models/common")
_packages(_PATCH, _MHC | _TRITON | _TRAINING, "torchtitan/models/deepseek_v4")
_packages(_PATCH, _SDC, "torchtitan/observability")
for root in (_EXT, _PATCH):
    _packages(root, _SDC | _GRAPH, "torchtitan/experiments torchtitan/experiments/graph_trainer")

_MODELS = "torchtitan_npu/models"
_packages(_MODELS, _LOADING | _TRITON | _SWIGLU | _V4_SHARED, "deepseek_v4")
_packages(_MODELS, _VISION | _V41_SHARED, "deepseek_v4_1")
_packages(_MODELS, _VISION | _V41_MODELS, "deepseek_v4_1/engram")
_packages(_MODELS, _VISION | _V41_VISION, "deepseek_v4_1/vision")
_packages(_MODELS, _QWEN, "qwen3_5")
_packages("torchtitan_npu/ops", _TRITON | _GDN, "triton")
_packages("torchtitan_npu/ops", _GDN | _QWEN, "triton/gdn")
_packages("torchtitan_npu/ops", _TRITON, "triton/mhc")
_packages("torchtitan_npu", _LOADING | _VISION | _TRITON | _SWIGLU | _MEGA | _TRAINING, "override override/common")
_OVERRIDE = "torchtitan_npu/override"
_packages(_OVERRIDE, _SWIGLU | _A5, "common/swiglu_group")
_V4_OVERRIDE = _TRITON | _SWIGLU | _GRAPH | _A5
_packages(_OVERRIDE, _V4_OVERRIDE, "deepseek_v4")
_packages(f"{_OVERRIDE}/deepseek_v4", _V4_OVERRIDE, "compressor lightning_indexer sparse_attn")
_packages(_OVERRIDE, _TRITON | _A5_V4, "deepseek_v4/mhc")
_packages(_OVERRIDE, set(), "deepseek_v4_1/engram")
_packages(_OVERRIDE, _GRAPH | _A5_V41, "deepseek_v4_1/lightning_indexer deepseek_v4_1/sparse_attn")


def _pair(source: str, test: str, feature: str, extra=(), *, suite="unit", npu=None) -> None:
    SOURCE_FEATURES[source] = {feature}
    CASES[suite][test] = {feature}.union(extra)
    if npu is not None:
        NPU_TARGETS[source] = npu


def _mirror(suite: str, root: str, module: str, feature: str, extra=(), *, npu=None) -> None:
    """Pair matching directories (trailing slash) or a module with its test_<name>.py file."""
    folder, sep, name = module.rpartition("/")
    source = f"{module}.py" if name else module
    test = f"{folder}{sep}test_{name}.py" if name else module
    _pair(f"{root}/{source}", test, feature, extra, suite=suite, npu=npu)


_pair("torchtitan_npu/ops/pypto/sparse_lightning_indexer_kl_loss_grad/", "ops/pypto/", "pypto_slikg")
_pair("torchtitan_npu/ops/pypto_pro/", "ops/pypto_pro/test_li_scores.py", "pypto_pro")
_pair("torchtitan_npu/patches/torch_npu/determinism.py", "patches/torch_npu/test_determinism_env.py", "determinism")
_pair(".agents/skills/numerics-debugging/scripts/compare_numerics.py", "tooling/numerics/", "numerics")
_pair("scripts/parse_profiling_data.py", "tooling/profiler/", "profile_parser")
_pair(".github/workflows/", "tooling/lite_actions/", "workflows")
_pair(".ci/build_torch_npu.sh", "tooling/test_build_torch_npu.py", "wheel_build", {"dependencies"})
_pair(".ci/architecture_import_baseline.json", "tooling/test_architecture_boundaries.py", "architecture_check")
_pair("tests/integration_tests/loss_compare.py", "tooling/test_checkpoint_metrics.py", "checkpoint_metrics")
_pair("tests/integration_tests/run_tests.py", "tooling/test_pr_test_selection.py", "pr_selection")
_pair("scripts/numerical_alignment/utils/metrics.py", "tooling/test_compare_tensors_non_finite.py", "tensor_metrics")
_pair("scripts/checkpoint_conversion/", "tooling/test_inference_checkpoint_conversion.py", "hf_import")
_pair("scripts/run_train.sh", "tooling/test_train_launchers.py", "launchers")
_pair(".agents/skills/memory-snapshot-analysis/scripts/", "tooling/test_memory_snapshot_analysis.py", "memory_snapshot")
_pair(".agents/skills/submit-pr/scripts/validate_pr_body.py", "tooling/test_validate_pr_body.py", "pr_template")
_pair("scripts/numerical_alignment/utils/trace_hooks.py", "tooling/test_trace_hooks.py", "trace_hooks")

_unit = partial(_mirror, "unit", "torchtitan_npu")
_ao = partial(_mirror, "torchao_cpu", TORCHAO)
_unit("extensions/affinity/", "affinity", {"trainer"})
_unit("extensions/cpu_offload/", "cpu_offload", CPU_OFFLOAD)
_unit("extensions/experiment/anticipatory_routing/", "anticipatory", {"v4"})
_unit("extensions/experiment/distmuon_bucketing/", "distmuon_bucketing")
_unit("extensions/experiment/moe_offload/", "novaswap", MOE_OFFLOAD)
_unit("extensions/mx_storage_reader/", "mx_loading", {"v4", "v41"})
_unit("extensions/torchtitan/experiments/graph_trainer/", "graph", GRAPH_TRAINER)
_unit("extensions/torchtitan/experiments/torchft/", "torchft", {"v4", "v41", "cpu_offload", "checkpoint"})
_unit("models/bert/", "bert")
_unit("models/deepseek_v4/", "v4")
_unit("models/deepseek_v4_1/", "v41")
_unit("models/qwen3_5/", "qwen", {"cpu_offload"})
_unit("ops/triton/gdn/", "qwen")
_unit("override/bert/", "bert")
_unit("override/deepseek_v4/", "v4", V4_OVERRIDES)
_unit("override/deepseek_v4_1/", "v41", V41_OVERRIDES)
_unit("override/qwen3_5/", "qwen")
_unit("patches/torch/distributed/fsdp/", "fsdp")
_unit("patches/torchft/", "torchft")

_unit(f"{TORCHAO_ADAPTOR}/converter", "torchao_converter", TORCHAO_COMMON | CONVERTER, npu=_A5_FP8)
_unit("extensions/adaptor/torchao/filters", "adaptor_filters", {"bert"}, npu=_A5_FP8)
_unit("extensions/compile/lm_head_grad_reuse", "graph", {"v41"})
_unit("extensions/components/gradient_clipping", "grad_clip", {"config", "optimizer"})
_unit("extensions/components/validation", "manifest", {"checkpoint"})
_unit("extensions/distributed/grad_accum", "grad_accum")
_unit("extensions/torchtitan/components/checkpoint", "checkpoint", {"manifest", "novaswap"})
_unit("extensions/torchtitan/components/torch_checkpointing", "torch_checkpointing", {"checkpoint"})
_unit("extensions/torchtitan/distributed/fsdp", "fsdp")
_unit("extensions/torchtitan/distributed/utils", "dist_init")
_unit("extensions/torchtitan/ep_process_group", "ep_group")
_unit("extensions/torchtitan/tools/profiler", "profiler", {"config"})
_unit("extensions/torchtitan/trainer", "trainer", {"anticipatory", "ep_group", "grad_clip", "v4", "v41"})
_unit("models/common/alignment", "alignment", COMMON_MODELS, npu=_SWIGLU | _TRAINING)
_unit("models/common/chunked_loss", "chunked_loss", COMMON_MODELS, npu=_V41_TEXT)
_unit("models/common/compile_policy", "compile_policy", COMMON_MODELS, npu=_V41_TEXT)
_unit("models/common/sharding", "sharding", COMMON_MODELS, npu=_SWIGLU | _TRAINING)
_unit("models/common/linear", "shared_linear", COMMON_MODELS, npu=_SWIGLU | _V4_MODELS | _GRAPH | _A5_V4)
_unit("ops/ascendc/fused_matmul", "fused_matmul", ASCENDC | {"architecture_check", "subprocess_probe"}, npu=_MOE)
_unit("ops/ascendc/moe_token_unpermute", "moe_routing", ASCENDC, npu=_ROUTING | _MEGA | _MULTI_RANK)
_unit("ops/ascendc/grouped_mm", "grouped_mm", ASCENDC, npu=_MOE)
_unit("ops/ascendc/mega_moe", "mega_moe")
_unit("ops/tilelang/mhc_pre_v41", "mhc_pre_v41")
_unit("override/a3_workaround", "a3_workaround", {"metadata", "v4", "v41"})
_unit("override/common/mega_moe/", "mega_moe", {"activation", "graph", "v4", "v41"})
_unit("override/common/rope", "rope_override", COMMON_OVERRIDES | {"rope_patch"}, npu=_VISION | _SWIGLU | _TRAINING)
_unit("patches/attn_gym/gather_attn", "gather_attn")
_unit("patches/torch_npu/device", "device")
_unit("patches/torch_npu/device_copy", "device_copy")
_unit("patches/torch_npu/ema_empty_shard", "ema", {"checkpoint", "optimizer"})
_unit("patches/torch_npu/inductor_runtime_estimation", "inductor_estimate")
_unit(
    "patches/torch_npu/remat_placeholder",
    "remat_placeholder",
    npu=_V41_VISION | _QWEN | _A5 | {"test_remat_placeholder.py"},
)
_unit("patches/torchtitan/config/format", "config_format", {"config", "trainer", "v4"})
_unit("patches/torchtitan/config/override", "config_override", {"config", "v4"})
_unit(
    "patches/torchtitan/distributed/fsdp",
    "fsdp",
    npu=_V41_VISION | _QWEN | {"dsv4_golden_ep2_fsdp2", "dsv41_flash_a5_4p_ep4_eager_bf16"},
)
_unit(f"{GRAPH_PATCHES}/graph_trainer_runtime_context", "graph_context", GRAPH_TRAINER, npu=_SDC | _GRAPH)
_unit("patches/torchtitan/models/deepseek_v4/mhc", "v4")
_unit("tools/checkpoint_conversion/export_quantized_hf", "quantized_export", {"block_fp8", "quant_config"})

_ao("ops/float8_ops", "float8_ops", TORCHAO_OPS, npu=_A5_FP8)
_ao("ops/kv_cache_fake_quant", "kv_fake_quant", TORCHAO_OPS)
_ao("ops/mxfp8_deepep_payload", "mxfp8_deepep_payload", TORCHAO_OPS)
_ao("ops/mxfp8_wire", "mxfp8_wire", TORCHAO_OPS, npu=_A5_FP8)
_ao("quantization/filters", "quant_filters", QUANTIZATION, npu=_A5_FP8)
_ao("quantization/quant_primitives/mx", "mx_quant", QUANTIZATION, npu=_A5_FP8)
_ao("quantization/transform", "quant_transform", QUANTIZATION | AO_HELPERS, npu=_A5_FP8)
_ao("quantized_modules/deepseek_v4/", "v4_indexer", {"v4", "module_swap"})
_ao("quantized_modules/deepseek_v4_1/attention_metadata", "v41_quant_metadata", {"v41"})
_ao("quantized_modules/deepseek_v4_1/compressor", "v41_quant_compressor", {"kv_fake_quant", "v41", "module_swap"})
_ao("quantized_modules/deepseek_v4_1/lightning_indexer", "v41_quant_indexer", V41_METADATA | {"quant_li"})
_ao("quantized_modules/deepseek_v4_1/sparse_attention", "v41_quant_attention", V41_INDEXER | {"quant_sparse_attention"})
_ao("quantized_tensors/base_quantized_tensor", "base_quantized_tensor", QUANTIZED_TENSORS | {"mx_tensor"}, npu=_A5_FP8)
_ao("quantized_tensors/dual_axis_mx_tensor", "dual_axis_mx_tensor", QUANTIZED_TENSORS, npu=_A5_FP8)
_ao("quantized_tensors/grouped_mx_tensor", "grouped_mx_tensor", QUANTIZED_TENSORS, npu=_A5_FP8)
_ao("quantized_tensors/mx_tensor", "mx_tensor", QUANTIZED_TENSORS, npu=_A5_FP8)
_ao("serialization/__init__", "torchao_registration", TORCHAO_COMMON)
_ao("serialization/export", "torchao_export", TORCHAO_COMMON)
_ao("wrapper_tensors/base_wrapper_tensor", "base_wrapper_tensor", {"ao_utils", "block_fp8"}, npu=_A5_FP8)
_ao("wrapper_tensors/block_mx_wrapper_tensor", "block_fp8", {"ao_utils", "quant_transform"})
_ao("wrapper_tensors/float8_wrapper_tensor", "float8_wrapper_tensor", {"block_fp8", "quant_transform"}, npu=_A5_FP8)
_ao("wrapper_tensors/mx_wrapper_tensor", "mx_wrapper_tensor", {"block_fp8", "quant_transform"}, npu=_A5_FP8)
