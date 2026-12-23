# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4.1 integration suites and runner expectations."""

import os
from dataclasses import replace

from tests.integration_tests import OverrideDefinitions

_CI_RECIPES = "torchtitan_npu_recipes.tests.ci.deepseek_v4_1"
_LORA_RECIPES = "tests.integration_tests.v41_lora_config"
_VISION_PENDING = "vision migration is outside the current text migration"
_MUON_PENDING = "Muon LoRA/context-parallel integration migration is pending"


def _pypto_skip_reason():
    from torchtitan_npu.override import _IS_A5

    if _IS_A5:
        return "PyPTO CSA requires A3"
    from torchtitan_npu.ops.pypto.compressed_sparse_attention import compressed_sparse_attention as ops

    return None if ops.is_available() else "PyPTO runtime unavailable"


def dsv41_cp2_pypto():
    from tests.integration_tests.deepseek_cp import dsv41_cp2_chunk

    config = dsv41_cp2_chunk()
    module = "torchtitan_npu.override.deepseek_v4_1.sparse_attn"
    imports = config.override.imports
    imports[imports.index((f"{module}.asc", {}))] = f"{module}.pypto"
    return config


def build_deepseek_v4_1_test_list() -> list[OverrideDefinitions]:
    text = OverrideDefinitions(
        test_name="dsv41_lora_engram_ep2_fsdp2",
        test_descr="V4.1 LoRA with frozen Engram, adapter updates and PEFT export",
        env_vars={"MODULE": _LORA_RECIPES, "CONFIG": "deepseek_v4_1_lora_adamw_training"},
        expected_steps=((1, 2),),
        ngpu=2,
        check_loss=False,
    )
    multimodal = replace(
        text,
        test_name="dsv41_lora_multimodal_ep2_fsdp2",
        test_descr="V4.1 image-conditioned LoRA with frozen vision and Engram",
        env_vars={"MODULE": _LORA_RECIPES, "CONFIG": "deepseek_v4_1_lora_multimodal_training"},
        skip_reason=_VISION_PENDING,
    )
    text_cases = [
        OverrideDefinitions(
            test_name=name,
            test_descr=description,
            env_vars={"MODULE": _CI_RECIPES, "CONFIG": name},
            expected_steps=((1, 2, 3),),
            ngpu=ngpu,
            check_loss=False,
            timeout=1800,
        )
        for name, description, ngpu in (
            ("dsv41_text_no_engram_adamw_1p", "V4.1 text reference attention/indexer with eager AdamW on one NPU", 1),
            ("dsv41_text_engram_adamw_1p", "V4.1 Host Engram and virtual AdamW on one NPU", 1),
            ("dsv41_text_engram_adamw_ep2_fsdp2_noac", "V4.1 Host Engram, virtual AdamW and EP2/FSDP2 without AC", 2),
            ("dsv41_text_engram_adamw_ep2_fsdp2", "V4.1 Host Engram, virtual AdamW, EP2/FSDP2 and FullAC", 2),
        )
    ]
    pypto = OverrideDefinitions(
        test_name="dsv41_cp2_pypto",
        test_descr="V4.1 Flash A3 BF16 PyPTO CSA with document CP2",
        env_vars={"MODULE": __name__, "CONFIG": "dsv41_cp2_pypto", "TRAIN_FILE": __name__},
        expected_steps=((1, 2),),
        ngpu=2,
        check_loss=False,
        skip_reason=_pypto_skip_reason(),
    )
    return [text, multimodal, *text_cases, pypto]


def build_deepseek_v4_1_hmc_megamoe_test_list() -> list[OverrideDefinitions]:
    return [
        OverrideDefinitions(
            test_name="dsv41_text_hmc_megamoe_ep4_fsdp2",
            test_descr="V4.1 eager BF16 text with MegaMoE, EP4 and FSDP2",
            env_vars={
                "MODULE": _CI_RECIPES,
                "CONFIG": "deepseek_v4_1_debugmodel_text_hmc_megamoe",
            },
            override_args=[()],
            expected_steps=((1, 2, 3),),
            ngpu=4,
            check_loss=False,
            timeout=1800,
        ),
        OverrideDefinitions(
            test_name="dsv41_text_hmc_megamoe_ep4_graph_trainer",
            test_descr="V4.1 BF16 text with MegaMoE, EP4 and GraphTrainer",
            env_vars={
                "MODULE": "torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4_1",
                "CONFIG": "graph_trainer_deepseek_v4_1_debugmodel_text_hmc_megamoe",
            },
            override_args=[()],
            expected_steps=((1, 2, 3),),
            ngpu=4,
            check_loss=False,
            timeout=1800,
        ),
    ]


def build_deepseek_v4_1_graph_engram_test_list() -> list[OverrideDefinitions]:
    # Base and Auto Overlap exercise distinct graph builders/runners.
    return [
        OverrideDefinitions(
            test_name=f"dsv41_host_engram_{mode}_fsdp8_ep8",
            test_descr=f"V4.1 {mode} joint graph with Host SparseAdam and EP row ownership",
            env_vars={
                "MODULE": "tests.integration_tests.engram_graph",
                "CONFIG": mode,
                "TRAIN_FILE": "tests.integration_tests.engram_graph",
                "HCCL_DETERMINISTIC": "true",
                "CLOSE_MATMUL_K_SHIFT": "1",
                "PYTHONHASHSEED": "42",
            },
            expected_steps=((1, 2, 3),),
            ngpu=8,
            check_loss=False,
            timeout=1800,
        )
        for mode in ("basic", "auto")
    ]


def build_deepseek_v4_1_graph_cp_test_list() -> list[OverrideDefinitions]:
    return [
        OverrideDefinitions(
            test_name="dsv41_graph_cp2_engram_ga2",
            test_descr="V4.1 document CP2/GA2 with Host Engram, default passes and EP overlap",
            env_vars={
                "MODULE": "tests.integration_tests.engram_graph",
                "CONFIG": "cp2_ga2",
                "TITAN_LOG_LEVEL": "INFO",
                "TRAIN_FILE": "tests.integration_tests.engram_graph",
                "HCCL_DETERMINISTIC": "true",
                "CLOSE_MATMUL_K_SHIFT": "1",
                "PYTHONHASHSEED": "42",
                "TASK_QUEUE_ENABLE": "1",
            },
            expected_steps=((1, 2, 3),),
            ngpu=4,
            check_loss=False,
            timeout=1800,
        )
    ]


def build_deepseek_v4_1_checkpoint_test_list(
    *,
    optimizers: tuple[str, ...] = ("AdamW", "Muon"),
    include_adapter_only: bool = True,
) -> list[OverrideDefinitions]:
    case = build_deepseek_v4_1_test_list()[0]
    result = [
        replace(
            case,
            test_name=f"dsv41_lora_{optimizer.lower()}_resume_ep2_fsdp2",
            test_descr=f"V4.1 LoRA {optimizer} exact native checkpoint resume",
            override_args=[(), ("--resume-step=2",)],
            expected_steps=((1, 2, 3, 4), (3, 4)),
            check_resume=True,
            env_vars={"MODULE": _LORA_RECIPES, "CONFIG": f"deepseek_v4_1_lora_{optimizer.lower()}_resume"},
            skip_reason=_MUON_PENDING if optimizer == "Muon" else None,
        )
        for optimizer in optimizers
    ]
    if include_adapter_only and "Muon" in optimizers:
        result.append(
            replace(
                case,
                test_name="dsv41_lora_muon_adapter_only_resume_ep2_fsdp2",
                test_descr="V4.1 LoRA Muon adapter-only resume with five exact post-resume steps",
                override_args=[(), ("--resume-step=5",)],
                expected_steps=(tuple(range(1, 11)), tuple(range(6, 11))),
                check_resume=True,
                env_vars={"MODULE": _LORA_RECIPES, "CONFIG": "deepseek_v4_1_lora_muon_adapter_only_resume"},
                skip_reason=_MUON_PENDING,
            )
        )
    return result


def build_deepseek_v4_1_local_compile_test_list() -> list[OverrideDefinitions]:
    """A5 EP8 training with the production multimodal tokenizer and CC12M fixture."""
    return [
        OverrideDefinitions(
            test_name="dsv41_a5_block_fp8_local_compile",
            test_descr="V4.1 Flash A5 8P, EP8 block FP8, full remat and localcompile",
            ngpu=8,
            env_vars={
                "MODULE": _CI_RECIPES,
                "CONFIG": "deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_local_compile",
                "TORCHINDUCTOR_NPU_BACKEND": "ascendc",
                "TORCHINDUCTOR_COMPILE_THREADS": "2",
            },
            required_env=("HF_ASSETS_PATH",),
            expected_steps=(tuple(range(1, 41)),),
            check_loss=False,
            timeout=1800,
        )
    ]


def build_deepseek_v4_1_quantized_test_list() -> list[OverrideDefinitions]:
    return [
        replace(
            case,
            test_name=case.test_name.replace("_resume_", "_block_fp8_resume_"),
            env_vars={
                "MODULE": _LORA_RECIPES,
                "CONFIG": f"deepseek_v4_1_lora_{optimizer.lower()}_quantized_resume",
            },
        )
        for optimizer in ("AdamW", "Muon")
        for case in build_deepseek_v4_1_checkpoint_test_list(optimizers=(optimizer,), include_adapter_only=False)
    ]


def build_deepseek_v4_1_golden_test_list() -> list[OverrideDefinitions]:
    return [
        OverrideDefinitions(
            test_descr="DeepSeek-V4.1 golden debugmodel 2p fsdp2 ep2 exact loss",
            test_name="dsv41_golden_2p_ep2_fsdp2",
            ngpu=2,
            env_vars={"MODULE": _CI_RECIPES, "CONFIG": "dsv41_golden_2p_ep2_fsdp2"},
            timeout=7200,
        ),
    ]


def build_deepseek_v4_1_fused_test_list() -> list[OverrideDefinitions]:
    """Opt-in A3 multimodal packing/fusion/Muon case requiring vision fixtures.

    The multimodal forward currently fails in aclnnIndex with DT_COMPLEX64
    inputs on the 2026-09-20 PTA build, independently of runner configuration.
    """
    return [
        OverrideDefinitions(
            test_descr="V4.1 multimodal A3 fused/Muon",
            test_name="dsv41_multimodal_muon_2p",
            ngpu=2,
            env_vars={"MODULE": _CI_RECIPES, "CONFIG": "dsv41_multimodal_muon_2p"},
            check_loss=False,
            expected_steps=((1, 2),),
            timeout=3600,
            skip_reason=_VISION_PENDING,
        )
    ]


def build_deepseek_v4_1_reference_multimodal_test_list() -> list[OverrideDefinitions]:
    cpt = OverrideDefinitions(
        test_name="dsv41_multimodal_cpt_reference_ep2_fsdp2",
        test_descr="V4.1 CPT reference attention with Host Engram, FullAC and virtual AdamW",
        env_vars={"MODULE": _CI_RECIPES, "CONFIG": "dsv41_multimodal_cpt_reference_ep2_fsdp2"},
        expected_steps=((1, 2, 3),),
        ngpu=2,
        check_loss=False,
        timeout=1800,
        skip_reason=_VISION_PENDING,
    )
    # Structured SFT requires a matched official tokenizer/encoding pair.
    tokenizer = os.environ.get("DSV41_SFT_TOKENIZER_PATH")
    fixture = os.environ.get("DSV41_SFT_FIXTURE_PATH")
    if not tokenizer or not fixture:
        return [cpt]
    return [
        cpt,
        replace(
            cpt,
            test_name="dsv41_multimodal_sft_reference_ep2_fsdp2",
            test_descr="V4.1 official-encoding SFT with Host Engram, FullAC and virtual AdamW",
            env_vars={
                "MODULE": _CI_RECIPES,
                "CONFIG": "dsv41_multimodal_sft_reference_ep2_fsdp2",
                "DSV41_SFT_FIXTURE_PATH": fixture,
                "HF_ASSETS_PATH": tokenizer,
            },
        ),
    ]


if __name__ == "__main__":
    from unittest.mock import patch

    from torchtitan_npu.ops.pypto.compressed_sparse_attention import compressed_sparse_attention as ops
    from torchtitan_npu.ops.pypto.compressed_sparse_attention.compressed_sparse_attention import (
        _get_grad_kernel,
        _get_value_kernel,
    )
    from torchtitan_npu.override.deepseek_v4_1.sparse_attn.a3_csa import A3CompressedAttention
    from torchtitan_npu.train import main

    # Each worker must run nonempty PyPTO forward and backward without falling back.
    with (
        patch.object(A3CompressedAttention, "apply", side_effect=AssertionError("Unexpected tiled CSA")),
        patch.object(ops, "_get_value_kernel", wraps=_get_value_kernel) as forward,
        patch.object(ops, "_get_grad_kernel", wraps=_get_grad_kernel) as backward,
    ):
        main()
        forward.assert_called()
        backward.assert_called()
