# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
from dataclasses import replace

from tests.integration_tests import OverrideDefinitions

_OPTIONAL_RECIPES = "tests.integration_tests.v4_optional_recipes"


def build_deepseek_v4_hmc_megamoe_test_list() -> list[OverrideDefinitions]:
    return [
        OverrideDefinitions(
            test_name=name,
            test_descr=description,
            env_vars={"MODULE": "torchtitan_npu_recipes.tests.ci.deepseek_v4", "CONFIG": name},
            expected_steps=((1, 2, 3),),
            ngpu=2,
            check_loss=False,
            timeout=1800,
        )
        for name, description in (
            ("dsv4_hmc_megamoe_ep2_fsdp2", "DeepSeek-V4 eager BF16 MegaMoE with EP2 and FSDP2"),
            ("dsv4_hmc_megamoe_ep2_graph_trainer", "DeepSeek-V4 BF16 MegaMoE with EP2 and GraphTrainer"),
        )
    ]


def build_deepseek_v4_checkpoint_resume_test_list() -> list[OverrideDefinitions]:
    """Compare two resumed steps with uninterrupted FSDP2/EP2 training."""
    checkpoint_case = OverrideDefinitions(
        env_vars={"MODULE": "tests.integration_tests.optimizer_config", "CONFIG": "deepseek_v4_swap_checkpoint"},
        override_args=[(), ("--resume-step=2",)],
        test_descr="DeepSeek-V4 AdamW NovaSwap checkpoint FSDP2 EP2 exact resume",
        test_name="dsv4_checkpoint_resume_ep2_fsdp2",
        expected_steps=((1, 2, 3, 4), (3, 4)),
        ngpu=2,
        check_loss=False,
        check_resume=True,
    )
    lora_checkpoint_case = replace(
        checkpoint_case,
        test_name="dsv4_lora_resume_ep2_fsdp2",
        test_descr="DeepSeek-V4 LoRA checkpoint resume EP2/FSDP2",
        env_vars={"MODULE": "tests.integration_tests.lora_config", "CONFIG": "deepseek_v4_lora_resume"},
        override_args=[(), ("--resume-step=2",)],
    )
    muon_checkpoint_case = replace(
        checkpoint_case,
        test_name="dsv4_muon_checkpoint_resume_ep2_fsdp2",
        test_descr="DeepSeek-V4 Muon + AdamW NovaSwap checkpoint with indexer auxiliary loss",
        env_vars={"MODULE": "tests.integration_tests.optimizer_config", "CONFIG": "deepseek_v4_muon_swap_checkpoint"},
    )
    return [checkpoint_case, lora_checkpoint_case, muon_checkpoint_case]


def build_deepseek_v4_quantized_test_list() -> list[OverrideDefinitions]:
    ep_cases = [
        OverrideDefinitions(
            test_name=name,
            test_descr=f"DeepSeek-V4 {description}, two eager training steps on A5",
            env_vars={
                "MODULE": "tests.integration_tests.deepep_config",
                "CONFIG": name,
                "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:False",
            },
            ngpu=2,
            check_loss=False,
            expected_steps=((1, 2),),
            timeout=1800,
        )
        for name, description in (
            ("dsv4_deepep_mxfp8_ep2_fsdp2", "DeepEP MXFP8"),
            ("dsv4_moonep_mxfp8_ep2_fsdp2", "MoonEP MXFP8 with BlockMX experts"),
            ("dsv4_moonep_bf16_transport_ep2_fsdp2", "MoonEP BF16 transport with BlockMX experts"),
            ("dsv4_moonep_all_mxfp8_ep2_fsdp2", "MoonEP MXFP8 with MX experts"),
            ("dsv4_moonep_mxfp8_weight_payload_ep2_fsdp2", "MoonEP remote weight and scale verification"),
        )
    ]
    return [
        *ep_cases,
        OverrideDefinitions(
            test_name="dsv4_mxfp8_standard_alltoall_ep2",
            test_descr="DeepSeek-V4 Standard AllToAll MXFP8, two eager training steps on A5",
            env_vars={"MODULE": _OPTIONAL_RECIPES, "CONFIG": "dsv4_mxfp8_standard_alltoall_ep2"},
            ngpu=2,
            check_loss=False,
            expected_steps=((1, 2),),
        ),
        OverrideDefinitions(
            test_name="dsv4_mxfp4_communication_fsdp2",
            test_descr="MXFP4 QAT communication, two forward/backward/optimizer steps on A5",
            env_vars={"MODULE": _OPTIONAL_RECIPES, "CONFIG": "dsv4_mxfp4_communication_fsdp2"},
            ngpu=2,
            check_loss=False,
            expected_steps=((1, 2),),
        ),
        OverrideDefinitions(
            ngpu=2,
            test_name="dsv4_lora_block_fp8_ep2_fsdp2",
            test_descr="DeepSeek-V4 block-FP8 base and floating LoRA training EP2/FSDP2",
            env_vars={"MODULE": "tests.integration_tests.lora_config", "CONFIG": "deepseek_v4_lora_quantized_training"},
            expected_steps=((1, 2),),
            check_loss=False,
        ),
    ]


def _build_grain_sft_case() -> OverrideDefinitions:
    """Opt in with official V4 assets and a short, supervised JSONL corpus."""
    assets = os.environ.get("DSV4_SFT_ASSETS", "")
    dataset = os.environ.get("DSV4_SFT_DATASET", "")
    return OverrideDefinitions(
        test_name="dsv4_grain_sft",
        test_descr="DeepSeek-V4 native Grain SFT: two eager training steps",
        disabled=not (assets and dataset),
        ngpu=1,
        timeout=600,
        env_vars={
            "MODULE": _OPTIONAL_RECIPES,
            "CONFIG": "dsv4_grain_sft",
            "DSV4_SFT_ASSETS": assets,
            "DSV4_SFT_DATASET": dataset,
        },
        expected_steps=((1, 2),),
        # External assets/corpus have no fixed golden loss. This checks completion only.
        check_loss=False,
    )


def build_deepseek_v4_test_list() -> list[OverrideDefinitions]:
    return [
        _build_grain_sft_case(),
        OverrideDefinitions(
            test_name="dsv4_anticipatory_recovery",
            test_descr="DeepSeek-V4 CLI loss spike, native checkpoint rollback and route replay",
            env_vars={
                "MODULE": "tests.integration_tests.ci_recipes",
                "CONFIG": "dsv4_anticipatory_recovery",
                "TRAIN_FILE": "tests.integration_tests.anticipatory_routing",
            },
            ngpu=1,
            timeout=600,
            check_loss=False,
        ),
        OverrideDefinitions(
            test_name="dsv4_lora_ep2_fsdp2",
            test_descr="DeepSeek-V4 LoRA A/B training, frozen base and PEFT export EP2/FSDP2",
            env_vars={"MODULE": "tests.integration_tests.lora_config", "CONFIG": "deepseek_v4_lora_training"},
            ngpu=2,
            check_loss=False,
            check_resume=False,
            expected_steps=((1, 2),),
        ),
        OverrideDefinitions(
            test_name="dsv4_golden_1rank",
            test_descr="DeepSeek-V4 golden 1rank",
            ngpu=1,
            env_vars={"MODULE": "tests.integration_tests.ci_recipes", "CONFIG": "dsv4_golden_1rank"},
        ),
        OverrideDefinitions(
            test_name="dsv4_golden_ep2_fsdp2",
            test_descr="DeepSeek-V4 golden ep2 fsdp2",
            ngpu=2,
            env_vars={"MODULE": "tests.integration_tests.ci_recipes", "CONFIG": "dsv4_golden_ep2_fsdp2"},
        ),
        OverrideDefinitions(
            test_name="dsv4_smla_1rank_aot_eager",
            test_descr="DeepSeek-V4 SMLA 1rank aot_eager",
            ngpu=1,
            env_vars={"MODULE": "tests.integration_tests.ci_recipes", "CONFIG": "dsv4_smla_1rank_aot_eager"},
            check_loss=False,
        ),
        OverrideDefinitions(
            test_name="dsv4_smla_ep2_fsdp2",
            test_descr="DeepSeek-V4 SMLA ep2 fsdp2",
            ngpu=2,
            env_vars={"MODULE": "tests.integration_tests.ci_recipes", "CONFIG": "dsv4_smla_ep2_fsdp2"},
            check_loss=False,
        ),
    ]
