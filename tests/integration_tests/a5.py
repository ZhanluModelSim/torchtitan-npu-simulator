# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Single-node integration cases for Ascend 950 (A5)."""

from tests.integration_tests import OverrideDefinitions

# Reserve 2 minutes of the 20-minute step for cleanup and reporting.
# The first V4 case also pays the cold-start compilation cost.
_FLASH_CASE_TIMEOUT = 180


def _flash_case(test_name: str, test_descr: str, timeout: int = _FLASH_CASE_TIMEOUT) -> OverrideDefinitions:
    return OverrideDefinitions(
        test_name=test_name,
        test_descr=test_descr,
        ngpu=4,
        env_vars={
            "MODULE": "tests.integration_tests.v4_optional_recipes",
            "CONFIG": test_name,
        },
        expected_steps=((1, 2),),
        check_loss=False,  # The A5 recipes have no frozen numerical baseline.
        timeout=timeout,
    )


def build_a5_test_list() -> list[OverrideDefinitions]:
    return [
        _flash_case(
            "dsv4_flash_a5_4p_ep4_eager",
            "DeepSeek-V4 Flash A5 4P, EP4/FSDP4 block-FP8 eager, FP8 indexer and MXFP8 KV norm, 2 steps",
            timeout=540,
        ),
        _flash_case(
            "dsv4_flash_a5_4p_ep4_eager_bf16",
            "DeepSeek-V4 Flash A5 4P, EP4/FSDP4 BF16 eager, 2 steps",
        ),
        _flash_case(
            "dsv41_flash_a5_4p_ep4_eager_bf16",
            "DeepSeek-V4.1 Flash A5 4P, EP4/FSDP4 BF16 eager, 2 steps",
        ),
        _flash_case(
            "dsv41_flash_a5_4p_ep4_eager_block_fp8",
            "DeepSeek-V4.1 Flash A5 4P, EP4/FSDP4 block-FP8 eager, 2 steps",
        ),
    ]
