# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Single-node integration cases for Ascend 950 (A5)."""

from dataclasses import replace

from tests.integration_tests import OverrideDefinitions

# Reserve 2 minutes of the 20-minute step for cleanup and reporting.
# Whichever A5 case runs first in a fresh container pays the cold-start C++ extension build cost.
_FLASH_CASE_TIMEOUT = 180
COLD_START_CASE_TIMEOUT = 540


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


def apply_cold_start_timeout(cases: list[OverrideDefinitions]) -> list[OverrideDefinitions]:
    """Grant the first runnable A5 case the cold-start compilation timeout budget."""
    if not cases:
        return cases
    first = cases[0]
    if first.timeout is None or first.timeout >= COLD_START_CASE_TIMEOUT:
        return cases
    return [replace(first, timeout=COLD_START_CASE_TIMEOUT), *cases[1:]]


def build_a5_test_list() -> list[OverrideDefinitions]:
    return [
        _flash_case(
            "dsv4_flash_a5_4p_ep4_eager",
            "DeepSeek-V4 Flash A5 4P, EP4/FSDP4 block-FP8 eager, FP8 indexer and MXFP8 KV norm, 2 steps",
            timeout=COLD_START_CASE_TIMEOUT,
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
        _flash_case(
            "dsv4_prequantize_fallback_fsdp4",
            "DeepSeek-V4 debugmodel A5 EP1/FSDP4, mixed whitelist and unaligned wq_a fallback, 2 steps",
        ),
    ]
