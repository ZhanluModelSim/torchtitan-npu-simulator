# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A3 training cases; suite composition lives in .github/ci/suites.json."""

from tests.integration_tests import OverrideDefinitions

from .common import CC12M_ASSETS, DSV4_ASSETS, DSV41_MULTIMODAL_ASSETS, case_defaults

# Disable VMM expandable_segments on 16P A3 DSV4 to avoid CANN 9.3.0 devmm halMemMap SDMA faults during AllGather.
DSV4_A3_ASSETS = {"PYTORCH_NPU_ALLOC_CONF": "expandable_segments:False"}
DSV41_A3_ASSETS = {**CC12M_ASSETS}


def build_test_list() -> list[OverrideDefinitions]:
    common = case_defaults()
    return [
        OverrideDefinitions(
            test_name="dsv4_flash_a3_16p_cp2_ep8_eager",
            test_descr="a3_01: DSV4 Flash A3 1x16P CP2 EP8 eager BF16",
            device="a3",
            nnodes=1,
            ngpu=16,
            env_vars=dict(DSV4_A3_ASSETS),
            **{**common, "required_env": DSV4_ASSETS},
        ),
        OverrideDefinitions(
            test_name="dsv41_flash_a3_8p_multimodal_cpt_eager",
            test_descr="a3_03: DSV4.1 Flash A3 1x8P multimodal CPT eager",
            device="a3",
            nnodes=1,
            ngpu=8,
            env_vars=dict(DSV41_A3_ASSETS),
            **{**common, "required_env": DSV41_MULTIMODAL_ASSETS},
        ),
        OverrideDefinitions(
            test_name="dsv41_flash_a3_8p_multimodal_cpt_compile",
            test_descr="a3_04: DSV4.1 Flash A3 1x8P multimodal CPT compile",
            device="a3",
            nnodes=1,
            ngpu=8,
            env_vars=dict(DSV41_A3_ASSETS),
            **{**common, "required_env": DSV41_MULTIMODAL_ASSETS},
        ),
    ]
