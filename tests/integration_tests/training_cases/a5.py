# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A5 training cases; suite composition lives in .github/ci/suites.json."""

from tests.integration_tests import OverrideDefinitions

from .common import CC12M_ASSETS, DSV4_ASSETS, DSV41_ASSETS, DSV41_MULTIMODAL_ASSETS, case_defaults

DSV41_A5_ASSETS = {**CC12M_ASSETS}


def build_test_list() -> list[OverrideDefinitions]:
    common = case_defaults()
    return [
        OverrideDefinitions(
            test_name="dsv4_flash_a5_8p_cp2_ep8_eager",
            test_descr="a5_01: DSV4 Flash A5 1x8P CP2 EP8 block-FP8 eager",
            device="a5",
            nnodes=1,
            ngpu=8,
            **{**common, "required_env": DSV4_ASSETS},
        ),
        OverrideDefinitions(
            test_name="dsv4_flash_a5_8p_cp1_ep8_compile",
            test_descr="a5_02: DSV4 Flash A5 1x8P CP1 EP8 block-FP8 compile",
            device="a5",
            nnodes=1,
            ngpu=8,
            **{**common, "required_env": DSV4_ASSETS},
        ),
        OverrideDefinitions(
            test_name="dsv41_text_a5_8p_cp2_ep8_eager",
            test_descr="a5_03: DSV4.1 Flash A5 1x8P text CP2 EP8 eager",
            device="a5",
            nnodes=1,
            ngpu=8,
            **{**common, "required_env": DSV41_ASSETS},
        ),
        OverrideDefinitions(
            test_name="dsv41_flash_a5_8p_cp1_ep8_compile",
            test_descr="a5_04: DSV4.1 Flash A5 1x8P multimodal compile",
            device="a5",
            nnodes=1,
            ngpu=8,
            env_vars=dict(DSV41_A5_ASSETS),
            **{**common, "required_env": DSV41_MULTIMODAL_ASSETS},
        ),
    ]
