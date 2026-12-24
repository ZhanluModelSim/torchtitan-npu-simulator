# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model-owned definitions for A3, A5 and Nightly training."""

from tests.integration_tests import OverrideDefinitions

from . import a3, a5, nightly


def build_test_list() -> list[OverrideDefinitions]:
    return [*a3.build_test_list(), *a5.build_test_list(), *nightly.build_test_list()]
