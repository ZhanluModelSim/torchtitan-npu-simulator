# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from torchtitan_npu.extensions.adaptor.torchao.filters import match_config_fqn_glob


def test_match_config_fqn_glob_matches_one_layer_component():
    match = match_config_fqn_glob(
        ".bert.encoder.layer.*.intermediate.dense",
        ".bert.encoder.layer.*.output.dense",
    )

    assert match(None, "bert.encoder.layer.0.intermediate.dense")
    assert match(None, "bert.encoder.layer.23.output.dense")
    assert not match(None, "bert.encoder.layer.0.attention.output.dense")
    assert not match(None, "bert.encoder.layer.0.intermediate.dense.weight")
