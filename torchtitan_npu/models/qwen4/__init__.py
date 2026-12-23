# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from torchtitan.protocols.model_spec import ModelSpec

from .model import Qwen4Model
from .parallelize import parallelize_qwen4
from .state_dict_adapter import Qwen4StateDictAdapter


def model_registry(flavor: str) -> ModelSpec:
    if flavor not in {"debug", "checkpoint"}:
        raise ValueError(f"Unknown Qwen4 flavor {flavor!r}")
    model = Qwen4Model.Config(from_checkpoint=flavor == "checkpoint")
    return ModelSpec(
        name="qwen4",
        flavor=flavor,
        model=model,
        parallelize_fn=parallelize_qwen4,
        pipelining_fn=None,
        post_optimizer_build_fn=None,
        state_dict_adapter=Qwen4StateDictAdapter,
    )
