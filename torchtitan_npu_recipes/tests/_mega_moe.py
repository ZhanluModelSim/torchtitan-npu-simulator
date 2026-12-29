# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared MegaMoE configuration for the DeepSeek-V4 and V4.1 test recipes."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torchtitan_npu.extensions.torchtitan.trainer import TrainerEx


def with_hmc_megamoe(
    config: TrainerEx.Config,
    *,
    use_fx: bool = False,
    forward_dispatch_dtype: str | None = None,
    token_reduction: str | None = None,
) -> TrainerEx.Config:
    # HMC owns dispatch and activation inside routed experts only.
    replaced = (
        "torchtitan_npu.override.common.token_dispatcher.asc",
        "torchtitan_npu.override.common.token_dispatcher.asc_deepep",
        "torchtitan_npu.override.common.swiglu_group.asc",
    )
    config.override.imports = [
        entry for entry in config.override.imports if (entry[0] if isinstance(entry, tuple) else entry) not in replaced
    ]

    kwargs: dict[str, object] = {}
    quantization = config.extension.quantization
    if quantization.enable_quantized_training and quantization.recipe == "all_block_fp8":
        kwargs["precision"] = "block_fp8"
    if use_fx:
        kwargs["use_fx"] = True
    if forward_dispatch_dtype is not None:
        kwargs["forward_dispatch_dtype"] = forward_dispatch_dtype
    if token_reduction is not None:
        kwargs["token_reduction"] = token_reduction

    target = "torchtitan_npu.override.common.mega_moe.hmc"
    config.override.imports.append((target, kwargs) if kwargs else target)
    return config
