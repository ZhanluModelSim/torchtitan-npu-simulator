# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared layer identity for saved-activation and static-memory attribution."""

import re

_LAYER_PATH_PATTERN = re.compile(
    r"(?:^|\.)((?:(?:mtp_)?layers|student\.(?:backbone\.vision|action)\.blocks)\.\d+)(?:\.|$)"
)
_CHECKPOINT_WRAPPER_SEGMENT = "._checkpoint_wrapped_module"
_CHECKPOINT_WRAPPER_PREFIX = "_checkpoint_wrapped_module."


def activation_layer_scope(module_path: str) -> str:
    match = _LAYER_PATH_PATTERN.search(module_path)
    return match.group(1) if match else ""


def parameter_layer_scope(param_name: str) -> str:
    """Attribute a parameter FQN to its decoder/MTP layer or top-level module."""
    cleaned = param_name.replace(_CHECKPOINT_WRAPPER_SEGMENT, "")
    if cleaned.startswith(_CHECKPOINT_WRAPPER_PREFIX):
        cleaned = cleaned.removeprefix(_CHECKPOINT_WRAPPER_PREFIX)
    layer = activation_layer_scope(cleaned)
    if layer:
        return layer
    top = cleaned.partition(".")[0]
    return top or "unattributed"


def layer_scope_sort_key(layer: str) -> tuple[int, int, str]:
    scope = activation_layer_scope(layer)
    if scope:
        return (1 if scope.startswith("mtp_layers.") else 0, int(scope.rsplit(".", 1)[1]), layer)
    return (2, 0, layer)
