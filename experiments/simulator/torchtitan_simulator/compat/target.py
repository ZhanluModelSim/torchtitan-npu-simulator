# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Select override geometry from the requested logical device, not the host."""

import sys
from importlib import import_module

_A5_ONLY_MODELS = frozenset({"deepseek_v4_1"})
_A5_ONLY_CONFIG_PREFIXES = ("deepseek_v4_1_",)


def validate_target_selection(
    target: str,
    *,
    config_name: str | None = None,
    model_name: str | None = None,
) -> None:
    if target not in {"non_a5", "a5"}:
        raise ValueError("target_npu_device_type must be 'non_a5' or 'a5'")
    if target != "a5" and (
        model_name in _A5_ONLY_MODELS or (config_name is not None and config_name.startswith(_A5_ONLY_CONFIG_PREFIXES))
    ):
        raise ValueError(
            "DeepSeek-V4.1 simulator capture requires target_npu_device_type='a5'; "
            "its A5 override recipe is not verified on Meta under 'non_a5'."
        )


def install_target_selection(scope, target, *, model_name: str | None = None):
    validate_target_selection(target, model_name=model_name)
    is_a5 = target == "a5"
    owner = import_module("torchtitan_npu.override")
    if not hasattr(owner, "_IS_A5"):
        raise RuntimeError("Native override device selection contract requires review")
    patched_modules: set[str] = set()
    for name, module in list(sys.modules.items()):
        if (name == "torchtitan_npu.override" or name.startswith("torchtitan_npu.override.")) and (
            module is not None and "_IS_A5" in vars(module)
        ):
            scope.replace(module, "_IS_A5", is_a5)
            patched_modules.add(name)

    def _restore_late_override_imports() -> None:
        restored = owner._IS_A5
        for name, module in list(sys.modules.items()):
            if (
                name.startswith("torchtitan_npu.override.")
                and name not in patched_modules
                and module is not None
                and "_IS_A5" in vars(module)
                and vars(module)["_IS_A5"] is is_a5
            ):
                module._IS_A5 = restored  # type: ignore[attr-defined]

    scope.defer(_restore_late_override_imports)
    return {"target_npu_device_type": target, "device_selection_bindings": len(patched_modules)}
