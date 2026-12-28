# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Grouped logging helpers for TorchAO-NPU config converters."""

from __future__ import annotations

__all__ = ["GroupedConverterLogger", "bind_prequantize_diagnostics"]

import logging
from collections import defaultdict

# TODO: Switch to torchtitan.config.format once upstream pytorch/torchtitan#6315 lands.
from torchtitan_npu.patches.torchtitan.config.format import fold_indexed_paths


def bind_prequantize_diagnostics(model_parts, parallelism_context) -> None:
    """Share one warning registry across the local layers of this pipeline stage."""
    meshes = (parallelism_context.get_optional_mesh(axis) for axis in ("dp", "cp", "tp"))
    report = all(mesh is None or mesh.get_local_rank() == 0 for mesh in meshes)
    seen = set() if report else None
    for model in model_parts:
        for fqn, module in model.named_modules():
            for param in module.parameters(recurse=False):
                local = getattr(param, "_local_tensor", param)
                if getattr(getattr(local, "weight_config", None), "fsdp_prequantize", False):
                    parts = [p for p in fqn.split(".") if p not in ("_checkpoint_wrapped_module", "_orig_mod")]
                    name = ".".join("*" if p.isdecimal() else p for p in parts)
                    module._fsdp_prequantize_diagnostics = (name or type(module).__qualname__, seen)
                    break


class GroupedConverterLogger:
    """Aggregate per-node converter logs at INFO while preserving DEBUG details."""

    def __init__(self, converter: object) -> None:
        cls = converter if isinstance(converter, type) else type(converter)
        self._logger = logging.getLogger(cls.__module__)
        self._name = f"{cls.__module__}.{cls.__qualname__}"
        self._groups: dict[str, list[str]] = defaultdict(list)

    def record(self, detail: str, fqn: str, *, debug_detail: str | None = None) -> None:
        self._logger.debug("[Converter] %s: %s %s", self._name, fqn, debug_detail or detail)
        self._groups[detail].append(fqn)

    def flush(self) -> None:
        for detail, fqns in self._groups.items():
            self._logger.info(
                "[Converter] %s: %s matched=%d fqns=%s",
                self._name,
                detail,
                len(fqns),
                fold_indexed_paths(fqns),
            )
        self._groups.clear()
