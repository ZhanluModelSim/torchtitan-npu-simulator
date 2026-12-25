# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Observe the tensors autograd actually saves for backward."""

from __future__ import annotations

import weakref
from dataclasses import dataclass

import torch

from torchtitan_simulator.capture.dispatch_capture import get_active_capture
from torchtitan_simulator.compat.torchao_capture import mx_tensor_types


@dataclass(frozen=True, slots=True, weakref_slot=True)
class _SavedTensorHandle:
    tensor: torch.Tensor
    slot_ids: tuple[int, ...]
    requires_grad: bool


_SIMULATOR_ATTRIBUTE_PREFIX = "_torchtitan_simulator_"


def _copy_simulator_attributes(source: torch.Tensor, packed: torch.Tensor) -> None:
    """Carry simulator capture facts across the detach introduced by packing.

    ``detach`` returns a new Python tensor object, so simulator-side grouping
    facts recorded as Python attributes (for example retained grouped-matmul
    sizes) would otherwise be invisible when autograd unpacks the handle.
    """
    attributes = getattr(source, "__dict__", None)
    if not attributes:
        return
    for name, value in list(attributes.items()):
        if name.startswith(_SIMULATOR_ATTRIBUTE_PREFIX):
            setattr(packed, name, value)


def _release_saved_slot(capture_ref, slot_id):
    capture = capture_ref()
    if capture is not None and get_active_capture() is capture:
        capture.record_autograd_saved_tensor_release(slot_id)


class AutogradSavedTensorCapture:
    """Saved-tensor hook that preserves data while recording slot metadata."""

    def __init__(self) -> None:
        self._context: object | None = None

    def __enter__(self) -> AutogradSavedTensorCapture:
        self._context = torch.autograd.graph.saved_tensors_hooks(
            self._pack,
            self._unpack,
        )
        self._context.__enter__()  # type: ignore[union-attr]
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> bool:
        assert self._context is not None
        return bool(self._context.__exit__(exc_type, exc_value, traceback))  # type: ignore[union-attr]

    @staticmethod
    def _pack(tensor: torch.Tensor) -> _SavedTensorHandle:
        capture = get_active_capture()
        names = type(tensor).tensor_data_names if isinstance(tensor, mx_tensor_types()) else ()
        components = (getattr(tensor, name) for name in names) if names else (tensor,)
        slot_ids = (
            tuple(
                slot
                for component in components
                if (slot := capture.record_autograd_saved_tensor_pack(component)) is not None
            )
            if capture is not None
            else ()
        )
        # Hooks must not retain the original tensor. ``detach`` shares its
        # storage and is the documented identity-preserving hook pattern.
        if capture is None:
            packed = tensor.detach()
        else:
            with capture.suspend_recording():
                packed = tensor.detach()
        _copy_simulator_attributes(tensor, packed)
        handle = _SavedTensorHandle(packed, slot_ids, tensor.requires_grad)
        if capture is not None:
            for slot_id in slot_ids:
                weakref.finalize(handle, _release_saved_slot, weakref.ref(capture), slot_id)
        return handle

    @staticmethod
    def _unpack(handle: _SavedTensorHandle) -> torch.Tensor:
        capture = get_active_capture()
        if capture is not None:
            for slot_id in handle.slot_ids:
                capture.record_autograd_saved_tensor_unpack(slot_id)
            if handle.requires_grad:
                capture.expect_saved_tensor_unpack_detach(handle.tensor)
        return handle.tensor
