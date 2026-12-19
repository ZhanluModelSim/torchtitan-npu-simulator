# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Source: https://gitcode.com/ascend-nova/novaswap
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Global swap API keyed by globally unique tensor names."""

from collections.abc import Sequence

import torch

# TORCHTITAN-NPU MOD: resolve the copied backend from the plugin package.
# Remove when: this backend is moved to a shared upstream swap package.
from .swap_engine import SwapEngine
from .swap_ir import ActionManager, SwapAction
from .swap_registry import SwapGroupRegistration, SwapRegistry

metainfo = {}


def register_tensor(tensor: torch.Tensor | Sequence[torch.Tensor], tensor_name: str) -> None:
    SwapRegistry.register_tensor(tensor, tensor_name)


def offload_many(names: list[str]) -> None:
    SwapEngine.offload_many(names)


def restore_many(names: list[str]) -> None:
    SwapEngine.restore_many(names)


def offload_snapshot_many(names: list[str], tensors: list[torch.Tensor]) -> None:
    SwapEngine.offload_snapshot_many(names, tensors)


def offload_snapshot(name: str, tensor: torch.Tensor) -> None:
    """Start D2H with an independent restore target for a checkpoint cache entry."""
    SwapEngine.offload_snapshot(name, tensor)


def register_group(
    tensors: Sequence[torch.Tensor],
    tensor_name: str,
) -> SwapGroupRegistration:
    """Register a packed multi-tensor payload and return its byte layout."""
    return SwapRegistry.register_group(tuple(tensors), tensor_name)


def pop_tensor_by_name(tensor_name: str, *, device_waited: bool = False):
    """Return a payload, optionally retiring its WAIT_DEVICE-protected H2D asynchronously."""
    if device_waited:
        SwapEngine.remove_device_waited(tensor_name)
    else:
        SwapEngine.remove(tensor_name)
    entry = SwapRegistry.pop_entry_by_name(tensor_name)
    return None if entry is None else entry.payload


def remove_tensor(tensor_name: str):
    SwapEngine.remove(tensor_name)
    entry = SwapRegistry.remove_entry_by_name(tensor_name)
    return None if entry is None else entry.payload


def clear_tensors() -> None:
    SwapEngine.reset()
    SwapRegistry.clear_tensors()


def get_all_tensor_names():
    return SwapRegistry.get_all_tensor_names()


def register_hook(hook_name: str) -> None:
    SwapRegistry.register_hook(hook_name)
    SwapEngine.on_operator_hook(hook_name)


def remove_hook(hook_name: str):
    return SwapRegistry.remove_hook(hook_name)


def clear_hooks() -> None:
    SwapRegistry.clear_hooks()


def get_hook_registry():
    return SwapRegistry.get_hook_registry()


def execute(tensor_name: str, action_type: str) -> None:
    SwapEngine.execute(SwapAction(tensor_name, "", action_type))


def restore(tensor_name: str) -> None:
    """Submit an idempotent restore of a previously offloaded payload."""
    execute(tensor_name, "H2D")


def wait_device_if_needed(tensor_name: str) -> None:
    """Make a restored payload visible to the current stream exactly once."""
    execute(tensor_name, "WAIT_DEVICE")


def offload(tensor_name: str) -> None:
    """Submit D2H for one payload."""
    execute(tensor_name, "D2H")


def submit(tensor_name: str, action_type: str, hook_name: str) -> None:
    ActionManager.add_action(SwapAction(tensor_name, hook_name, action_type))


def clear_actions() -> None:
    ActionManager.clear()


def get_handle_phase(tensor_name: str) -> str | None:
    return SwapEngine.handle_phase(tensor_name)


def get_d2h_cpu_buffer(tensor_name: str) -> torch.Tensor:
    return SwapEngine.get_d2h_cpu_buffer(tensor_name)


def wait_for_device_release(tensor_name: str) -> None:
    """Wait until a D2H operation has retired this tensor's NPU storage."""
    SwapEngine.wait_for_device_release(tensor_name)


def shutdown() -> None:
    SwapEngine.shutdown()
