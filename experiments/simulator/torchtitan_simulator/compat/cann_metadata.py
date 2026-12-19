# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Use vendor shape inference instead of executing opaque metadata kernels."""

from functools import partial

import torch
from torch.overrides import TorchFunctionMode

METADATA_OPERATORS = (
    "lightning_indexer_metadata",
    "sparse_flash_mla_metadata",
    "sparse_flash_mla_grad_metadata",
    "sparse_lightning_indexer_kl_loss_grad_metadata",
)


class _MetadataDeviceMode(TorchFunctionMode):
    """Constrain explicit vendor Meta allocations to the Meta device.

    Some vendor Meta functions themselves request device='npu'. The mode
    exists only while running metadata shape inference, never model compute.
    """

    def __init__(self):
        self.redirected = False

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        device = kwargs.get("device")
        if device is not None and torch.device(device).type in {"npu", "privateuseone"}:
            self.redirected = True
            kwargs["device"] = torch.device("meta")
        return func(*args, **kwargs)


def _cpu_to_meta(operator, *args, **kwargs):
    # Only the AI_CPU calls need shape-only tensors. The surrounding native
    # planner still reads the values in its original CPU document frames.
    return operator(
        *(value.to("meta") if isinstance(value, torch.Tensor) else value for value in args),
        **{name: value.to("meta") if isinstance(value, torch.Tensor) else value for name, value in kwargs.items()},
    )


def _install_meta_device_redirect(library, name, operator):
    qualified = operator._schema.name
    if not torch._C._dispatch_has_kernel_for_dispatch_key(qualified, "Meta"):
        raise RuntimeError(f"Vendor metadata has no Meta implementation: {qualified}")
    native_meta = torch.library.get_kernel(operator, "Meta")
    meta_keys = torch._C.DispatchKeySet(torch._C.DispatchKey.Meta)

    def corrected_meta(*args, **kwargs):
        # Dispatcher entry disables TorchFunction modes. Restore them inside
        # shape inference so a defective vendor factory cannot allocate on NPU.
        with torch._C._EnableTorchFunction(), _MetadataDeviceMode():
            return native_meta.call_boxed(meta_keys, *args, **kwargs)

    required = {"num_heads_q": 8, "num_heads_k": 1, "num_heads_kv": 1, "head_dim": 128, "topk": 512}
    probe_arguments = {
        argument.name: required[argument.name]
        for argument in operator._schema.arguments
        if argument.name in required and not argument.has_default_value()
    }
    probe_arguments["cu_seqlens_q"] = torch.empty(2, device="meta", dtype=torch.int32)
    probe = _MetadataDeviceMode()
    with torch._C._EnableTorchFunction(), probe:
        native_meta.call_boxed(meta_keys, **probe_arguments)
    if probe.redirected:
        library.impl(name, corrected_meta)


def install_metadata_dispatch(scope) -> dict[str, str]:
    """Enable the vendor metadata operators for native CPU planning in simulation."""
    cpu_library = torch.library.Library("cann_ops_transformer", "IMPL", "CPU")
    scope.defer(cpu_library._destroy)
    meta_library = torch.library.Library("cann_ops_transformer", "IMPL", "Meta")
    scope.defer(meta_library._destroy)

    installed = {}
    for name in METADATA_OPERATORS:
        operator = getattr(torch.ops.cann_ops_transformer, name).default
        _install_meta_device_redirect(meta_library, name, operator)
        if not torch._C._dispatch_has_kernel_for_dispatch_key(operator._schema.name, "CPU"):
            cpu_library.impl(name, partial(_cpu_to_meta, operator))
        installed[name] = str(operator._schema)
    return installed
