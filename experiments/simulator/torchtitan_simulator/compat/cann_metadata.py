# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Use vendor shape inference instead of executing opaque metadata kernels."""

import inspect
from functools import wraps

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


def _metadata_dispatch(original, operator):
    try:
        signature = inspect.signature(original)
    except (TypeError, ValueError):
        signature = None
    if signature is None or any(
        parameter.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
        for parameter in signature.parameters.values()
    ):
        # Some vendor decorators hide the Python signature behind *args/**kwargs.
        # Bind against the actual dispatcher schema, including keyword-only
        # boundaries and defaults; do not infer shapes or execute device code.
        signature = inspect.Signature(
            [
                inspect.Parameter(
                    argument.name,
                    inspect.Parameter.KEYWORD_ONLY if argument.kwarg_only else inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    default=argument.default_value if argument.has_default_value() else inspect.Parameter.empty,
                )
                for argument in operator._schema.arguments
            ]
        )
    schema_names = {argument.name for argument in operator._schema.arguments}

    @wraps(original)
    def metadata(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        unknown = set(bound.arguments) - schema_names
        if unknown:
            raise RuntimeError(f"Metadata Python/dispatcher contract differs: {original.__name__}: {unknown}")
        values = {
            name: value.to("meta") if isinstance(value, torch.Tensor) else value
            for name, value in bound.arguments.items()
        }
        if not any(isinstance(value, torch.Tensor) for value in values.values()):
            raise ValueError("Metadata shape inference requires explicit tensor metadata")
        return operator(**values)

    return metadata


def _install_meta_device_redirects(scope) -> dict[str, tuple[object, str]]:
    """Keep defective vendor Meta metadata kernels off hardware NPU allocations."""
    operators: dict[str, tuple[object, str]] = {}
    library = torch.library.Library("cann_ops_transformer", "IMPL", "Meta")
    scope.defer(library._destroy)
    for name in METADATA_OPERATORS:
        operator = getattr(torch.ops.cann_ops_transformer, name).default
        qualified = f"cann_ops_transformer::{name}"
        if not torch._C._dispatch_has_kernel_for_dispatch_key(qualified, "Meta"):
            raise RuntimeError(f"Vendor metadata has no Meta implementation: {qualified}")
        native_meta = torch.library.get_kernel(operator, "Meta")
        required = {"num_heads_q": 8, "num_heads_k": 1, "num_heads_kv": 1, "head_dim": 128, "topk": 512}
        probe_arguments: dict[str, object] = {
            argument.name: required[argument.name]
            for argument in operator._schema.arguments
            if argument.name in required and not argument.has_default_value()
        }
        probe_arguments["cu_seqlens_q"] = torch.empty(2, device="meta", dtype=torch.int32)
        probe = _MetadataDeviceMode()
        with torch._C._EnableTorchFunction(), probe:
            native_meta.call_boxed(torch._C.DispatchKeySet(torch._C.DispatchKey.Meta), **probe_arguments)

        def corrected_meta(*args, _native=native_meta, **kwargs):
            # Operator dispatch disables TorchFunction modes on entry. Restore
            # them only inside this defective vendor Meta implementation.
            with torch._C._EnableTorchFunction(), _MetadataDeviceMode():
                return _native.call_boxed(torch._C.DispatchKeySet(torch._C.DispatchKey.Meta), *args, **kwargs)

        if probe.redirected:
            library.impl(name, corrected_meta)
        operators[name] = (operator, str(operator._schema))
    return operators


def install_metadata_dispatch(scope, owner):
    """Replace declared call-site bindings, retaining vendor schemas and shapes."""
    operators = _install_meta_device_redirects(scope)
    installed = {}
    for name, (operator, schema) in operators.items():
        original = getattr(owner, name)
        scope.replace(owner, name, _metadata_dispatch(original, operator))
        installed[name] = schema
    return installed


def _lift_kernel_frame_to_meta(frame):
    """Lift CPU KernelFrame tensors to Meta for shape-only metadata inference."""
    from dataclasses import replace

    if frame is None:
        return None
    if frame.cu_seqlens.device.type != "cpu":
        return frame
    return replace(
        frame,
        cu_seqlens=frame.cu_seqlens.to("meta"),
        seqused=frame.seqused.to("meta"),
        residual=None if frame.residual is None else frame.residual.to("meta"),
    )


def install_v4_1_metadata_dispatch(scope):
    """Route V4.1 AI_CPU metadata builders through vendor Meta shape inference."""
    from importlib import import_module

    operators = _install_meta_device_redirects(scope)
    sparse_owner = import_module("torchtitan_npu.override.deepseek_v4_1.sparse_attn.ascendc")
    indexer_owner = import_module("torchtitan_npu.override.deepseek_v4_1.lightning_indexer.ascendc")

    original_aicpu = sparse_owner.build_aicpu_metadata
    original_indexer = indexer_owner.build_indexer_metadata

    @wraps(original_aicpu)
    def meta_aicpu_metadata(*, ratio, q, swa_k, cmp_k, geometry):
        return original_aicpu(
            ratio=ratio,
            q=_lift_kernel_frame_to_meta(q),
            swa_k=_lift_kernel_frame_to_meta(swa_k),
            cmp_k=_lift_kernel_frame_to_meta(cmp_k),
            geometry=geometry,
        )

    @wraps(original_indexer)
    def meta_indexer_metadata(*, ratio, q, cmp_k, geometry):
        return original_indexer(
            ratio=ratio,
            q=_lift_kernel_frame_to_meta(q),
            cmp_k=_lift_kernel_frame_to_meta(cmp_k),
            geometry=geometry,
        )

    scope.replace(sparse_owner, "build_aicpu_metadata", meta_aicpu_metadata)
    scope.replace(indexer_owner, "build_indexer_metadata", meta_indexer_metadata)
    return {name: schema for name, (_, schema) in operators.items()}
