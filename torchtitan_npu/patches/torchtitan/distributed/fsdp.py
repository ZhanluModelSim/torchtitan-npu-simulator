# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Upstream-PR: https://github.com/pytorch/torchtitan/pull/5774
# Upstream-PR: https://github.com/pytorch/torchtitan/pull/5789

"""Backport TorchTitan 0.4.0 FSDP precision preservation and encoder stacked-Linear sharding.

Retain the released decoder and MTP sharding implementations while backporting
module-owned precision policy construction (#5774). Also forward
``linear_param_shard_placements`` in ``apply_fsdp_to_multimodal_encoder`` (#5789)
so stacked ``Linear(num_linears > 1)`` parameters shard along matrix rows instead
of dim 0, matching ``apply_fsdp_to_decoder``.

Remove the precision policy backport when the pinned TorchTitan dependency
includes #5774, and remove the multimodal encoder wrapper when it includes #5789.
Delete this patch module once both upstream PRs are included in the dependency.
"""

from functools import wraps
from inspect import signature
from typing import Any

import torch
import torchtitan.distributed.fsdp
import torchtitan.models.deepseek_v3.mtp
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import CPUOffloadPolicy, DataParallelMeshDims, MixedPrecisionPolicy
from torchtitan.models.base.module import Module

_original_apply_fsdp_to_decoder = torchtitan.distributed.fsdp.apply_fsdp_to_decoder
_decoder_signature = signature(_original_apply_fsdp_to_decoder)
_original_apply_fsdp_to_multimodal_encoder = torchtitan.distributed.fsdp.apply_fsdp_to_multimodal_encoder


def mixed_precision_policy(
    module: nn.Module,
    *,
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype,
    cast_forward_inputs: bool = True,
) -> MixedPrecisionPolicy:
    """Preserve declared parameters in the wider of their own and compute dtype."""
    preserved = {
        id(param)
        for _, param in Module.named_preserve_dtype_params(module)  # pyrefly: ignore [missing-attribute]
    }

    def param_dtype_override_fn(param: nn.Parameter) -> torch.dtype | None:
        return torch.promote_types(param.dtype, param_dtype) if id(param) in preserved else None

    # The pinned Torch 2.15 provides this field; older CI images have 2.14 types.
    return MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        cast_forward_inputs=cast_forward_inputs,
        param_dtype_override_fn=param_dtype_override_fn if preserved else None,  # pyrefly: ignore [unexpected-keyword]
    )


@wraps(_original_apply_fsdp_to_decoder)
def _apply_fsdp_to_decoder(*args, **kwargs) -> None:
    bound = _decoder_signature.bind(*args, **kwargs)
    if bound.arguments.get("param_dtype_override_fn") is None:
        policy = mixed_precision_policy(
            bound.arguments["model"],
            param_dtype=bound.arguments["param_dtype"],
            reduce_dtype=bound.arguments["reduce_dtype"],
            cast_forward_inputs=False,
        )
        bound.arguments["param_dtype_override_fn"] = (
            policy.param_dtype_override_fn  # pyrefly: ignore [missing-attribute]
        )
    _original_apply_fsdp_to_decoder(*bound.args, **bound.kwargs)


def _encoder_uses_linear_param_shard_placements(fn: Any) -> bool:
    """Return whether an encoder FSDP helper already references ``linear_param_shard_placements``."""
    seen: set[int] = set()
    current = fn
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        code = getattr(current, "__code__", None)
        if code is not None and "linear_param_shard_placements" in code.co_names:
            return True
        current = getattr(current, "__wrapped__", None)
    return False


@wraps(_original_apply_fsdp_to_multimodal_encoder)
def _apply_fsdp_to_multimodal_encoder(
    encoder: nn.Module,
    dp_mesh: DeviceMesh,
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype,
    reshard_after_forward_policy: str = "default",
    pp_enabled: bool = False,
    cpu_offload: bool = False,
    *,
    dp_mesh_dims: DataParallelMeshDims | None = None,
) -> None:
    """Apply FSDP to a multimodal encoder, preserving dtypes and sharding stacked Linear rows."""
    policy_fn = getattr(torchtitan.distributed.fsdp, "mixed_precision_policy", mixed_precision_policy)
    fsdp_config: dict[str, Any] = {
        "mesh": dp_mesh,
        "mp_policy": policy_fn(encoder, param_dtype=param_dtype, reduce_dtype=reduce_dtype),
        "reshard_after_forward": torchtitan.distributed.fsdp.get_fsdp_reshard_after_forward_policy(
            reshard_after_forward_policy, pp_enabled=pp_enabled
        ),
        "dp_mesh_dims": dp_mesh_dims,
    }
    if cpu_offload:
        fsdp_config["offload_policy"] = CPUOffloadPolicy()
    if stacked_param_placements := torchtitan.distributed.fsdp.linear_param_shard_placements(encoder):
        fsdp_config["shard_placement_fn"] = stacked_param_placements.get
    torchtitan.distributed.fsdp.fully_shard(encoder, **fsdp_config)


def apply() -> None:
    """Update the canonical FSDP helpers and the release's captured decoder binding."""
    if not hasattr(torchtitan.distributed.fsdp, "mixed_precision_policy"):
        torchtitan.distributed.fsdp.mixed_precision_policy = (  # pyrefly: ignore [missing-attribute]
            mixed_precision_policy
        )
        torchtitan.distributed.fsdp.apply_fsdp_to_decoder = _apply_fsdp_to_decoder

        # Decoder resolves its import at call time; MTP captures this one globally.
        # V4's captured MTP helper keeps the same function and reads this binding.
        torchtitan.models.deepseek_v3.mtp.apply_fsdp_to_decoder = _apply_fsdp_to_decoder

    if not _encoder_uses_linear_param_shard_placements(torchtitan.distributed.fsdp.apply_fsdp_to_multimodal_encoder):
        torchtitan.distributed.fsdp.apply_fsdp_to_multimodal_encoder = _apply_fsdp_to_multimodal_encoder


apply()
