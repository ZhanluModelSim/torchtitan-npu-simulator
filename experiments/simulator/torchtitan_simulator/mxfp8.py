# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this repository.

"""Model-agnostic MXFP8 training quantization for simulator-native models.

The TorchAO-NPU converter is config-tree driven and therefore works naturally
for TorchTitan models whose modules are declared through ``Config`` nodes.  The
A8 Omni/ETD presets contain hand-built module trees, so apply the same native
MXFP8 parameter swap directly after Meta initialization and before parallelize.
This keeps the captured graph, memory plan and optimizer manifest aligned with
the production MXFP8 compute path while preserving FP32 master weights.
"""

from __future__ import annotations

import torch

_SKIP_WEIGHT_TOKENS = (
    ".router.",
    "router.weight",
    "lm_head.weight",
    ".table.weight",
    ".modality_",
)
_COMPUTE_WEIGHT_TOKENS = (
    ".attention.",
    ".attn.",
    ".q_proj.",
    ".k_proj.",
    ".v_proj.",
    ".o_proj.",
    ".out_gate.",
    ".ffn.",
    ".moe.",
    ".shared_experts.",
    ".shared.",
    ".experts.",
    ".routed_experts.",
)


def _is_mxfp8_parameter(name: str, parameter: torch.nn.Parameter) -> bool:
    """Select compute projections and routed-expert tensors; keep routers high precision."""
    if parameter.ndim not in (2, 3) or any(token in name for token in _SKIP_WEIGHT_TOKENS):
        return False
    if parameter.ndim == 3:
        return True
    return any(token in name for token in _COMPUTE_WEIGHT_TOKENS)


def apply_simulator_mxfp8(model: torch.nn.Module) -> list[str]:
    """Wrap selected FP32 master weights with the native MXFP8 training wrapper.

    Returns the logical parameter names that now use MXFP8 compute. The wrapper
    keeps the master dtype, FP32 optimizer identity and gradient contract, while
    intercepting linear and grouped-matmul computations with E4M3 codes and
    E8M0 scales.
    """
    from torchao_npu.wrapper_tensors.mx_wrapper_tensor import MXTrainingWeightWrapperTensor
    from torchtitan_npu.extensions.adaptor.torchao.param_swaps import mxfp8_param_swap

    swap = mxfp8_param_swap()
    if swap.activation_config is None or swap.weight_config is None:
        raise ValueError("MXFP8 quantization requires both activation and weight configs")
    if type(swap.activation_config) is not type(swap.weight_config):
        raise ValueError("MXFP8 activation and weight configs must use the same representation")

    quantized: list[str] = []
    for name, parameter in model.named_parameters():
        if hasattr(parameter.data, "weight_config"):
            raise ValueError(f"Parameter {name} is already quantized")
        if not parameter.requires_grad or not _is_mxfp8_parameter(name, parameter):
            continue
        wrapped = MXTrainingWeightWrapperTensor(
            parameter.detach(),
            activation_config=swap.activation_config,
            weight_config=swap.weight_config,
        )
        # Assigning a wrapper subclass through ``Parameter.data`` is rejected
        # for Meta tensors because the wrapper has a different tensor type.
        # Re-register the parameter object instead.  This preserves the FQN,
        # master-weight dtype and optimizer visibility while allowing the
        # wrapper's __torch_dispatch__ path to intercept the projection.
        owner_name, parameter_name = name.rsplit(".", 1) if "." in name else ("", name)
        owner = model.get_submodule(owner_name) if owner_name else model
        owner._parameters[parameter_name] = torch.nn.Parameter(
            wrapped, requires_grad=parameter.requires_grad
        )
        quantized.append(name)
    if not quantized:
        raise ValueError("MXFP8 quantization selected no compute weights")
    return quantized
