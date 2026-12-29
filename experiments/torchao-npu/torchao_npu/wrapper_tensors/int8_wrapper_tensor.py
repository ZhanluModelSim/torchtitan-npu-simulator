# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Parameter wrapper for BERT W8A8 integer QAT."""

__all__ = ["Int8TrainingWeightWrapperTensor"]

import torch
from torch import nn

from torchao_npu.quantization.quant_configs import Int8QuantizeConfig
from torchao_npu.quantization.transform import register_parameter_swap_handler
from torchao_npu.wrapper_tensors.base_wrapper_tensor import BaseTrainingWeightWrapperTensor


def _to_int8_then_mm(*args):
    """Load the INT8 matmul implementation only when a wrapped weight runs."""
    from torchao_npu.ops.int8_ops import to_int8_then_mm

    return to_int8_then_mm(*args)


class _UnwrapWeight(torch.autograd.Function):
    """Expose the wrapped parameter data without breaking its gradient edge."""

    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(ctx, wrapper_tensor):
        return wrapper_tensor._data

    @staticmethod
    # pyrefly: ignore [bad-override]
    def backward(ctx, grad_output):
        return grad_output


class Int8TrainingWeightWrapperTensor(BaseTrainingWeightWrapperTensor):
    """Run linear projections with W8A8 operands while storing FP parameters."""

    _data: torch.Tensor
    weight_config: Int8QuantizeConfig
    activation_config: Int8QuantizeConfig

    def __init__(
        self,
        tensor: torch.Tensor,
        weight_config: Int8QuantizeConfig | None = None,
        activation_config: Int8QuantizeConfig | None = None,
    ):
        if not isinstance(weight_config, Int8QuantizeConfig):
            raise ValueError("Int8TrainingWeightWrapperTensor requires Int8QuantizeConfig for weights")
        if not isinstance(activation_config, Int8QuantizeConfig):
            raise ValueError("Int8TrainingWeightWrapperTensor requires Int8QuantizeConfig for activations")
        if weight_config.quant_mode != "perchannel":
            raise ValueError("W8A8 weights require perchannel quantization")
        if activation_config.quant_mode != "pertoken":
            raise ValueError("W8A8 activations require pertoken quantization")
        super().__init__(tensor, weight_config=weight_config, activation_config=activation_config)

    def to_inference_weight(self) -> torch.Tensor:
        return self._data

    # Required by the Tensor dispatch protocol to intercept linear algebra ops.
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        if func in (torch.mm, torch.Tensor.mm):
            op = cls._mm
        elif func in (torch.matmul, torch.Tensor.matmul):
            op = cls._matmul
        elif func is torch.nn.functional.linear:
            op = cls._linear
        elif func in (torch.addmm, torch.Tensor.addmm):
            op = cls._addmm
        else:
            with torch._C.DisableTorchFunctionSubclass():
                return func(*args, **kwargs)

        if "input" in kwargs:
            kwargs = kwargs.copy()
            args = (kwargs.pop("input"), *args)
        return op(*args, **kwargs)

    @classmethod
    def _mm(cls, activation, mat2, *, out=None):
        if activation.ndim != 2:
            raise ValueError("W8A8 mm expects a two-dimensional input")
        return cls._matmul(activation, mat2, out=out)

    @classmethod
    def _matmul(cls, activation, other, *, out=None):
        if out is not None:
            raise NotImplementedError("W8A8 training does not support out=")
        if isinstance(activation, cls) or not isinstance(other, cls):
            raise TypeError("W8A8 matmul expects a floating-point input and wrapped right-hand weight")
        weight_t = _UnwrapWeight.apply(other)
        with torch._C.DisableTorchFunctionSubclass():
            return _to_int8_then_mm(activation, weight_t, other.activation_config, other.weight_config)

    @classmethod
    def _linear(cls, activation, weight, bias=None):
        if isinstance(activation, cls) or not isinstance(weight, cls):
            raise TypeError("W8A8 linear expects a floating-point input and wrapped weight")
        weight_data = _UnwrapWeight.apply(weight)
        if weight_data.ndim != 2:
            raise ValueError("W8A8 linear requires a two-dimensional weight")
        with torch._C.DisableTorchFunctionSubclass():
            output = _to_int8_then_mm(activation, weight_data.t(), weight.activation_config, weight.weight_config)
            return output if bias is None else output + bias

    @classmethod
    def _addmm(cls, bias, mat1, mat2, *, beta=1, alpha=1, out=None):
        if isinstance(bias, cls):
            raise TypeError("W8A8 addmm requires an unwrapped additive input")
        product = cls._mm(mat1, mat2, out=out)
        bias = bias.expand_as(product)
        if beta == 0:
            # addmm ignores NaN and Inf in the additive input when beta is zero.
            bias = torch.fill(bias, 0)
        elif beta != 1:
            bias = bias * beta
        if alpha == 0:
            return bias + torch.fill(product, 0)
        return torch.add(bias, product, alpha=alpha)


@register_parameter_swap_handler(Int8QuantizeConfig)
def _(
    module: nn.Module,
    param_fqn: str,
    param: nn.Parameter,
    extra_args: tuple[object, ...] = (),
):
    from torchao_npu.configs import ParamSwapConfig

    config = extra_args[0]
    if not isinstance(config, ParamSwapConfig):
        raise ValueError(f"extra_args[0] must be ParamSwapConfig, got {type(config).__name__}")
    if not isinstance(config.activation_config, Int8QuantizeConfig):
        raise ValueError("W8A8 ParamSwapConfig requires Int8QuantizeConfig activation_config")
    if not isinstance(config.weight_config, Int8QuantizeConfig):
        raise ValueError("W8A8 ParamSwapConfig requires Int8QuantizeConfig weight_config")
    return nn.Parameter(
        data=Int8TrainingWeightWrapperTensor(
            param.data.detach(),
            activation_config=config.activation_config,
            weight_config=config.weight_config,
        ),
        requires_grad=param.requires_grad,
    )


# Safe-unpickling allowlist: DCP loads checkpoints with torch.load(weights_only=True).
torch.serialization.add_safe_globals([Int8TrainingWeightWrapperTensor])
