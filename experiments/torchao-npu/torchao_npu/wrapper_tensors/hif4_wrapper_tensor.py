# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import warnings

import torch
from torch import Tensor, nn
from torchao.prototype.moe_training.utils import unwrap_weight

from torchao_npu.configs import ParamSwapConfig
from torchao_npu.ops.hif4_ops import to_hif4_then_bmm, to_hif4_then_grouped_mm, to_hif4_then_matmul, to_hif4_then_mm
from torchao_npu.quantization.quant_configs import HiF4QuantizeConfig
from torchao_npu.quantization.transform import register_parameter_swap_handler
from torchao_npu.wrapper_tensors.base_wrapper_tensor import BaseTrainingWeightWrapperTensor


class HiF4TrainingWeightWrapperTensor(BaseTrainingWeightWrapperTensor):
    weight_config: HiF4QuantizeConfig
    activation_config: HiF4QuantizeConfig

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if "input" in kwargs and func in (torch.mm, torch.matmul, torch.bmm, torch._grouped_mm, nn.functional.linear):
            kwargs = kwargs.copy()
            kwargs["x"] = kwargs.pop("input")
        with torch._C.DisableTorchFunctionSubclass():
            if func in (torch.mm, Tensor.mm):
                return cls._hif4_mm(*args, **kwargs)
            if func in (torch.matmul, Tensor.matmul, Tensor.__matmul__):
                return cls._hif4_matmul(*args, **kwargs)
            if func in (torch.bmm, Tensor.bmm):
                return cls._hif4_bmm(*args, **kwargs)
            if func is torch._grouped_mm:
                return cls._hif4_grouped_mm(*args, **kwargs)
            if func is nn.functional.linear:
                return cls._hif4_linear(*args, **kwargs)
            if func in (torch.addmm, Tensor.addmm):
                # The base wrapper would unwrap the weight and bypass HiF4.
                raise NotImplementedError("HiF4 does not support addmm")
            return func(*args, **kwargs)

    @classmethod
    def _operands(cls, x, weight, out=None):
        if not isinstance(weight, cls) or isinstance(x, cls):
            raise ValueError("HiF4 requires the wrapped weight as the right operand")
        if out is not None:
            raise NotImplementedError("HiF4 training does not support out=")
        return unwrap_weight(weight), weight.activation_config, weight.weight_config

    @classmethod
    def _hif4_mm(cls, x, mat2, *, out=None, out_dtype=None):
        if x.ndim != 2:
            raise ValueError("HiF4 mm requires a 2D input")
        result = to_hif4_then_mm(x, *cls._operands(x, mat2, out))
        return result.to(out_dtype) if out_dtype is not None else result

    @classmethod
    def _hif4_bmm(cls, x, mat2, *, out=None, out_dtype=None):
        result = to_hif4_then_bmm(x, *cls._operands(x, mat2, out))
        return result.to(out_dtype) if out_dtype is not None else result

    @classmethod
    def _hif4_matmul(cls, x, other, *, out=None):
        return to_hif4_then_matmul(x, *cls._operands(x, other, out))

    @classmethod
    def _hif4_grouped_mm(cls, x, mat2, offs=None, bias=None, out_dtype=None):
        if offs is None or bias is not None:
            raise NotImplementedError("HiF4 grouped MM requires offs and no bias")
        weight, activation_config, weight_config = cls._operands(x, mat2)
        result = to_hif4_then_grouped_mm(x, weight, offs, activation_config, weight_config)
        return result.to(out_dtype) if out_dtype is not None else result

    @classmethod
    def _hif4_linear(cls, x, weight, bias=None):
        raw, activation_config, weight_config = cls._operands(x, weight)
        result = to_hif4_then_matmul(x, raw.mT, activation_config, weight_config)
        return result if bias is None else result + bias


torch.serialization.add_safe_globals([HiF4TrainingWeightWrapperTensor])


@register_parameter_swap_handler(HiF4QuantizeConfig)
def _wrap_hif4(
    module: nn.Module, param_fqn: str, param: nn.Parameter, extra_args: tuple[object, ...] = ()
) -> nn.Parameter:
    if param.ndim < 2:
        # Linear adds its bias after matmul. Warn only for other skipped parameters.
        if extra_args and param_fqn.rsplit(".", 1)[-1] != "bias":
            warnings.warn(f"Skipping {param_fqn}: HiF4 matmul requires a matrix or batched weights", stacklevel=2)
        return param

    config = extra_args[0] if extra_args else None
    if not isinstance(config, ParamSwapConfig):
        raise ValueError("HiF4 parameter wrapping requires a ParamSwapConfig")
    wrapped = HiF4TrainingWeightWrapperTensor(param.data, config.weight_config, config.activation_config)
    return nn.Parameter(wrapped, requires_grad=param.requires_grad)
