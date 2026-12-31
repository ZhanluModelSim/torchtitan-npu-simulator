# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import nn
from torchao.core.config import AOBaseConfig
from torchao.quantization.qat import QATConfig, QATStep
from torchao.quantization.qat.fake_quantize_config import (
    FakeQuantizeConfigBase,
    Float8FakeQuantizeConfig,
    _infer_fake_quantize_configs,
)
from torchao.quantization.quant_api import Float8DynamicActivationFloat8WeightConfig
from torchao.quantization.transform_module import register_quantize_module_handler

from torchao_npu.quantization.filters import ParameterFilterFn, _is_parameter, _is_parameter_with_wrapped_data
from torchao_npu.quantization.quant_configs import (
    BlockMXQuantizeConfig,
    HiF4QuantizeConfig,
    HiF8QuantizeConfig,
    Int8QuantizeConfig,
    MXQuantizeConfig,
)
from torchao_npu.quantization.transform import (
    _get_parameter_swap_handler,
    _replace_params_with_custom_fn_if_matches_filter,
    unwrap_param,
)

_ACTIVATION_CONFIG_TYPES = (
    Float8FakeQuantizeConfig,
    MXQuantizeConfig,
    HiF4QuantizeConfig,
    HiF8QuantizeConfig,
    Int8QuantizeConfig,
)
_WEIGHT_CONFIG_TYPES = (*_ACTIVATION_CONFIG_TYPES, BlockMXQuantizeConfig)


class ParamSwapConfig(QATConfig):
    """
    Config for low-precision training with parameter wrapping, to be used with
    :func:`~torchao.quantization.quant_api.quantize_`.

    Extends :class:`~torchao.quantization.qat.QATConfig` to reuse its
    prepare/convert machinery. Unlike module-level QAT (which replaces
    ``torch.nn.Linear`` modules with ``FakeQuantizedLinear``), ParamSwap wraps
    matched ``nn.Parameter`` data with a training-time tensor wrapper subclass
    (``BaseTrainingWeightWrapperTensor``). This intercepts computation ops
    (``torch.mm``, ``torch._grouped_mm``, etc.) via ``__torch_function__`` and
    applies the subclass-specific precision transform — fake-quantize with
    straight-through estimator, or real low-precision matmul — to the weights.

    The workflow follows the same two-step pattern:

    1. Prepare: wraps matched parameters with ``BaseTrainingWeightWrapperTensor``
    2. Convert: converts ``BaseTrainingWeightWrapperTensor`` to inference weights
       via the wrapper's ``to_inference_weight``

    Supported configs: FP8 row-wise
    (:class:`~torchao.quantization.qat.fake_quantize_config.Float8FakeQuantizeConfig`),
    NPU MX block-wise
    (:class:`~torchao_npu.quantization.quant_configs.MXQuantizeConfig`),
    NPU Block MX
    (:class:`~torchao_npu.quantization.quant_configs.BlockMXQuantizeConfig`),
    NPU HiF4 group-wise (:class:`~torchao_npu.quantization.quant_configs.HiF4QuantizeConfig`),
    NPU HiF8 per-tensor
    (:class:`~torchao_npu.quantization.quant_configs.HiF8QuantizeConfig`), or
    W8A8 integer QAT
    (:class:`~torchao_npu.quantization.quant_configs.Int8QuantizeConfig`).
    """

    def __init__(
        self,
        base_config: AOBaseConfig | None = None,
        activation_config: FakeQuantizeConfigBase | None = None,
        weight_config: FakeQuantizeConfigBase | None = None,
        *,
        step: QATStep = QATStep.PREPARE,
        params_filter_fn: ParameterFilterFn = _is_parameter,
    ):
        # Private: ConfigJSONEncoder iterates ``__dict__`` and skips ``_``
        # keys, so a public function attribute breaks checkpoint export.
        self._params_filter_fn = params_filter_fn
        super().__init__(base_config, activation_config, weight_config, step=step)

    @property
    def params_filter_fn(self) -> ParameterFilterFn:
        return self._params_filter_fn

    @params_filter_fn.setter
    def params_filter_fn(self, fn: ParameterFilterFn) -> None:
        # lora rebinds after construction; decode restores ``_is_parameter``.
        self._params_filter_fn = fn

    def __post_init__(self):
        torch._C._log_api_usage_once("torchao.prototype.param_swap.ParamSwapConfig")
        if self.activation_config is not None and type(self.activation_config) not in _ACTIVATION_CONFIG_TYPES:
            raise ValueError(
                f"Unsupported activation_config for ParamSwapConfig: {type(self.activation_config).__name__}"
            )
        if self.weight_config is not None and type(self.weight_config) not in _WEIGHT_CONFIG_TYPES:
            raise ValueError(f"Unsupported weight_config for ParamSwapConfig: {type(self.weight_config).__name__}")

        if isinstance(self.activation_config, HiF4QuantizeConfig) != isinstance(self.weight_config, HiF4QuantizeConfig):
            raise ValueError("HiF4 requires both activation_config and weight_config to be HiF4QuantizeConfig.")

        super().__post_init__()

        # Upstream QATConfig.__post_init__ coerces `self.step = self.step.lower()`, which
        # stores the lowercase string ("prepare") instead of the QATStep enum member.
        # Coerce back to the enum so that downstream type checkers (e.g., tyro CLI parsing
        # of NpuQuantizeConverter.Config defaults) see QATStep.PREPARE rather than "prepare".
        self.step = QATStep(self.step)

        if self.step == QATStep.PREPARE:
            if self.base_config is not None:
                if not isinstance(self.base_config, Float8DynamicActivationFloat8WeightConfig):
                    raise ValueError(
                        "Only `Float8DynamicActivationFloat8WeightConfig` is supported for "
                        "`base_config` in ParamSwapConfig yet."
                    )
                self.activation_config, self.weight_config = _infer_fake_quantize_configs(self.base_config)
                self.base_config = None

            if self.weight_config is None:
                raise ValueError("`weight_config` is required for the prepare step of ParamSwapConfig.")

        elif self.step == QATStep.CONVERT and self.base_config is not None:
            raise NotImplementedError("Applying PTQ in the convert step is not implemented yet.")


@register_quantize_module_handler(ParamSwapConfig)
def _param_swap_config_transform(
    module: nn.Module,
    config: ParamSwapConfig,
) -> nn.Module:
    """Prepare or convert parameter-level wrapping for ParamSwapConfig"""

    if config.step == QATStep.PREPARE:
        if config.weight_config is None:
            raise ValueError("ParamSwapConfig requires weight_config for the prepare step")
        params_handler = _get_parameter_swap_handler(type(config.weight_config))
        _replace_params_with_custom_fn_if_matches_filter(
            module, params_handler, config.params_filter_fn, extra_args=(config,)
        )

    elif config.step == QATStep.CONVERT:
        _replace_params_with_custom_fn_if_matches_filter(module, unwrap_param, _is_parameter_with_wrapped_data)

    else:
        raise ValueError(f"Invalid value of config.step: {config.step}")

    return module
