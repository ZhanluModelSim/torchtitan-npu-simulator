# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchAO module-level QAT configuration primitives."""

__all__ = ["ModuleSwapConfig"]

from dataclasses import dataclass, field

from torchao.core.config import AOBaseConfig
from torchao.quantization.qat import QATConfig, QATStep
from torchao.quantization.qat.fake_quantize_config import FakeQuantizeConfigBase


# ``slots=True`` must not come back: ConfigJSONEncoder serializes AOBaseConfig
# subclasses via ``__dict__``, so slot-stored fields silently encode as ``{}``.
@dataclass(kw_only=True)
class ModuleSwapConfig(QATConfig):
    """Base config for transforms which replace a module's forward behavior."""

    base_config: AOBaseConfig | None = field(default=None, init=False, repr=False, compare=False)
    activation_config: FakeQuantizeConfigBase | None = field(default=None, init=False, repr=False, compare=False)
    weight_config: FakeQuantizeConfigBase | None = field(default=None, init=False, repr=False, compare=False)
    step: QATStep = QATStep.PREPARE

    def __post_init__(self) -> None:
        self.step = QATStep(self.step)
