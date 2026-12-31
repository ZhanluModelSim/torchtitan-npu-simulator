# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from torchao.quantization import Float8DynamicActivationFloat8WeightConfig
from torchao.quantization.granularity import PerRow
from torchao.quantization.qat import IntxFakeQuantizeConfig, QATStep
from torchao.quantization.qat.fake_quantize_config import Float8FakeQuantizeConfig
from torchao.quantization.quant_api import quantize_
from torchao_npu.configs import ParamSwapConfig
from torchao_npu.quantization.quant_configs import (
    BlockMXQuantizeConfig,
    HiF8QuantizeConfig,
    MXQuantizeConfig,
)
from torchao_npu.wrapper_tensors import HiF8TrainingWeightWrapperTensor


@pytest.mark.parametrize(
    "weight_config, activation_config, expected_wrapper",
    [
        ("Float8FakeQuantizeConfig()", "None", "Float8TrainingWeightWrapperTensor"),
        ("MXQuantizeConfig()", "MXQuantizeConfig()", "MXTrainingWeightWrapperTensor"),
        ("BlockMXQuantizeConfig()", "MXQuantizeConfig()", "BlockMXTrainingWeightWrapperTensor"),
        ("HiF4QuantizeConfig()", "HiF4QuantizeConfig()", "HiF4TrainingWeightWrapperTensor"),
        ("HiF8QuantizeConfig()", "HiF8QuantizeConfig()", "HiF8TrainingWeightWrapperTensor"),
        ("Int8QuantizeConfig(quant_mode='perchannel')", "Int8QuantizeConfig()", "Int8TrainingWeightWrapperTensor"),
    ],
)
def test_prepare_registers_swap_handlers_without_explicit_wrapper_import(
    weight_config, activation_config, expected_wrapper
):
    """Exercise cold registration before any test has imported the wrappers."""
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(f"""
        import sys
        hif4 = {expected_wrapper!r} == "HiF4TrainingWeightWrapperTensor"
        if hif4:
            sys.modules["torchtitan"] = sys.modules["torchtitan_npu"] = None
        import torch
        from torchao.quantization.qat.fake_quantize_config import Float8FakeQuantizeConfig
        from torchao.quantization.quant_api import quantize_
        from torchao_npu.configs import ParamSwapConfig
        from torchao_npu.quantization.quant_configs import (
            BlockMXQuantizeConfig, HiF8QuantizeConfig, Int8QuantizeConfig, MXQuantizeConfig,
        )

        from torchao_npu import HiF4QuantizeConfig
        assert "torchao_npu.wrapper_tensors.hif4_wrapper_tensor" not in sys.modules
        model = torch.nn.Linear(128, 64) if hif4 else torch.nn.Linear(32, 32, bias=False)
        config = ParamSwapConfig(weight_config={weight_config}, activation_config={activation_config})
        quantize_(model, config)
        from torchao_npu.wrapper_tensors import {expected_wrapper}
        assert type(model.weight) is {expected_wrapper}
        if {expected_wrapper!r} == "Int8TrainingWeightWrapperTensor":
            assert "torchao_npu.wrapper_tensors.mx_wrapper_tensor" not in sys.modules
            assert "torchao_npu.wrapper_tensors.block_mx_wrapper_tensor" not in sys.modules
            assert "cann_ops_nn" not in sys.modules
    """)
    subprocess.run([sys.executable, "-c", script], check=True)


# =========================================================================
# Test configs in the prepare step
# =========================================================================


def test_config_step_validation():
    """step must be 'prepare' or 'convert'."""
    weight_config = Float8FakeQuantizeConfig(dtype=torch.float8_e4m3fn, granularity=PerRow())
    ParamSwapConfig(weight_config=weight_config, step="prepare")
    ParamSwapConfig(step="convert")
    with pytest.raises(ValueError, match=r"^`step` must be one of \['prepare', 'convert'\]$"):
        ParamSwapConfig(weight_config=weight_config, step="blah")


def test_config_requires_weight_config():
    """prepare step requires weight_config, activation_config, or base_config."""
    with pytest.raises(
        ValueError,
        match=r"^Must specify `base_config`, `activation_config`, or `weight_config` in the prepare step$",
    ):
        ParamSwapConfig(step="prepare")


def test_config_requires_weight_config_in_prepare():
    """ParamSwapConfig requires weight_config during prepare, even if activation_config is set."""
    act_config = Float8FakeQuantizeConfig(dtype=torch.float8_e4m3fn, granularity=PerRow())
    with pytest.raises(
        ValueError,
        match=r"^`weight_config` is required for the prepare step of ParamSwapConfig\.$",
    ):
        ParamSwapConfig(activation_config=act_config, step="prepare")


@pytest.mark.parametrize("granularity", [PerRow()])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_float8_weight_config_variants(granularity, dtype):
    """All Float8FakeQuantizeConfig variants should be accepted."""
    config = Float8FakeQuantizeConfig(dtype=dtype, granularity=granularity)
    qat_config = ParamSwapConfig(weight_config=config, step="prepare")
    assert qat_config.step == QATStep.PREPARE


@pytest.mark.parametrize(
    "base_config, expected_weight_config, expected_activation_config",
    [
        (
            Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()),
            Float8FakeQuantizeConfig,
            Float8FakeQuantizeConfig,
        ),
    ],
)
def test_config_infer_from_base_config(base_config, expected_weight_config, expected_activation_config):
    """ParamSwapConfig can infer fake quantize configs from a PTQ base_config."""
    qat_config = ParamSwapConfig(base_config=base_config, step="prepare")
    assert isinstance(qat_config.weight_config, expected_weight_config)
    assert isinstance(qat_config.activation_config, expected_activation_config)
    assert qat_config.base_config is None


def test_config_rejects_invalid_weight_config():
    intx_config = IntxFakeQuantizeConfig(torch.int8, "per_channel")
    with pytest.raises(ValueError, match=r"Unsupported weight_config.*IntxFakeQuantizeConfig"):
        ParamSwapConfig(weight_config=intx_config, step="prepare")


@pytest.mark.parametrize(
    "activation_config", [IntxFakeQuantizeConfig(torch.int8, "per_channel"), BlockMXQuantizeConfig()]
)
def test_config_rejects_invalid_activation_config(activation_config):
    weight_config = Float8FakeQuantizeConfig(dtype=torch.float8_e4m3fn, granularity=PerRow())
    with pytest.raises(ValueError, match=rf"Unsupported activation_config.*{type(activation_config).__name__}"):
        ParamSwapConfig(
            weight_config=weight_config,
            activation_config=activation_config,
            step="prepare",
        )


def test_config_rejects_invalid_base_config_in_prepare_step():
    """Only Float8DynamicActivationFloat8WeightConfig is accepted as base_config."""
    from torchao.quantization import Int4WeightOnlyConfig

    base_config = Int4WeightOnlyConfig(group_size=32)
    with pytest.raises(
        ValueError,
        match=(
            r"^Only `Float8DynamicActivationFloat8WeightConfig` is supported for "
            r"`base_config` in ParamSwapConfig yet\.$"
        ),
    ):
        ParamSwapConfig(base_config=base_config, step="prepare")


@pytest.mark.parametrize(
    "elem_dtype",
    [
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float4_e2m1fn_x2,
    ],
)
def test_config_accepts_npu_mx_weight_config(elem_dtype):
    """MXQuantizeConfig should be accepted as weight_config."""
    config = MXQuantizeConfig(elem_dtype=elem_dtype)
    qat_config = ParamSwapConfig(weight_config=config, step="prepare")
    assert qat_config.step == QATStep.PREPARE


def test_config_accepts_block_mx_weight_config():
    """BlockMXQuantizeConfig should be accepted as weight_config."""
    config = BlockMXQuantizeConfig()
    qat_config = ParamSwapConfig(weight_config=config, step="prepare")
    assert qat_config.step == QATStep.PREPARE


def test_config_accepts_npu_mx_weight_and_activation_config():
    """MXQuantizeConfig should be accepted for both weight and activation."""
    weight_config = MXQuantizeConfig()
    act_config = MXQuantizeConfig()
    qat_config = ParamSwapConfig(
        weight_config=weight_config,
        activation_config=act_config,
        step="prepare",
    )
    assert qat_config.weight_config is weight_config
    assert qat_config.activation_config is act_config


def test_config_accepts_block_weight_with_mx_activation():
    """BlockMXQuantizeConfig as weight_config with MXQuantizeConfig as activation_config."""
    weight_config = BlockMXQuantizeConfig()
    act_config = MXQuantizeConfig()
    qat_config = ParamSwapConfig(
        weight_config=weight_config,
        activation_config=act_config,
        step="prepare",
    )
    assert qat_config.weight_config is weight_config
    assert qat_config.activation_config is act_config


def test_param_swap_accepts_hif8_for_weight_and_activation():
    """HiF8QuantizeConfig should be accepted for both weight and activation."""
    weight_config = HiF8QuantizeConfig()
    activation_config = HiF8QuantizeConfig()

    config = ParamSwapConfig(
        weight_config=weight_config,
        activation_config=activation_config,
        step=QATStep.PREPARE,
    )

    assert config.weight_config is weight_config
    assert config.activation_config is activation_config
    assert config.step == QATStep.PREPARE


def test_hif8_config_rejects_non_hif8_dtype():
    with pytest.raises(ValueError, match=r"HiF8QuantizeConfig requires torch_npu\.hifloat8"):
        HiF8QuantizeConfig(elem_dtype=torch.float8_e4m3fn)


def test_quantize_prepares_hif8_parameter_wrapper():
    config = HiF8QuantizeConfig()
    module = torch.nn.Linear(64, 128)
    quantize_config = ParamSwapConfig(
        weight_config=config,
        activation_config=config,
        step=QATStep.PREPARE,
    )

    quantize_(module, quantize_config)

    assert isinstance(module.weight, torch.nn.Parameter)
    assert isinstance(module.weight, HiF8TrainingWeightWrapperTensor)
    assert module.weight.weight_config is config
    assert module.weight.activation_config is config


# =========================================================================
# Test configs in the convert step
# =========================================================================


def test_config_rejects_base_config_in_convert():
    """base_config is not supported in the convert step."""
    weight_config = Float8FakeQuantizeConfig(dtype=torch.float8_e4m3fn, granularity=PerRow())
    ParamSwapConfig(weight_config=weight_config, step="prepare")
    base_config = Float8DynamicActivationFloat8WeightConfig()
    with pytest.raises(
        NotImplementedError,
        match=r"^Applying PTQ in the convert step is not implemented yet\.$",
    ):
        ParamSwapConfig(base_config=base_config, step="convert")


def test_config_rejects_weight_config_in_convert():
    """weight_config cannot be specified in the convert step."""
    weight_config = Float8FakeQuantizeConfig(dtype=torch.float8_e4m3fn, granularity=PerRow())
    with pytest.raises(
        ValueError,
        match=r"^Cannot specify `weight_config` or `activation_config` in the convert step$",
    ):
        ParamSwapConfig(weight_config=weight_config, step="convert")


def test_config_rejects_activation_config_in_convert():
    """activation_config cannot be specified in the convert step."""
    act_config = Float8FakeQuantizeConfig(dtype=torch.float8_e4m3fn, granularity=PerRow())
    with pytest.raises(
        ValueError,
        match=r"^Cannot specify `weight_config` or `activation_config` in the convert step$",
    ):
        ParamSwapConfig(activation_config=act_config, step="convert")


# =========================================================================
# Test params_filter_fn
# =========================================================================


def test_config_default_params_filter_fn():
    """Default params_filter_fn is _is_parameter (wraps all parameters)."""
    qat_config = ParamSwapConfig(
        weight_config=Float8FakeQuantizeConfig(dtype=torch.float8_e4m3fn, granularity=PerRow()),
        step="prepare",
    )
    from torchao_npu.quantization.filters import _is_parameter

    assert qat_config.params_filter_fn is _is_parameter


def test_config_custom_params_filter_fn():
    """Custom params_filter_fn is stored and forwarded to the handler."""

    def custom_filter(param, fqn):
        return True

    qat_config = ParamSwapConfig(
        weight_config=Float8FakeQuantizeConfig(dtype=torch.float8_e4m3fn, granularity=PerRow()),
        step="prepare",
        params_filter_fn=custom_filter,
    )
    assert qat_config.params_filter_fn is custom_filter


# =========================================================================
# config.json serialization roundtrip (torchao ConfigJSONEncoder)
# =========================================================================


def test_param_swap_config_roundtrip_through_json():
    """``params_filter_fn`` stays out of the record; decode restores the default filter."""
    from torchao.core.config import config_from_dict, config_to_dict
    from torchao_npu.quantization.filters import _is_parameter

    config = ParamSwapConfig(weight_config=MXQuantizeConfig(), step="prepare")
    record = config_to_dict(config)

    assert "params_filter_fn" not in record["_data"]
    assert "_params_filter_fn" not in record["_data"]

    decoded = config_from_dict(record)
    assert isinstance(decoded, ParamSwapConfig)
    assert isinstance(decoded.weight_config, MXQuantizeConfig)
    assert decoded.weight_config.block_size == 32
    assert decoded.step == QATStep.PREPARE
    assert decoded.params_filter_fn is _is_parameter


def test_param_swap_config_filter_rebind_stays_out_of_record():
    """lora rebinds the filter through the public attribute after construction."""
    from torchao.core.config import config_to_dict

    def custom_filter(param, fqn):
        return True

    config = ParamSwapConfig(weight_config=MXQuantizeConfig(), step="prepare")
    config.params_filter_fn = custom_filter
    assert config.params_filter_fn is custom_filter
    assert "params_filter_fn" not in config_to_dict(config)["_data"]


def test_module_swap_config_fields_survive_encoding():
    """ModuleSwapConfig fields must land in ``__dict__`` for the encoder to see them."""
    from torchao.core.config import config_to_dict
    from torchao_npu.configs import ModuleSwapConfig

    record = config_to_dict(ModuleSwapConfig(step="convert"))
    assert record["_data"].get("step", {}).get("_data") == "CONVERT"


def test_module_swap_subclasses_stay_slot_free():
    """Keep config subclasses slot-free for ConfigJSONEncoder.

    The encoder reads ``__dict__``; a ``slots=True`` subclass hides its own fields.
    """
    from torchao.core.config import config_to_dict
    from torchao_npu.configs import DeepSeekV41QuantCompressorConfig, ModuleSwapConfig

    def walk(cls):
        for sub in cls.__subclasses__():
            yield sub
            yield from walk(sub)

    seen = list(walk(ModuleSwapConfig))
    assert seen, "config modules must be imported for the subclass walk to cover them"
    offenders = [cls.__name__ for cls in seen if "__slots__" in cls.__dict__]
    assert not offenders, f"@dataclass(slots=True) drops fields from __dict__ encoding: {offenders}"

    encoded = config_to_dict(DeepSeekV41QuantCompressorConfig(group_size=32))["_data"]
    assert encoded["group_size"] == 32 and "step" in encoded


def test_fqn_to_config_record_decodes_with_npu_configs():
    """Mirrors ``export_quantized_hf._build_fqn_to_config_record``."""
    from torchao.core.config import config_from_dict, config_to_dict
    from torchao.quantization import FqnToConfig

    pattern = r"re:^model\.\d+\.experts\.\d+\.gate_proj$"
    fqn_to_config = {pattern: ParamSwapConfig(weight_config=MXQuantizeConfig(), step="prepare")}
    record = config_to_dict(FqnToConfig(fqn_to_config=fqn_to_config))
    record["_data"].pop("module_fqn_to_config", None)

    decoded = config_from_dict(record)
    (config,) = decoded.fqn_to_config.values()
    assert isinstance(config, ParamSwapConfig)
    assert isinstance(config.weight_config, MXQuantizeConfig)
    assert list(decoded.fqn_to_config) == [pattern]
