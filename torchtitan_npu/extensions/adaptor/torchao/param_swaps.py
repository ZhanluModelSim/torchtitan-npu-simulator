# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Parameter-swap / quantization-config builders for the torchao-npu recipes."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import torch
from torchao_npu.configs import ParamSwapConfig
from torchao_npu.quantization.quant_configs import (
    BlockMXQuantizeConfig,
    HiF8QuantizeConfig,
    MXQuantizeConfig,
)
from torchtitan.tools.logging import logger

# extension.quantization.enable-save-quant-codes ops added to the
# selective-AC save list. Other ops that can be added here:
# npu.npu_quantize.default, npu.npu_dynamic_quant.default and
# npu.npu_quant_matmul.default.
_QUANT_CODE_SAVE_OPS = ("npu.npu_grouped_matmul.default",)

_AC_QUANT_CODES_PATCHED = [False]


def _resolve_torch_op(path: str):
    """``torch.ops`` lookup by dotted path, or None if not registered yet."""
    obj = torch.ops
    try:
        for part in path.split("."):
            obj = getattr(obj, part)
    except (AttributeError, RuntimeError):
        return None
    return obj


def _patch_selective_ac_save_ops(
    patched_flag: list[bool],
    op_paths: tuple[str, ...],
    log_prefix: str,
) -> None:
    """Wrap ``ac._get_default_save_ops`` once to include extra ops and deduplicate logs."""
    if not op_paths or patched_flag[0]:
        return
    try:
        from torchtitan.distributed import activation_checkpoint as ac
    except ImportError:
        return
    patched_flag[0] = True
    orig = ac._get_default_save_ops
    last_logged: tuple[tuple[str, ...], tuple[str, ...]] | None = None

    def _get_default_save_ops():
        nonlocal last_logged
        ops = orig()
        added, missing = [], []
        for path in op_paths:
            op = _resolve_torch_op(path)
            if op is None:
                missing.append(path)
            else:
                ops.add(op)
                added.append(path)
        summary = (tuple(added), tuple(missing))
        if summary != last_logged:
            last_logged = summary
            logger.info(
                "%s: added %s to the selective-AC save list%s",
                log_prefix,
                ", ".join(added) or "nothing",
                f" (not registered: {', '.join(missing)})" if missing else "",
            )
        return ops

    ac._get_default_save_ops = _get_default_save_ops


def _save_quant_codes_under_selective_ac(enable: bool) -> None:
    """extension.quantization.enable-save-quant-codes: keep the quantized
    matmul's operands and result across the selective-AC boundary instead of
    re-deriving them in the backward.

    Must be called at model-setup time, before parallelization wraps the
    blocks: torchtitan reads ``_get_default_save_ops`` when it installs
    activation checkpointing.
    """
    if not enable:
        return
    _patch_selective_ac_save_ops(_AC_QUANT_CODES_PATCHED, _QUANT_CODE_SAVE_OPS, "enable_save_quant_codes")


def mxfp8_param_swap() -> ParamSwapConfig:
    mx_config = MXQuantizeConfig()
    return ParamSwapConfig(
        weight_config=mx_config,
        activation_config=mx_config,
    )


def block_fp8_param_swap(
    *,
    enable_mxfp4_qat: bool = False,
    dst_type_max: float = 0.0,
    enable_fsdp_prequantize: bool = False,
    fsdp_prequantize_dtype: Literal["fp8", "mxfp4"] = "fp8",
) -> ParamSwapConfig:
    if fsdp_prequantize_dtype not in ("fp8", "mxfp4"):
        raise ValueError(f"fsdp_prequantize_dtype must be 'fp8' or 'mxfp4', got {fsdp_prequantize_dtype!r}")
    mxfp4_config = None
    if enable_mxfp4_qat:
        mxfp4_config = MXQuantizeConfig(
            elem_dtype=torch.float4_e2m1fn_x2,
            dst_type_max=dst_type_max,
        )
    return ParamSwapConfig(
        weight_config=BlockMXQuantizeConfig(
            mxfp4_fake_quantize_config=mxfp4_config,
            fsdp_prequantize=enable_fsdp_prequantize,
            fsdp_prequantize_dtype=fsdp_prequantize_dtype,
        ),
        activation_config=MXQuantizeConfig(),
    )


def _is_prequantizing_block_mx(weight_config: object) -> bool:
    """Whether a weight config is a Block MX config with pre-quantize enabled."""
    return isinstance(weight_config, BlockMXQuantizeConfig) and weight_config.fsdp_prequantize


def _param_swap_without_prequantize(param_swap: ParamSwapConfig) -> ParamSwapConfig:
    """Copy a ``ParamSwapConfig`` with the node-local ``fsdp_prequantize`` off.

    Used for weights outside the whitelist: the BF16 communication path is
    then an explicit configuration decision, not an implicit runtime fallback.
    Every constructor field is carried over so the copy cannot silently drop
    state if ``ParamSwapConfig`` grows new parameters.
    """
    weight_config = param_swap.weight_config
    assert isinstance(weight_config, BlockMXQuantizeConfig)
    return ParamSwapConfig(
        base_config=param_swap.base_config,
        activation_config=param_swap.activation_config,
        weight_config=replace(weight_config, fsdp_prequantize=False),
        step=param_swap.step,
        params_filter_fn=param_swap.params_filter_fn,
    )


def _hif8_param_swap(
    save_quant_codes: bool,
    scale_interval: int = 1,
    amax_history_len: int = 16,
) -> ParamSwapConfig:
    # scale_interval 1 is current/constant tensor scaling: every quantize call
    # recomputes its scale via npu_dynamic_quant, no persisted per-parameter
    # state. Above 1 installs the delayed scaler, which is what makes the
    # parameter-swap handler allocate each weight's scale slots.
    hif8_config = HiF8QuantizeConfig()
    if scale_interval > 1:
        from torchao_npu.ops import hif8_delayed

        hif8_delayed.enable(scale_interval, amax_history_len=amax_history_len)
    _save_quant_codes_under_selective_ac(save_quant_codes)
    return ParamSwapConfig(
        weight_config=hif8_config,
        activation_config=hif8_config,
    )
