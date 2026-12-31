# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Differentiable MXFP8 mega moe support.

This module adapts the repository's training weight wrappers and quantized
payloads to the fused A8W8 training pair.
"""

from __future__ import annotations

__all__ = [
    "MXMegaMoESymmBufferHandle",
    "mx_mega_moe",
    "quantize_payload",
]

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch_npu  # noqa: F401 - registers the Ascend device type for custom_op
from torch._library.opaque_object import (
    CustomClassBase,  # pyrefly: ignore [missing-module-attribute]
    MemberType,  # pyrefly: ignore [missing-module-attribute]
    register_custom_class,  # pyrefly: ignore [missing-module-attribute]
)

from torchao_npu.quantization.quant_configs import (
    BlockMXQuantizeConfig,
    MXQuantizeConfig,
)
from torchao_npu.quantized_tensors import BlockMXTensor, DualAxisMXTensor, MXTensor
from torchao_npu.quantized_tensors.base_quantized_tensor import BaseQuantizedTensor
from torchao_npu.wrapper_tensors.block_mx_wrapper_tensor import BlockMXTrainingWeightWrapperTensor
from torchao_npu.wrapper_tensors.mx_wrapper_tensor import MXTrainingWeightWrapperTensor

_BLOCK_SIZE = 32

if TYPE_CHECKING:
    from mega_moe_dsl.a8w8.training.public_forward import MegaMoETrainingSymmetricBuffer  # pyrefly: ignore


# ---------------------------------------------------------------------------
# Opaque handle and custom ops
# ---------------------------------------------------------------------------


@dataclass(kw_only=True, eq=False)
class MXMegaMoESymmBufferHandle(CustomClassBase):
    """Opaque handle for the training symmetric buffer.

    The buffer holds the compiled programs, locks, events, and stream state
    that Dynamo cannot trace.  Geometry properties read the live buffer at
    trace time.
    """

    sym_buffer: MegaMoETrainingSymmetricBuffer

    def __post_init__(self) -> None:
        from mega_moe_dsl.a8w8.training.public_forward import (  # pyrefly: ignore [missing-import]
            MegaMoETrainingSymmetricBuffer,
        )

        if not isinstance(self.sym_buffer, MegaMoETrainingSymmetricBuffer):
            raise TypeError(
                "MXMegaMoESymmBufferHandle requires a MegaMoETrainingSymmetricBuffer; "
                f"got {type(self.sym_buffer).__name__}."
            )

    @property
    def hidden(self) -> int:
        return self.sym_buffer.config.hidden

    @property
    def intermediate(self) -> int:
        return self.sym_buffer.config.intermediate

    @property
    def local_experts(self) -> int:
        return self.sym_buffer.config.local_experts

    @property
    def shared_experts(self) -> int:
        return self.sym_buffer.config.shared_experts

    @property
    def ranks(self) -> int:
        return self.sym_buffer.config.ranks

    @property
    def tokens(self) -> int:
        return self.sym_buffer.config.tokens

    @property
    def max_tokens(self) -> int:
        return self.sym_buffer.config.max_tokens

    @property
    def topk(self) -> int:
        return self.sym_buffer.config.topk

    @property
    def mode(self) -> int:
        return self.sym_buffer.config.mode

    @property
    def cores(self) -> int:
        return self.sym_buffer.config.cores

    @property
    def receive_capacity_rows(self) -> int:
        return self.sym_buffer.config.receive_capacity_rows

    def __eq__(self, other: object) -> bool:
        return isinstance(other, MXMegaMoESymmBufferHandle) and self.sym_buffer is other.sym_buffer

    def __hash__(self) -> int:
        return id(self.sym_buffer)


# ``USE_REAL`` reads the geometry properties from the live buffer while tracing
# and bakes them as constants.  The buffer itself is unwrapped only inside the
# custom-op implementations.
register_custom_class(
    MXMegaMoESymmBufferHandle,
    typ="symbolic",
    members=dict.fromkeys(
        (
            "hidden",
            "intermediate",
            "local_experts",
            "shared_experts",
            "ranks",
            "tokens",
            "max_tokens",
            "topk",
            "mode",
            "cores",
            "receive_capacity_rows",
        ),
        MemberType.USE_REAL,
    ),
)


@torch.library.custom_op(  # pyrefly: ignore [missing-attribute]
    "torchao_npu::mega_moe_fwd", mutates_args=(), device_types="npu"
)
def _mx_mega_moe_fwd(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_qdata: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_qdata: torch.Tensor,
    w2_scale: torch.Tensor,
    sym_buffer_handle: MXMegaMoESymmBufferHandle,
    x_scale: torch.Tensor | None = None,
    shared_w13_qdata: torch.Tensor | None = None,
    shared_w13_scale: torch.Tensor | None = None,
    shared_w2_qdata: torch.Tensor | None = None,
    shared_w2_scale: torch.Tensor | None = None,
    *,
    weight_quant_mode: str = "mxfp8_perblock",
    shared_weight_quant_mode: str = "mxfp8_perblock",
    activation_clamp: float | None = 10.0,
    recompute_l1: bool = True,
    recompute_shared_l1: bool | None = None,
    deterministic: bool = True,
    round_mode: str = "rint",
    scale_alg: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Host-side ``torchao_npu::mega_moe_fwd`` behind a compile boundary.

    Weight pairs hold pre-quantized MXFP8 data with one E8M0 scale per 32
    elements along the reduction axis.  Returns ``y``, the replay Plan, and
    routed/shared L1 reserve buffers (empty tensors when L1 is recomputed).
    """
    from mega_moe_dsl.training.a8w8 import mega_moe_fwd  # pyrefly: ignore [missing-import]

    y, plan, routed_reserve, shared_reserve = mega_moe_fwd(
        x=x if x_scale is None else (x, x_scale),
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w1=(w13_qdata, w13_scale),
        w2=(w2_qdata, w2_scale),
        sym_buffer=sym_buffer_handle.sym_buffer,
        shared_weight1=None if shared_w13_qdata is None else (shared_w13_qdata, shared_w13_scale),
        shared_weight2=None if shared_w2_qdata is None else (shared_w2_qdata, shared_w2_scale),
        weight_quant_mode=weight_quant_mode,
        shared_weight_quant_mode=shared_weight_quant_mode,
        activation_clamp=activation_clamp,
        recompute_l1=recompute_l1,
        recompute_shared_l1=recompute_shared_l1,
        deterministic=deterministic,
        round_mode=round_mode,
        scale_alg=scale_alg,
    )
    dual_hidden_size = 2 * sym_buffer_handle.intermediate
    if routed_reserve is None:
        routed_reserve = y.new_empty((*x.shape[:-2], 0, dual_hidden_size))
    if shared_reserve is None:
        shared_leading = torch.broadcast_shapes(x.shape[:-2], (sym_buffer_handle.shared_experts,))
        shared_reserve = y.new_empty((*shared_leading, 0, dual_hidden_size))
    return y, plan, routed_reserve, shared_reserve


def _plan_nbytes(tokens: int, topk: int, ranks: int, local_experts: int) -> int:
    """Return the byte size of the Plan allocated by ``allocate_plan``."""
    from mega_moe_dsl.a8w8.training.public_plan import PlanLayout  # pyrefly: ignore [missing-import]

    return PlanLayout(tokens, topk, ranks, local_experts).nbytes


@_mx_mega_moe_fwd.register_fake
def _mx_mega_moe_fwd_fake(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_qdata: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_qdata: torch.Tensor,
    w2_scale: torch.Tensor,
    sym_buffer_handle: MXMegaMoESymmBufferHandle,
    x_scale: torch.Tensor | None = None,
    shared_w13_qdata: torch.Tensor | None = None,
    shared_w13_scale: torch.Tensor | None = None,
    shared_w2_qdata: torch.Tensor | None = None,
    shared_w2_scale: torch.Tensor | None = None,
    *,
    weight_quant_mode: str = "mxfp8_perblock",
    shared_weight_quant_mode: str = "mxfp8_perblock",
    activation_clamp: float | None = 10.0,
    recompute_l1: bool = True,
    recompute_shared_l1: bool | None = None,
    deterministic: bool = True,
    round_mode: str = "rint",
    scale_alg: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del x_scale
    del topk_weights
    del w13_scale
    del w2_qdata
    del w2_scale
    del shared_w13_scale
    del shared_w2_qdata
    del shared_w2_scale
    del weight_quant_mode
    del shared_weight_quant_mode
    del activation_clamp
    del deterministic
    del round_mode
    del scale_alg
    tokens, hidden = x.shape[0], x.shape[1]
    local_experts = w13_qdata.shape[0]
    topk = topk_ids.shape[-1]
    y = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=x.device)
    plan = torch.empty(
        (_plan_nbytes(tokens, topk, sym_buffer_handle.ranks, local_experts),),
        dtype=torch.uint8,
        device=x.device,
    )

    dual_hidden_size = 2 * sym_buffer_handle.intermediate
    if recompute_l1 or w13_qdata is None:
        routed_reserve = y.new_empty((*x.shape[:-2], 0, dual_hidden_size))
    else:
        routed_rows = torch.library.get_ctx().new_dynamic_size(
            min=0,
            max=sym_buffer_handle.receive_capacity_rows,
        )
        routed_reserve = y.new_empty((routed_rows, dual_hidden_size))

    if recompute_shared_l1 is None:
        recompute_shared_l1 = recompute_l1

    shared_leading = torch.broadcast_shapes(x.shape[:-2], (sym_buffer_handle.shared_experts,))
    if shared_w13_qdata is None or recompute_shared_l1:
        shared_reserve = y.new_empty((*shared_leading, 0, dual_hidden_size))
    else:
        shared_reserve = y.new_empty((*shared_leading, x.size(-2), dual_hidden_size))

    return y, plan, routed_reserve, shared_reserve


@torch.library.custom_op(  # pyrefly: ignore [missing-attribute]
    "torchao_npu::mega_moe_bwd", mutates_args=(), device_types="npu"
)
def _mx_mega_moe_bwd(
    grad_y: torch.Tensor,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_qdata: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_qdata: torch.Tensor,
    w2_scale: torch.Tensor,
    w13_recompute_qdata: torch.Tensor,
    w13_recompute_scale: torch.Tensor,
    plan_buffer: torch.Tensor,
    sym_buffer_handle: MXMegaMoESymmBufferHandle,
    x_scale: torch.Tensor | None = None,
    shared_w13_recompute_qdata: torch.Tensor | None = None,
    shared_w13_recompute_scale: torch.Tensor | None = None,
    shared_w13_qdata: torch.Tensor | None = None,
    shared_w13_scale: torch.Tensor | None = None,
    shared_w2_qdata: torch.Tensor | None = None,
    shared_w2_scale: torch.Tensor | None = None,
    routed_l1_reserve: torch.Tensor | None = None,
    shared_l1_reserve: torch.Tensor | None = None,
    *,
    weight_quant_mode: str = "mxfp8_perblock",
    shared_weight_quant_mode: str = "mxfp8_perblock",
    activation_clamp: float | None = 10.0,
    recompute_l1: bool = True,
    recompute_shared_l1: bool | None = None,
    deterministic: bool = True,
    round_mode: str = "rint",
    scale_alg: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Host-side ``torchao_npu::mega_moe_bwd`` behind a compile boundary.

    Replays ``plan_buffer`` using forward- and backward-direction weight pairs;
    the backward direction reduces the penultimate weight axis, so no transposed
    copy is needed.  Returns ``dX``, ``dAlpha``, and FP32 weight gradients in
    forward order; missing shared-expert gradients are returned as empty
    placeholders, which the enclosing autograd function converts back to
    ``None``.
    """
    from mega_moe_dsl.training.a8w8 import mega_moe_bwd  # pyrefly: ignore [missing-import]

    dx, dalpha, dw13, dw2, dsw13, dsw2 = mega_moe_bwd(
        grad_y,
        x=x if x_scale is None else (x, x_scale),
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w1=(w13_qdata, w13_scale),
        w2=(w2_qdata, w2_scale),
        sym_buffer=sym_buffer_handle.sym_buffer,
        plan_buffer=plan_buffer,
        w1_recompute=(w13_recompute_qdata, w13_recompute_scale),
        shared_weight1_recompute=(
            None if shared_w13_recompute_qdata is None else (shared_w13_recompute_qdata, shared_w13_recompute_scale)
        ),
        shared_weight1=None if shared_w13_qdata is None else (shared_w13_qdata, shared_w13_scale),
        shared_weight2=None if shared_w2_qdata is None else (shared_w2_qdata, shared_w2_scale),
        routed_l1_reserve=routed_l1_reserve,
        shared_l1_reserve=shared_l1_reserve,
        weight_quant_mode=weight_quant_mode,
        shared_weight_quant_mode=shared_weight_quant_mode,
        activation_clamp=activation_clamp,
        recompute_l1=recompute_l1,
        recompute_shared_l1=recompute_shared_l1,
        deterministic=deterministic,
        round_mode=round_mode,
        scale_alg=scale_alg,
    )
    dual_hidden_size = 2 * sym_buffer_handle.intermediate
    if dsw13 is None:
        assert sym_buffer_handle.shared_experts == 0
        assert dsw2 is None
        dsw13 = grad_y.new_empty(
            (sym_buffer_handle.shared_experts, dual_hidden_size, sym_buffer_handle.hidden),
            dtype=torch.float32,
        )
        dsw2 = grad_y.new_empty(
            (sym_buffer_handle.shared_experts, sym_buffer_handle.hidden, sym_buffer_handle.intermediate),
            dtype=torch.float32,
        )
    else:
        assert dsw2 is not None

    return dx, dalpha, dw13, dw2, dsw13, dsw2


@_mx_mega_moe_bwd.register_fake
def _mx_mega_moe_bwd_fake(
    grad_y: torch.Tensor,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_qdata: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_qdata: torch.Tensor,
    w2_scale: torch.Tensor,
    w13_recompute_qdata: torch.Tensor,
    w13_recompute_scale: torch.Tensor,
    plan_buffer: torch.Tensor,
    sym_buffer_handle: MXMegaMoESymmBufferHandle,
    x_scale: torch.Tensor | None = None,
    shared_w13_recompute_qdata: torch.Tensor | None = None,
    shared_w13_recompute_scale: torch.Tensor | None = None,
    shared_w13_qdata: torch.Tensor | None = None,
    shared_w13_scale: torch.Tensor | None = None,
    shared_w2_qdata: torch.Tensor | None = None,
    shared_w2_scale: torch.Tensor | None = None,
    routed_l1_reserve: torch.Tensor | None = None,
    shared_l1_reserve: torch.Tensor | None = None,
    *,
    weight_quant_mode: str = "mxfp8_perblock",
    shared_weight_quant_mode: str = "mxfp8_perblock",
    activation_clamp: float | None = 10.0,
    recompute_l1: bool = True,
    recompute_shared_l1: bool | None = None,
    deterministic: bool = True,
    round_mode: str = "rint",
    scale_alg: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del x
    del topk_ids
    del w13_scale
    del w2_scale
    del w13_recompute_qdata
    del w13_recompute_scale
    del plan_buffer
    del x_scale
    del shared_w13_recompute_qdata
    del shared_w13_recompute_scale
    del shared_w13_scale
    del shared_w2_scale
    del routed_l1_reserve
    del shared_l1_reserve
    del weight_quant_mode
    del shared_weight_quant_mode
    del activation_clamp
    del recompute_l1
    del recompute_shared_l1
    del deterministic
    del round_mode
    del scale_alg
    dx = torch.empty_like(grad_y)
    dalpha = torch.empty_like(topk_weights)
    dw13 = torch.empty(w13_qdata.shape, dtype=torch.float32, device=grad_y.device)
    dw2 = torch.empty(w2_qdata.shape, dtype=torch.float32, device=grad_y.device)
    if shared_w13_qdata is None:
        assert sym_buffer_handle.shared_experts == 0
        dual_hidden_size = 2 * sym_buffer_handle.intermediate
        dsw13 = grad_y.new_empty(
            (sym_buffer_handle.shared_experts, dual_hidden_size, sym_buffer_handle.hidden),
            dtype=torch.float32,
        )
        dsw2 = grad_y.new_empty(
            (sym_buffer_handle.shared_experts, sym_buffer_handle.hidden, sym_buffer_handle.intermediate),
            dtype=torch.float32,
        )
    else:
        assert shared_w2_qdata is not None
        dsw13 = torch.empty(shared_w13_qdata.shape, dtype=torch.float32, device=grad_y.device)
        dsw2 = torch.empty(shared_w2_qdata.shape, dtype=torch.float32, device=grad_y.device)
    return dx, dalpha, dw13, dw2, dsw13, dsw2


# ---------------------------------------------------------------------------
# Quantization policy
# ---------------------------------------------------------------------------


def _validate_activation_config(act_quant_config: MXQuantizeConfig, *, name: str = "act_quant_config") -> None:
    """Validate the fixed activation quantization policy.

    The fused op quantizes each activation per token along the reduction axis
    and takes no block-MX activation scales, so only a plain ``MXQuantizeConfig``
    with the required block size, rounding mode, scale algorithm, and output
    range is accepted.
    """
    if type(act_quant_config) is not MXQuantizeConfig:
        raise ValueError(
            f"MX MegaMoE requires an MXQuantizeConfig activation policy, got {type(act_quant_config).__name__}."
        )
    if act_quant_config.elem_dtype is not torch.float8_e4m3fn:
        raise ValueError(
            f"MX MegaMoE supports E4M3 activations only; got {name}.elem_dtype={act_quant_config.elem_dtype}."
        )
    if act_quant_config.block_size != _BLOCK_SIZE:
        raise ValueError(
            f"MX MegaMoE requires block_size={_BLOCK_SIZE}; got {name}.block_size={act_quant_config.block_size}."
        )
    if act_quant_config.round_mode != "rint":
        raise ValueError(
            f'MX MegaMoE requires round_mode="rint"; got {name}.round_mode={act_quant_config.round_mode!r}.'
        )
    if act_quant_config.scale_alg not in (0, 1):
        raise ValueError(f"MX MegaMoE supports scale_alg 0 or 1; got {name}.scale_alg={act_quant_config.scale_alg}.")
    if act_quant_config.dst_type_max != 0.0:
        raise ValueError(
            f"MX MegaMoE requires dst_type_max=0.0; got {name}.dst_type_max={act_quant_config.dst_type_max}."
        )


@torch._dynamo.allow_in_graph
class _QuantizePayload(torch.autograd.Function):
    """Normalize a weight wrapper to an MX-quantized payload and re-wrap it.

    High-precision payloads are quantized, FP4 ``MXTensor`` payloads are
    converted to block MX, and other already-quantized payloads pass through
    unchanged.  The backward is a straight-through pass because the quantized
    payload keeps the wrapper's logical shape and dtype.
    """

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx,
        weight: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor,
    ) -> MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor:
        payload = weight.to_tensor()
        weight_config = weight.weight_config
        activation_config = weight.activation_config
        if isinstance(payload, MXTensor) and payload.quant_config.elem_dtype is torch.float4_e2m1fn_x2:
            assert isinstance(weight, BlockMXTrainingWeightWrapperTensor)
            assert type(weight_config) is BlockMXQuantizeConfig
            quantized = payload.to_block_mx(weight_config)
            return type(weight)(quantized, weight_config=weight_config, activation_config=activation_config)
        if isinstance(payload, BaseQuantizedTensor):
            return weight
        if isinstance(weight, BlockMXTrainingWeightWrapperTensor):
            assert type(weight_config) is BlockMXQuantizeConfig
            quantized = BlockMXTensor.from_hp(payload, weight_config, -1, activation_config)
        elif isinstance(weight, MXTrainingWeightWrapperTensor):
            assert type(weight_config) is MXQuantizeConfig
            quantized = DualAxisMXTensor.from_hp(payload, weight_config, activation_config)
        else:
            raise TypeError(f"MX MegaMoE requires an MX or Block MX expert weight, got {type(weight).__name__}.")
        return type(weight)(quantized, weight_config=weight_config, activation_config=activation_config)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # pyrefly: ignore [bad-override]
        return grad_output


def quantize_payload(
    weight: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor,
) -> MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor:
    """Return ``weight`` with an MX-quantized payload.

    High-precision payloads are quantized, FP4 ``MXTensor`` payloads are
    converted to block MX, and other quantized payloads are reused unchanged.
    Except for the reused-payload case, the returned wrapper owns newly
    allocated quantized tensors outside FSDP-managed prequantized storage.
    Callers that retain the wrapper across forward keep those tensors alive.
    """
    if not isinstance(weight, (MXTrainingWeightWrapperTensor, BlockMXTrainingWeightWrapperTensor)):
        raise ValueError(
            "quantize_payload expects an MXTrainingWeightWrapperTensor or BlockMXTrainingWeightWrapperTensor, "
            f"got {type(weight).__name__}."
        )
    return _QuantizePayload.apply(weight)


# ---------------------------------------------------------------------------
# Autograd Function
# ---------------------------------------------------------------------------


@torch._dynamo.allow_in_graph
class _MXMegaMoE(torch.autograd.Function):
    """Autograd boundary around the fused MXFP8 forward and backward ops."""

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor,
        w2: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor,
        shared_w13: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor | None,
        shared_w2: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor | None,
        sym_buffer_handle: MXMegaMoESymmBufferHandle,
        activation_clamp: float | None,
        deterministic: bool | None = None,
        save_quantized_activations: bool = False,
        recompute_l1: bool = True,
        recompute_shared_l1: bool | None = None,
    ):
        """Validate inputs, run the fused forward, and save the replay Plan."""
        if not isinstance(x, torch.Tensor):
            raise ValueError("MX MegaMoE expects activations in torch.Tensor or MXTensor.")
        if x.dtype is not torch.bfloat16:
            raise ValueError(f"MX MegaMoE expects BF16 activations; got {x.dtype}.")
        if x.ndim != 2 or topk_ids.ndim != 2 or topk_weights.ndim != 2:
            raise ValueError(
                "MX MegaMoE expects 2-D inputs: x [S,H], topk_ids [S,K], and topk_weights [S,K]; got "
                f"x={tuple(x.shape)}, topk_ids={tuple(topk_ids.shape)}, topk_weights={tuple(topk_weights.shape)}."
            )
        if topk_ids.shape[0] != x.shape[0] or topk_weights.shape[0] != x.shape[0]:
            raise ValueError(
                "MX MegaMoE expects matching token counts for x, topk_ids, and topk_weights; got "
                f"x={tuple(x.shape)}, topk_ids={tuple(topk_ids.shape)}, topk_weights={tuple(topk_weights.shape)}."
            )
        if topk_ids.shape != topk_weights.shape:
            raise ValueError(
                "MX MegaMoE expects topk_ids and topk_weights to have matching [S,K] shapes; got "
                f"topk_ids={tuple(topk_ids.shape)}, topk_weights={tuple(topk_weights.shape)}."
            )
        if topk_ids.shape[1] != sym_buffer_handle.topk:
            raise ValueError(
                f"MX MegaMoE expects top-k={sym_buffer_handle.topk}; got "
                f"topk_ids={tuple(topk_ids.shape)}, topk_weights={tuple(topk_weights.shape)}."
            )
        if x.shape[0] > sym_buffer_handle.max_tokens:
            raise ValueError(
                f"MX MegaMoE input has {x.shape[0]} tokens, exceeding the symmetric buffer capacity "
                f"{sym_buffer_handle.max_tokens}."
            )
        if x.size(-1) != sym_buffer_handle.hidden:
            raise ValueError(f"MX MegaMoE expects x of shape [S,{sym_buffer_handle.hidden}]; got {tuple(x.shape)}.")

        if (sym_buffer_handle.shared_experts > 0) != (shared_w13 is not None):
            raise ValueError(
                f"MX MegaMoE buffer was created with {sym_buffer_handle.shared_experts} shared experts; "
                f"shared weights were {'provided' if shared_w13 is not None else 'omitted'}."
            )
        if (shared_w13 is None) != (shared_w2 is None):
            raise ValueError("MX MegaMoE requires both shared expert weights or neither.")
        for weight in (w13, w2, shared_w13, shared_w2):
            if weight is None:
                continue
            payload = weight.to_tensor()
            if not isinstance(payload, (BlockMXTensor, DualAxisMXTensor)):
                raise TypeError(
                    f"MX MegaMoE requires a block MX or dual-axis weight payload, got {type(payload).__name__}."
                )

        if w13.shape != (
            sym_buffer_handle.local_experts,
            2 * sym_buffer_handle.intermediate,
            sym_buffer_handle.hidden,
        ):
            raise ValueError(f"MX MegaMoE w13 shape mismatch: {tuple(w13.shape)}.")
        if w2.shape != (
            sym_buffer_handle.local_experts,
            sym_buffer_handle.hidden,
            sym_buffer_handle.intermediate,
        ):
            raise ValueError(f"MX MegaMoE w2 shape mismatch: {tuple(w2.shape)}.")
        if shared_w13 is not None:
            assert shared_w2 is not None
            if shared_w13.shape != (
                sym_buffer_handle.shared_experts,
                2 * sym_buffer_handle.intermediate,
                sym_buffer_handle.hidden,
            ):
                raise ValueError(f"MX MegaMoE shared w13 shape mismatch: {tuple(shared_w13.shape)}.")
            if shared_w2.shape != (
                sym_buffer_handle.shared_experts,
                sym_buffer_handle.hidden,
                sym_buffer_handle.intermediate,
            ):
                raise ValueError(f"MX MegaMoE shared w2 shape mismatch: {tuple(shared_w2.shape)}.")

        if recompute_l1 is not True:
            raise ValueError(f"MX MegaMoE only supports recompute_l1=True; got {recompute_l1!r}.")
        if shared_w13 is not None and recompute_shared_l1 not in (None, True):
            raise ValueError(
                "MX MegaMoE only supports recompute_shared_l1=True (or None, which follows recompute_l1) "
                f"with shared experts; got {recompute_shared_l1!r}."
            )

        if save_quantized_activations:
            if isinstance(x, MXTensor):
                if x.quant_axis != x.ndim - 1:
                    raise ValueError("The activation is quantized along a wrong axis.")
                if x.quant_config != w13.activation_config:
                    raise ValueError(
                        "The activation is quantized with a config inconsistent with w13's activation_config."
                    )
            elif isinstance(x, torch.Tensor) and not isinstance(x, BaseQuantizedTensor):
                x = MXTensor.from_hp(x, w13.activation_config, -1)
            else:
                raise TypeError(f"Only torch.Tensor or MXTensor is allowed for the activations, got {type(x)}.")
        elif not isinstance(x, torch.Tensor) or isinstance(x, BaseQuantizedTensor):
            raise TypeError(
                "The activation must be a torch.Tensor exactly when save_quantized_activations is False, "
                f"got {type(x)}."
            )

        # The fused op takes int32.
        topk_ids = topk_ids.to(torch.int32)

        w13_forward = w13.to_tensor().to_mx_tensor(-1)
        w2_forward = w2.to_tensor().to_mx_tensor(-1)
        s13_forward = None if shared_w13 is None else shared_w13.to_tensor().to_mx_tensor(-1)
        s2_forward = None if shared_w2 is None else shared_w2.to_tensor().to_mx_tensor(-1)

        scale_alg = w2.activation_config.scale_alg
        round_mode = w2.activation_config.round_mode
        deterministic_flag = torch.are_deterministic_algorithms_enabled() if deterministic is None else deterministic
        x_data = x.qdata if isinstance(x, MXTensor) else x
        x_scale = x.scale if isinstance(x, MXTensor) else None

        y, plan, routed_reserve, shared_reserve = torch.ops.torchao_npu.mega_moe_fwd(
            x_data,
            topk_ids,
            topk_weights,
            w13_forward.qdata,
            w13_forward.scale,
            w2_forward.qdata,
            w2_forward.scale,
            sym_buffer_handle,
            x_scale,
            None if s13_forward is None else s13_forward.qdata,
            None if s13_forward is None else s13_forward.scale,
            None if s2_forward is None else s2_forward.qdata,
            None if s2_forward is None else s2_forward.scale,
            weight_quant_mode="mxfp8_perblock",
            shared_weight_quant_mode="mxfp8_perblock",
            activation_clamp=activation_clamp,
            recompute_l1=recompute_l1,
            recompute_shared_l1=recompute_shared_l1,
            deterministic=deterministic_flag,
            round_mode=round_mode,
            scale_alg=scale_alg,
        )
        if recompute_l1:
            if routed_reserve.numel() != 0:
                raise RuntimeError("MX MegaMoE returned a routed L1 reserve when recompute_l1=True.")
            routed_reserve = None
        if shared_w13 is None:
            if shared_reserve.numel() != 0:
                raise RuntimeError("MX MegaMoE returned a shared L1 reserve when no shared experts are configured.")
            shared_reserve = None
        else:
            recompute_shared = recompute_l1 if recompute_shared_l1 is None else recompute_shared_l1
            if recompute_shared:
                if shared_reserve.numel() != 0:
                    raise RuntimeError("MX MegaMoE returned a shared L1 reserve when recompute_shared_l1=True.")
                shared_reserve = None
            elif shared_reserve.numel() == 0:
                raise RuntimeError("MX MegaMoE requires a shared L1 reserve when recompute_shared_l1=False.")

        # Save the wrapper tensors rather than derived quantized views so
        # backward re-reads weights refreshed by FSDP's pre-backward all-gather.
        ctx.save_for_backward(
            x,
            topk_ids,
            topk_weights,
            plan,
            w13,
            w2,
            shared_w13,
            shared_w2,
            routed_reserve,
            shared_reserve,
        )
        ctx.sym_buffer_handle = sym_buffer_handle
        ctx.activation_clamp = activation_clamp
        ctx.scale_alg = scale_alg
        ctx.round_mode = round_mode
        ctx.deterministic = deterministic
        ctx.recompute_l1 = recompute_l1
        ctx.recompute_shared_l1 = recompute_shared_l1
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):  # pyrefly: ignore [bad-override]
        """Replay the saved Plan and return activation, routing, and weight gradients."""
        (
            x,
            topk_ids,
            topk_weights,
            plan,
            w13,
            w2,
            shared_w13,
            shared_w2,
            routed_l1_reserve,
            shared_l1_reserve,
        ) = ctx.saved_tensors

        # Re-derive quantized views from the saved wrappers after FSDP's
        # pre-backward all-gather has refreshed the wrapper storage.  Payload
        # types were validated in forward.
        w13_forward = w13.to_tensor().to_mx_tensor(-1)
        w13_backward = w13.to_tensor().to_mx_tensor(-2)
        w2_backward = w2.to_tensor().to_mx_tensor(-2)
        if shared_w13 is None:
            s13_forward = s13_backward = s2_backward = None
        else:
            assert shared_w2 is not None
            s13_forward = shared_w13.to_tensor().to_mx_tensor(-1)
            s13_backward = shared_w13.to_tensor().to_mx_tensor(-2)
            s2_backward = shared_w2.to_tensor().to_mx_tensor(-2)

        if grad_y.shape != x.shape:
            raise ValueError(
                f"The shape of grad_y {tuple(grad_y.shape)} is not consistent with that of the "
                f"activation {tuple(x.shape)}."
            )

        assert (s13_forward is None) == (s13_backward is None) == (s2_backward is None)

        deterministic_flag = (
            torch.are_deterministic_algorithms_enabled() if ctx.deterministic is None else ctx.deterministic
        )
        x_data = x.qdata if isinstance(x, MXTensor) else x
        x_scale = x.scale if isinstance(x, MXTensor) else None

        dx, dalpha, dw13, dw2, dsw13, dsw2 = torch.ops.torchao_npu.mega_moe_bwd(
            grad_y,
            x_data,
            topk_ids,
            topk_weights,
            w13_backward.qdata,
            w13_backward.scale,
            w2_backward.qdata,
            w2_backward.scale,
            w13_forward.qdata,
            w13_forward.scale,
            plan,
            ctx.sym_buffer_handle,
            x_scale,
            None if s13_forward is None else s13_forward.qdata,
            None if s13_forward is None else s13_forward.scale,
            None if s13_backward is None else s13_backward.qdata,
            None if s13_backward is None else s13_backward.scale,
            None if s2_backward is None else s2_backward.qdata,
            None if s2_backward is None else s2_backward.scale,
            routed_l1_reserve,
            shared_l1_reserve,
            weight_quant_mode="mxfp8_perblock",
            shared_weight_quant_mode="mxfp8_perblock",
            activation_clamp=ctx.activation_clamp,
            recompute_l1=ctx.recompute_l1,
            recompute_shared_l1=ctx.recompute_shared_l1,
            deterministic=deterministic_flag,
            round_mode=ctx.round_mode,
            scale_alg=ctx.scale_alg,
        )
        if s13_forward is None:
            assert dsw13.numel() == 0 and dsw2.numel() == 0
            dsw13 = None
            dsw2 = None

        return (
            dx,
            None,
            dalpha,
            dw13,
            dw2,
            dsw13,
            dsw2,
            # The symmetric-buffer handle and scalar options need no gradient.
            None,
            None,
            None,
            None,
            None,
            None,
        )


# ---------------------------------------------------------------------------
# Public wrapper
# ---------------------------------------------------------------------------


def mx_mega_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor,
    w2: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor,
    shared_w13: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor | None,
    shared_w2: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor | None,
    sym_buffer_handle: MXMegaMoESymmBufferHandle,
    *,
    activation_clamp: float | None = None,
    deterministic: bool | None = None,
    save_quantized_activations: bool = False,
    recompute_l1: bool = True,
    recompute_shared_l1: bool | None = None,
) -> torch.Tensor:
    """Run the differentiable MXFP8 MegaMoE through the fused training pair.

    ``w13`` and ``w2`` are local routed-expert training wrappers; the optional
    shared pair uses the same wrapper types.  ``w13`` and ``shared_w13`` keep
    their stored gate/up axis ``(E, 2, F, D)`` / ``(2, F, D)``, flattened here
    to the op's ``(E, 2F, D)`` layout so autograd restores the stored layout in
    backward.  The shared pair reaches the op as ``(S, 2F, D)`` / ``(S, H, I)``,
    gaining ``S = 1`` when the stored form has no expert axis.  Each weight
    carries its own quantization configs.

    ``x`` is a 2-D BF16 activation ``[S, H]``; ``topk_ids`` and
    ``topk_weights`` are 2-D ``[S, K]`` with matching shapes.  ``K`` must equal
    ``sym_buffer_handle.topk`` and ``S`` must not exceed
    ``sym_buffer_handle.max_tokens``.  With ``save_quantized_activations``
    ``x`` may instead be a matching pre-quantized ``MXTensor``.  ``topk_ids``
    is cast to int32 and ``topk_weights`` is passed through.
    ``sym_buffer_handle`` is created outside the compiled region by the
    adaptor.  ``recompute_l1`` and ``recompute_shared_l1`` control backward
    L1 recomputation (``None`` for shared follows ``recompute_l1``).
    ``deterministic=None`` follows torch's deterministic-algorithms setting,
    which TorchTitan configures from ``--debug.deterministic`` via
    ``torch.use_deterministic_algorithms``; ``activation_clamp`` applies the
    optional activation limit.
    """
    if (shared_w13 is None) != (shared_w2 is None):
        raise ValueError("MX MegaMoE requires both shared expert weights or neither.")
    for name, weight in (("w13", w13), ("w2", w2)):
        if not isinstance(weight, (MXTrainingWeightWrapperTensor, BlockMXTrainingWeightWrapperTensor)):
            raise ValueError(
                f"MX MegaMoE expects {name} to be a local MXTrainingWeightWrapperTensor or "
                f"BlockMXTrainingWeightWrapperTensor, got {type(weight).__name__}."
            )
    for name, weight in (("shared_w13", shared_w13), ("shared_w2", shared_w2)):
        if weight is not None and not isinstance(
            weight, (MXTrainingWeightWrapperTensor, BlockMXTrainingWeightWrapperTensor)
        ):
            raise ValueError(
                f"MX MegaMoE expects {name} to be a local MXTrainingWeightWrapperTensor or "
                f"BlockMXTrainingWeightWrapperTensor, got {type(weight).__name__}."
            )
    w13 = w13.flatten(-3, -2)
    if shared_w13 is not None:
        assert shared_w2 is not None
        # Shared experts may be stored without the leading expert axis, meaning
        # a single one; add it only when it is missing.  Use a view rather than
        # ``unsqueeze``: a pre-quantized payload has no unsqueeze handler.
        if shared_w13.dim() == 3:
            shared_w13 = shared_w13.flatten(-3, -2)
            shared_w13 = shared_w13.view(1, *shared_w13.shape)
            shared_w2 = shared_w2.view(1, *shared_w2.shape)
        else:
            shared_w13 = shared_w13.flatten(-3, -2)
    return _MXMegaMoE.apply(
        x,
        topk_ids,
        topk_weights,
        w13,
        w2,
        shared_w13,
        shared_w2,
        sym_buffer_handle,
        activation_clamp,
        deterministic,
        save_quantized_activations,
        recompute_l1,
        recompute_shared_l1,
    )
