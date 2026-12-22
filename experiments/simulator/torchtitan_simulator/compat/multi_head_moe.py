# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dispatcher-visible Meta contracts for the multi_head_moe BSA attention core.

The model's BSA attention has a single seam (``run_bsa_attention`` in
``torchtitan_npu.models.multi_head_moe.model``). A production NPU build binds
a fused block-sparse attention kernel there (the CANN
``aclnnBlockSparseAttention`` family computes only selected blocks). The eager
fallback materializes the full score matrix, which misrepresents the
architecture's execution, so the simulator exposes the fused boundary as a
virtual custom op with a fake Meta kernel and explicit backward op — the same
pattern as the Kimi and Qwen3.5 fused-boundary fusions.
Real-device calls fail explicitly. Installation is opt-in: the simulator
replaces the seam only when ``SimulationConfig.enable_bsa_fusion`` is set
(default off, eager reference operators).

Everything around the fusion stays native dispatch: block pooling, block score
dot product, hard top-k block selection, and padding/crop. The mask is consumed
through the boolean gate ``masked_fill(mask < 1e-6)`` so its backward routes
None to ``block_mask_BHqq``. Under the same gate, the local ``apply_rotary_emb``
bridges to ``torch_npu.npu_rotary_mul`` and the silu-gated activation shared by
the common FeedForward (shared experts) and GroupedExperts (routed experts)
collapses into ``virt.swiglu_clamp`` — the gate/up projections and grouped
GEMMs stay native dispatch.
"""

import torch

from torchtitan_simulator.capture.tensor_semantics import (
    OperatorTensorSemantics,
    TensorMeaning,
    register_tensor_semantics,
)
from torchtitan_simulator.compat.virt_swiglu import swiglu_clamp

_QKV_AXES = ("batch", "head", "sequence", "head_dim")
_MASK_AXES = ("batch", "head", "q_blocks", "kv_blocks")

_BSA_INPUTS = (
    ("q_BHTD", TensorMeaning("query", _QKV_AXES)),
    ("k_BHTD", TensorMeaning("key", _QKV_AXES)),
    ("v_BHTD", TensorMeaning("value", _QKV_AXES)),
    ("block_mask_BHqq", TensorMeaning("block_mask", _MASK_AXES)),
)
_BSA_OUTPUT = TensorMeaning("attention_output", _QKV_AXES)


def _register_fusion_semantics(
    forward: torch.library.CustomOpDef,
    backward: torch.library.CustomOpDef,
    inputs: tuple[tuple[str, TensorMeaning], ...],
    output: TensorMeaning,
    dy_name: str,
    differentiable_roles: tuple[str, ...],
) -> None:
    """Declare roles for one forward/backward op pair."""
    register_tensor_semantics(str(forward._opoverload), OperatorTensorSemantics(inputs, (output,)))
    output_gradient = TensorMeaning("output_gradient", output.axes, output.unknown_leading_axes)
    meaning_by_name = dict(inputs)
    backward_output_meanings = tuple(
        TensorMeaning(
            f"{meaning_by_name[name].role}_gradient",
            meaning_by_name[name].axes,
            meaning_by_name[name].unknown_leading_axes,
        )
        for name in differentiable_roles
    )
    backward_inputs = (*inputs, (dy_name, output_gradient))
    register_tensor_semantics(
        str(backward._opoverload),
        OperatorTensorSemantics(backward_inputs, backward_output_meanings),
    )


@torch.library.custom_op("virt::bsa_attention", mutates_args=())
def bsa_attention(
    q_BHTD: torch.Tensor,
    k_BHTD: torch.Tensor,
    v_BHTD: torch.Tensor,
    block_mask_BHqq: torch.Tensor,
    selected_blocks: int,
) -> torch.Tensor:
    """Virtual boundary of the fused BSA block-sparse attention kernel.

    ``selected_blocks`` (per query row) records how many key blocks the
    production kernel computes; the cost model reads it from the captured
    node attributes.
    """
    raise RuntimeError("multi_head_moe virtual BSA attention is available only for Meta simulation")


@bsa_attention.register_fake
def _bsa_meta(q_BHTD, k_BHTD, v_BHTD, block_mask_BHqq, selected_blocks):
    return torch.empty_like(q_BHTD)


@torch.library.custom_op("virt::bsa_attention_grad", mutates_args=())
def bsa_attention_grad(
    q_BHTD: torch.Tensor,
    k_BHTD: torch.Tensor,
    v_BHTD: torch.Tensor,
    block_mask_BHqq: torch.Tensor,
    selected_blocks: int,
    dy_BHTD: torch.Tensor,
) -> list[torch.Tensor]:
    """Virtual backward of the fused BSA block-sparse attention kernel."""
    raise RuntimeError("multi_head_moe virtual BSA attention backward is available only for Meta simulation")


@bsa_attention_grad.register_fake
def _bsa_grad_meta(q_BHTD, k_BHTD, v_BHTD, block_mask_BHqq, selected_blocks, dy_BHTD):
    return [
        torch.empty_like(q_BHTD),
        torch.empty_like(k_BHTD),
        torch.empty_like(v_BHTD),
        torch.empty_like(block_mask_BHqq),
    ]


def _bsa_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:4])
    ctx.selected_blocks = int(inputs[4])


def _bsa_backward(ctx, dy):
    q, k, v, mask = ctx.saved_tensors
    grads = bsa_attention_grad(q, k, v, mask, ctx.selected_blocks, dy)
    # Eager consumes the block mask through the boolean gate
    # (``masked_fill(mask < 1e-6)``), so no gradient flows back through the
    # mask; the virtual op keeps the fourth output slot for the cost adaptor
    # contract while autograd routes None for the mask and selected_blocks.
    _dq, _dk, _dv, _dmask = grads
    return (_dq, _dk, _dv, None, None)


bsa_attention.register_autograd(_bsa_backward, setup_context=_bsa_setup)

_register_fusion_semantics(
    bsa_attention,
    bsa_attention_grad,
    _BSA_INPUTS,
    _BSA_OUTPUT,
    "dy_BHTD",
    ("q_BHTD", "k_BHTD", "v_BHTD", "block_mask_BHqq"),
)


def _bsa_bridge(q_BHTD, k_BHTD, v_BHTD, block_mask_BHqq, selected_blocks):
    return bsa_attention(q_BHTD, k_BHTD, v_BHTD, block_mask_BHqq, selected_blocks)


def _rotary_bridge(x: torch.Tensor, rotary_emb: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Fused interleave RoPE via ``torch_npu.npu_rotary_mul``."""
    import torch_npu

    _, cos_half, sin_half = rotary_emb
    cos = torch.repeat_interleave(cos_half, 2, dim=-1)
    sin = torch.repeat_interleave(sin_half, 2, dim=-1)
    cos = cos.reshape(1, cos.shape[0], 1, -1).to(x.dtype)
    sin = sin.reshape(1, sin.shape[0], 1, -1).to(x.dtype)
    out = torch_npu.npu_rotary_mul(x.float(), cos, sin, rotary_mode="interleave")
    return out.type_as(x)


def _feed_forward_bridge(self, x):
    return self.w2(swiglu_clamp(self.w3(x), self.w1(x), None))


def _grouped_experts_bridge(self, x_RD, num_tokens_per_expert_E, *, routed_scores_R=None):
    import spmd_types as spmd
    from torch.distributed.tensor import DTensor
    from torchtitan.distributed.spmd_types import spmd_mesh_size
    from torchtitan.distributed.utils import get_spmd_backend

    if isinstance(self.w1_EFD, DTensor):
        w1 = self.w1_EFD.to_local()
        assert isinstance(self.w2_EDF, DTensor)
        w2 = self.w2_EDF.to_local()
        assert isinstance(self.w3_EFD, DTensor)
        w3 = self.w3_EFD.to_local()
    else:
        w1 = self.w1_EFD
        w2 = self.w2_EDF
        w3 = self.w3_EFD

    offsets = torch.cumsum(num_tokens_per_expert_E, dim=0, dtype=torch.int32)
    if get_spmd_backend() == "spmd_types" and spmd.is_type_checking() and spmd_mesh_size("ep") == 1:
        for axis in ("dp", "cp"):
            spmd.mutate_type(offsets, axis, src=spmd.P, dst=spmd.V)

    gate = self._grouped_mm(A=x_RD.bfloat16(), B_t=w1.bfloat16().transpose(-2, -1), offs=offsets)
    up = self._grouped_mm(A=x_RD.bfloat16(), B_t=w3.bfloat16().transpose(-2, -1), offs=offsets)
    hidden = swiglu_clamp(up, gate, None)
    return self._grouped_mm(A=hidden, B_t=w2.bfloat16().transpose(-2, -1), offs=offsets).type_as(x_RD)


def install_multi_head_moe_meta_support(scope) -> None:
    """Replace the eager BSA attention fallback and eager activations with virtual fused ops."""
    from torchtitan.models.common.feed_forward import FeedForward
    from torchtitan.models.common.moe import GroupedExperts

    import torchtitan_npu.models.multi_head_moe.model as owner

    scope.replace(owner, "run_bsa_attention", _bsa_bridge)
    scope.replace(owner, "apply_rotary_emb", _rotary_bridge)
    scope.replace(FeedForward, "forward", _feed_forward_bridge)
    scope.replace(GroupedExperts, "forward", _grouped_experts_bridge)


__all__ = [
    "bsa_attention",
    "bsa_attention_grad",
    "install_multi_head_moe_meta_support",
]
