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
pattern as Kimi's ``kimi_sim`` and Qwen3.5's ``qwen3_5_sim`` fusions.
Real-device calls fail explicitly. Installation is opt-in: the simulator
replaces the seam only when ``SimulationConfig.enable_bsa_fusion`` is set
(default off, eager reference operators).

Everything around the fusion stays native dispatch: block pooling, block score
dot product, top-k block selection, and padding/crop. The mask is consumed
through the boolean gate ``masked_fill(mask < 1e-6)`` so the backward routes
None to ``block_mask_BHqq``.
"""

import torch

from torchtitan_simulator.capture.tensor_semantics import (
    OperatorTensorSemantics,
    TensorMeaning,
    register_tensor_semantics,
)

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
    """Declare roles for one forward/backward op pair.

    ``differentiable_roles`` lists the forward argument names that receive a
    gradient at this boundary; scalar hyperparameters keep their declared
    input meaning without a gradient output.
    """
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


@torch.library.custom_op("multi_head_moe_sim::bsa_attention", mutates_args=())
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


@torch.library.custom_op("multi_head_moe_sim::bsa_attention_grad", mutates_args=())
def bsa_attention_grad(
    q_BHTD: torch.Tensor,
    k_BHTD: torch.Tensor,
    v_BHTD: torch.Tensor,
    block_mask_BHqq: torch.Tensor,
    selected_blocks: int,
    dy_BHTD: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Virtual backward of the fused BSA block-sparse attention kernel."""
    raise RuntimeError("multi_head_moe virtual BSA attention backward is available only for Meta simulation")


@bsa_attention_grad.register_fake
def _bsa_grad_meta(q_BHTD, k_BHTD, v_BHTD, block_mask_BHqq, selected_blocks, dy_BHTD):
    return torch.empty_like(q_BHTD), torch.empty_like(k_BHTD), torch.empty_like(v_BHTD)


def _bsa_setup(ctx, inputs, output):
    q, k, v, mask, selected_blocks = inputs
    ctx.save_for_backward(q, k, v, mask)
    ctx.selected_blocks = int(selected_blocks)


def _bsa_backward(ctx, dy):
    # Matches the eager BSA path: ``block_mask_BHqq`` enters through the
    # boolean gate ``masked_fill(mask < 1e-6)``, so no gradient flows through
    # the block mask.
    q, k, v, mask = ctx.saved_tensors
    grads = bsa_attention_grad(q, k, v, mask, ctx.selected_blocks, dy)
    return (*grads, None, None)


bsa_attention.register_autograd(_bsa_backward, setup_context=_bsa_setup)

_register_fusion_semantics(
    bsa_attention,
    bsa_attention_grad,
    _BSA_INPUTS,
    _BSA_OUTPUT,
    "dy_BHTD",
    ("q_BHTD", "k_BHTD", "v_BHTD"),
)


def _bsa_bridge(q_BHTD, k_BHTD, v_BHTD, block_mask_BHqq, selected_blocks):
    return bsa_attention(q_BHTD, k_BHTD, v_BHTD, block_mask_BHqq, selected_blocks)


def install_multi_head_moe_meta_support(scope) -> None:
    """Replace the eager BSA attention fallback with the virtual fused op."""
    import torchtitan_npu.models.multi_head_moe.model as owner

    scope.replace(owner, "run_bsa_attention", _bsa_bridge)


__all__ = [
    "bsa_attention",
    "bsa_attention_grad",
    "install_multi_head_moe_meta_support",
]
