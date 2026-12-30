# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this repository.

"""ETD100T A8 retained virtual fusions.

The A8 KDA reference recurrence is stepwise; the spec itself states that
production replaces it with a chunkwise fused kernel. Capture models that
kernel at the same neutral ``virt`` boundary used by the other families: one
forward node and one backward node per KDA layer execution instead of an
O(sequence) eager step graph. The cost model prices the same chunked delta
rule math; real-device calls fail explicitly.
"""

import torch

from torchtitan_simulator.capture.tensor_semantics import (
    OperatorTensorSemantics,
    TensorMeaning,
    register_tensor_semantics,
)
from torchtitan_simulator.compat.system3_fusions import engram_hash


@torch.library.custom_op("virt::gated_delta_rule", mutates_args=())
def gdr_chunk_delta(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay_logit: torch.Tensor,
    beta: torch.Tensor,
    write: torch.Tensor,
    attention_masks: torch.Tensor,
    lower_bound: float,
) -> torch.Tensor:
    raise RuntimeError("the virtual chunk KDA is available only for Meta simulation")


@gdr_chunk_delta.register_fake
def _gdr_chunk_delta_meta(q, k, v, decay_logit, beta, write, attention_masks, lower_bound):
    return torch.empty_like(q)


@torch.library.custom_op("virt::gated_delta_rule_grad", mutates_args=())
def gdr_chunk_delta_grad(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay_logit: torch.Tensor,
    beta: torch.Tensor,
    write: torch.Tensor,
    attention_masks: torch.Tensor,
    dy: torch.Tensor,
    lower_bound: float,
) -> list[torch.Tensor]:
    raise RuntimeError("the virtual chunk KDA backward is available only for Meta simulation")


@gdr_chunk_delta_grad.register_fake
def _gdr_chunk_delta_grad_meta(q, k, v, decay_logit, beta, write, attention_masks, dy, lower_bound):
    return [torch.empty_like(t) for t in (q, k, v, decay_logit)] + [
        torch.empty_like(beta),
        torch.empty_like(write),
    ]


def _gdr_chunk_delta_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:7])
    ctx.lower_bound = inputs[7]


def _gdr_chunk_delta_backward(ctx, dy):
    # The validity mask and lower bound are fixed inputs.
    return (*gdr_chunk_delta_grad(*ctx.saved_tensors, dy, ctx.lower_bound), None, None)


gdr_chunk_delta.register_autograd(_gdr_chunk_delta_backward, setup_context=_gdr_chunk_delta_setup)


_ETD_KDA_INPUTS = (
    ("q", TensorMeaning("query", ("batch", "sequence", "head", "key_head_dim"))),
    ("k", TensorMeaning("key", ("batch", "sequence", "head", "key_head_dim"))),
    ("v", TensorMeaning("value", ("batch", "sequence", "head", "value_head_dim"))),
    (
        "decay_logit",
        TensorMeaning("decay_coefficient", ("batch", "sequence", "head", "value_head_dim")),
    ),
    ("beta", TensorMeaning("update_gate", ("batch", "sequence", "head"))),
    ("write", TensorMeaning("write_gate", ("batch", "sequence", "head"))),
    ("attention_masks", TensorMeaning("sequence_mask", ("batch", "sequence"))),
)
_ETD_KDA_OUTPUT = TensorMeaning("attention_output", ("batch", "sequence", "head", "value_head_dim"))


def _register_fusion_semantics(
    forward: torch.library.CustomOpDef,
    backward: torch.library.CustomOpDef,
    inputs: tuple[tuple[str, TensorMeaning], ...],
    output: TensorMeaning,
) -> None:
    register_tensor_semantics(str(forward._opoverload), OperatorTensorSemantics(inputs, (output,)))
    output_gradient = TensorMeaning("output_gradient", output.axes, output.unknown_leading_axes)
    gradients = tuple(
        TensorMeaning(f"{meaning.role}_gradient", meaning.axes, meaning.unknown_leading_axes)
        for _, meaning in inputs[:-1]
    )
    register_tensor_semantics(
        str(backward._opoverload), OperatorTensorSemantics((*inputs, ("dy", output_gradient)), gradients)
    )


_register_fusion_semantics(gdr_chunk_delta, gdr_chunk_delta_grad, _ETD_KDA_INPUTS, _ETD_KDA_OUTPUT)


def install_etd_virtual_fusions(scope):
    """Replace the stepwise KDA recurrence and the Engram rolling hash with
    the retained fusion boundaries."""
    from torchtitan_npu.models.etd100t.model import EngramMemory, KDAAttention

    def recurrent(module, q, k, v, decay_logit, beta, write, attention_masks):
        masks = (
            attention_masks.reshape(attention_masks.shape[0], attention_masks.shape[1])
            if attention_masks.dim() == 3
            else attention_masks
        )
        output = gdr_chunk_delta(q, k, v, decay_logit, beta, write, masks, module.lower_bound)
        return output.reshape(output.shape[0], output.shape[1], -1)

    scope.replace(KDAAttention, "_recurrent", recurrent)

    def hash_keys(module, token_ids):
        # The reference Horner recurrence (per-head primes, the order window
        # shifts, and the modular reduction) as one integer-mix boundary
        # matching the inference engram hash family.
        keys = []
        for oi, order in enumerate(module.orders):
            primes = torch.tensor(
                [
                    1_000_003 + 2_114 * (head + 1) + 97 * order + 31 * module.layer_id
                    for head in range(module.heads)
                ],
                dtype=torch.int64,
                device=token_ids.device,
            )
            keys.append(engram_hash(token_ids, primes, module.rows, order))
        # Concatenate along the last axis so the fused keys match the eager
        # (batch, sequence, orders*heads) layout; a stacked 4-D tensor would
        # leak the orders axis into the residual stream.
        return torch.cat(keys, dim=-1)

    scope.replace(EngramMemory, "_hash_keys", hash_keys)
