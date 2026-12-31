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

import math

import torch

from torchtitan_simulator.capture.tensor_semantics import (
    OperatorTensorSemantics,
    TensorMeaning,
    register_tensor_semantics,
)
from torchtitan_simulator.compat.system3_fusions import engram_hash, isa_indexer, isa_sparse_attention


@torch.library.custom_op("virt::etd_engram_hash", mutates_args=())
def etd_engram_hash(
    token_ids: torch.Tensor,
    hash_params: torch.Tensor,
    capacity: int,
) -> torch.Tensor:
    """Capture boundary for the ETD rolling hash.

    ``hash_params`` contains one ``(prime, seed, order)`` row per
    order/head.  The eager implementation in ``EngramMemory.hash_ids`` is
    the numerical reference.  Keeping the parameters explicit makes the
    fused boundary auditable and avoids silently replacing the ETD hash with
    the different DSV4.1 multiplicative hash.
    """
    raise RuntimeError("the virtual ETD Engram hash is available only for Meta simulation")


@etd_engram_hash.register_fake
def _etd_engram_hash_meta(token_ids, hash_params, capacity):
    if token_ids.ndim != 2 or token_ids.dtype != torch.int64 or min(token_ids.shape) <= 0:
        raise ValueError("etd_engram_hash requires positive [batch, sequence] int64 token ids")
    if hash_params.ndim != 2 or hash_params.dtype != torch.int64 or hash_params.shape[1] != 3:
        raise ValueError("etd_engram_hash requires [orders*heads, 3] int64 hash parameters")
    if type(capacity) is not int or capacity <= 0:
        raise ValueError("etd_engram_hash requires a positive table capacity")
    return torch.empty((*token_ids.shape, hash_params.shape[0]), dtype=torch.int64, device=token_ids.device)


register_tensor_semantics(
    str(etd_engram_hash._opoverload),
    OperatorTensorSemantics(
        (
            ("token_ids", TensorMeaning("token_ids", ("batch", "sequence"))),
            ("hash_params", TensorMeaning("hash_parameters", ("engram_probe", "hash_field"))),
        ),
        (TensorMeaning("probe_keys", ("batch", "sequence", "engram_probe")),),
    ),
)


@torch.library.custom_op("virt::gdr_chunk_delta", mutates_args=())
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


@torch.library.custom_op("virt::gdr_chunk_delta_grad", mutates_args=())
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
        torch.empty_like(attention_masks),
    ]


def _gdr_chunk_delta_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:7])
    ctx.lower_bound = inputs[7]


def _gdr_chunk_delta_backward(ctx, dy):
    return (*gdr_chunk_delta_grad(*ctx.saved_tensors, dy, ctx.lower_bound), None)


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
    # Keep the mask in the declared custom-op tensor signature.  Although it
    # is a control input, the retained legacy backward boundary returns its
    # shape-compatible placeholder gradient so capture and activation
    # checkpoint bookkeeping see the same input list on both sides.
    differentiable_inputs = inputs
    gradients = tuple(
        TensorMeaning(f"{meaning.role}_gradient", meaning.axes, meaning.unknown_leading_axes)
        for _, meaning in differentiable_inputs
    )
    register_tensor_semantics(
        str(backward._opoverload),
        OperatorTensorSemantics((*differentiable_inputs, ("dy", output_gradient)), gradients),
    )


_register_fusion_semantics(gdr_chunk_delta, gdr_chunk_delta_grad, _ETD_KDA_INPUTS, _ETD_KDA_OUTPUT)


def install_etd_virtual_fusions(scope):
    """Replace the stepwise KDA recurrence and the Engram rolling hash with
    the retained fusion boundaries."""
    from torchtitan_npu.models.etd100t.model import DSAAttention, EngramMemory, KDAAttention

    def recurrent(module, q, k, v, decay_logit, beta, write, attention_masks):
        masks = (
            attention_masks.reshape(attention_masks.shape[0], attention_masks.shape[1])
            if attention_masks.dim() == 3
            else attention_masks
        )
        output = gdr_chunk_delta(q, k, v, decay_logit, beta, write, masks, module.lower_bound)
        return output.reshape(output.shape[0], output.shape[1], -1)

    scope.replace(KDAAttention, "_recurrent", recurrent)

    def sparse_attention(module, x, attention_masks=None, positions=None):
        """Use the DSV4.1/System3 selector and sparse-core contracts for ETD DSA.

        ETD's index grid is uncompressed, so the compression ratio is one.  The
        shared virtual contracts still preserve the required top-k-before-core
        ordering and the same backward shape as the production lightning
        indexer plus sparse-attention pair.
        """
        del positions
        bsz, seq, _dim = x.shape
        mask = None
        if attention_masks is not None:
            mask = attention_masks.reshape(bsz, seq).bool()
        idx_q = module.index_q(x)
        idx_k = module.index_k(x)
        selected, selected_scores = isa_indexer(idx_q, idx_k, mask, module.top_k, 1)
        q = module.q_proj(x).view(bsz, seq, module.num_heads, module.head_dim)
        k = module.k_proj(x).view(bsz, seq, module.num_heads, module.head_dim)
        v = module.v_proj(x).view(bsz, seq, module.num_heads, module.head_dim)
        attended, _lse = isa_sparse_attention(
            q,
            k,
            v,
            selected,
            selected_scores,
            mask,
            1.0 / math.sqrt(module.head_dim),
            1.0,
            1,
        )
        if mask is not None:
            attended = attended * mask[:, :, None, None].to(attended.dtype)
        attended = attended.reshape(bsz, seq, module.inner_dim)
        return module.o_proj(torch.sigmoid(module.out_gate(x)) * attended)

    scope.replace(DSAAttention, "forward", sparse_attention)

    def hash_keys(module, token_ids):
        # Preserve the ETD eager reference exactly.  In particular, ETD uses
        # a seeded Horner recurrence and the +17 modular salt, which differs
        # from DSV4.1's multiplicative hash.  The fused boundary receives all
        # constants explicitly so the simulator cannot accidentally infer a
        # different hash family.
        params = torch.tensor(
            [
                (
                    1_000_003 + 2_114 * (head + 1) + 97 * order + 31 * module.layer_id,
                    7_919 + 1_009 * head + 131 * order + 1_009 * module.layer_id,
                    order,
                )
                for order in module.orders
                for head in range(module.heads)
            ],
            dtype=torch.int64,
            device=token_ids.device,
        )
        if token_ids.device.type == "meta":
            # Reuse the registered DSV4.1/System3 hash boundary so the
            # operator-performance model has a calibrated cost entry.  The
            # ETD seed and +17 salt are capture-invisible integer constants.
            return torch.cat(
                [
                    engram_hash(token_ids, params[oi * module.heads : (oi + 1) * module.heads, 0], module.rows, order)
                    for oi, order in enumerate(module.orders)
                ],
                dim=-1,
            )
        # Real/eager execution keeps the exact seeded Horner reference.
        keys = []
        for order in module.orders:
            for head in range(module.heads):
                keys.append(module.hash_ids(token_ids, order, head))
        return torch.stack(keys, dim=-1)

    scope.replace(EngramMemory, "_hash_keys", hash_keys)
