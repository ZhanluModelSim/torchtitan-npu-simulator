# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Closed-document Omni fast weights as a single-head chunked delta rule."""

import torch

from torchtitan_simulator.capture.tensor_semantics import (
    OperatorTensorSemantics,
    TensorMeaning,
    register_tensor_semantics,
)


@torch.library.custom_op("virt::omni_fast_weights", mutates_args=())
def omni_fast_weights(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise RuntimeError("Omni fast weights fusion is available only for Meta simulation")


@omni_fast_weights.register_fake
def _forward_meta(q, k, v, g, beta, chunk_size, output_final_state, use_qk_l2norm_in_kernel):
    if not output_final_state or use_qk_l2norm_in_kernel:
        raise ValueError("Omni emits a final state and normalizes only K before the recurrence")
    batch, _, heads, dim = q.shape
    return torch.empty_like(v), q.new_empty((batch, heads, dim, v.shape[-1]))


@torch.library.custom_op("virt::omni_fast_weights_backward", mutates_args=())
def omni_fast_weights_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    dy: torch.Tensor,
    chunk_size: int,
) -> list[torch.Tensor]:
    raise RuntimeError("Omni fast weights backward is available only for Meta simulation")


@omni_fast_weights_backward.register_fake
def _backward_meta(q, k, v, g, beta, dy, chunk_size):
    return [torch.empty_like(t) for t in (q, k, v, g, beta)]


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:5])
    ctx.chunk_size = inputs[5]
    ctx.set_materialize_grads(False)


def _backward(ctx, dy, dstate):
    # DSA consumes this layer once per document. Its cache never feeds the loss.
    if dstate is not None:
        raise RuntimeError("Omni fast weights fusion requires a terminal cache state")
    grads = omni_fast_weights_backward(*ctx.saved_tensors, dy, ctx.chunk_size)
    return (*grads, None, None, None)


omni_fast_weights.register_autograd(_backward, setup_context=_setup)

_INPUTS = (
    ("q", TensorMeaning("query", ("batch", "sequence", "head", "key_head_dim"))),
    ("k", TensorMeaning("key", ("batch", "sequence", "head", "key_head_dim"))),
    ("v", TensorMeaning("value", ("batch", "sequence", "head", "value_head_dim"))),
    ("g", TensorMeaning("decay_gate", ("batch", "sequence", "head"))),
    ("beta", TensorMeaning("update_gate", ("batch", "sequence", "head"))),
)
_OUTPUT = TensorMeaning("attention_output", ("batch", "sequence", "head", "value_head_dim"))
_STATE = TensorMeaning("final_state", ("batch", "head", "key_head_dim", "value_head_dim"))
register_tensor_semantics(str(omni_fast_weights._opoverload), OperatorTensorSemantics(_INPUTS, (_OUTPUT, _STATE)))
register_tensor_semantics(
    str(omni_fast_weights_backward._opoverload),
    OperatorTensorSemantics(
        (*_INPUTS, ("dy", TensorMeaning("output_gradient", _OUTPUT.axes))),
        tuple(TensorMeaning(f"{meaning.role}_gradient", meaning.axes) for _, meaning in _INPUTS),
    ),
)


def install_fast_weights(scope):
    from torchtitan_npu.models.omni100t.layers import MemoryLayer

    original = MemoryLayer._fast_weight_recurrence

    def recurrence(self, q, k, v, beta, st, write):
        chunk = self.cfg.fw_chunk
        if not q.is_meta or not write or st or not q.shape[1] or q.shape[1] % chunk:
            return original(self, q, k, v, beta, st, write)

        # A single full-width head, unit query scale and exp(g)=1 (no decay).
        y, state = omni_fast_weights(
            q.unsqueeze(2), k.unsqueeze(2), v.unsqueeze(2), torch.zeros_like(beta), beta, chunk, True, False
        )
        # GDR stores K x V, Omni stores V x K. Full chunks have no pending rows.
        st.update(S=state.squeeze(1).transpose(1, 2), pk=k[:, :0], pu=v[:, :0])
        return y.squeeze(2)

    scope.replace(MemoryLayer, "_fast_weight_recurrence", recurrence)
