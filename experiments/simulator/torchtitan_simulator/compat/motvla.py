# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Give data-dependent MotVLA selection operators a shape on Meta."""

import math
from contextvars import ContextVar

import torch
from torch import Tensor

from torchtitan_simulator.capture.tensor_semantics import (
    OperatorTensorSemantics,
    TensorMeaning,
    register_tensor_semantics,
)


@torch.library.custom_op("routing::bincount_with_size", mutates_args=())
def _bincount_with_size(indices: Tensor, size: int) -> Tensor:
    return indices.bincount(minlength=size)


@_bincount_with_size.register_fake
def _bincount_with_size_fake(indices, size):
    return indices.new_empty((size,), dtype=torch.int64)


def install_motvla_meta_routing(scope, *, image_tokens, prefix_tokens):
    from torchtitan_npu.models.motvla.model import MoE

    native_select = MoE._select_expert
    native_count = MoE._count_selected
    native_valid_rows = MoE._valid_rows
    from torchtitan_simulator.capture.collective_facts import op_attribute_scope

    def nonzero_static(*args, **kwargs):
        with op_attribute_scope(
            {}, raw_name="aten.nonzero_static.default", reported_raw_name="aten.nonzero.default"
        ):
            return torch.nonzero_static(*args, **kwargs)

    def valid_rows(module, valid):
        if valid.device.type != "meta":
            return native_valid_rows(module, valid)
        return nonzero_static(valid.flatten(), size=valid.numel() - 7).flatten()

    def select(module, ids, valid, expert):
        if ids.device.type != "meta":
            return native_select(module, ids, valid, expert)
        valid_tokens = valid.numel() - 7
        quotient, remainder = divmod(valid_tokens * module.c.topk, module.c.experts)
        mask = (ids == expert) & valid.flatten()[:, None]
        return nonzero_static(mask, size=quotient + (expert < remainder)).unbind(1)

    def count(module, ids, take, *, is_image):
        if ids.device.type != "meta":
            return native_count(module, ids, take, is_image=is_image)
        # The input adapter supplies all visual tokens and seven text pads.
        visual_count = take.numel() // prefix_tokens * image_tokens
        num_tokens = visual_count if is_image else take.numel() - visual_count - 7
        selected_rows = nonzero_static(take, size=num_tokens).flatten()
        return _bincount_with_size(ids[selected_rows].flatten(), module.c.experts).float()

    scope.replace(MoE, "_valid_rows", valid_rows)
    scope.replace(MoE, "_select_expert", select)
    scope.replace(MoE, "_count_selected", count)


def install_motvla_grouped_offsets(scope):
    """Retain the per-expert counts proved by the simulator's balanced routes."""
    from torchtitan_npu.models.motvla.experts import GroupedExperts, GroupedRouting
    from torchtitan_simulator.capture.grouped_matmul import retain_group_sizes

    group_sizes: ContextVar[tuple[int, ...] | None] = ContextVar("motvla_group_sizes", default=None)
    native_route = GroupedRouting.forward
    native_offsets = GroupedExperts.group_offsets

    def route(module, flat, shared, valid_rows, weights, ids):
        if not flat.is_meta:
            return native_route(module, flat, shared, valid_rows, weights, ids)
        dispatcher = module.token_dispatcher
        mesh = getattr(dispatcher, "ep_mesh", None)
        ep_size, ep_rank = (mesh.size(), mesh.get_local_rank()) if mesh is not None else (1, 0)
        experts = dispatcher.num_experts
        if experts % ep_size:
            raise ValueError("MotVLA grouped offsets require complete expert partitions")
        quotient, remainder = divmod(valid_rows.shape[0] * dispatcher.top_k, experts)
        local_experts = experts // ep_size
        start = ep_rank * local_experts
        sizes = tuple(ep_size * (quotient + int(idx < remainder)) for idx in range(start, start + local_experts))
        token = group_sizes.set(sizes)
        try:
            return native_route(module, flat, shared, valid_rows, weights, ids)
        finally:
            group_sizes.reset(token)

    def offsets(module, counts):
        result = native_offsets(module, counts)
        sizes = group_sizes.get()
        if sizes is not None:
            retain_group_sizes(result, sizes)
        return result

    scope.replace(GroupedRouting, "forward", route)
    scope.replace(GroupedExperts, "group_offsets", offsets)


@torch.library.custom_op("fused::rms_norm", mutates_args=())
def _fused_rms_norm(x: Tensor, weight: Tensor, epsilon: float) -> tuple[Tensor, Tensor]:
    value = x.float()
    inverse = torch.rsqrt(value.square().mean(-1, keepdim=True) + epsilon)
    output = (value * inverse * weight.float()).to(x.dtype)
    return output, inverse.contiguous()


@_fused_rms_norm.register_fake
def _fused_rms_norm_fake(x, weight, epsilon):
    return x.new_empty(x.shape), x.new_empty((*x.shape[:-1], 1), dtype=torch.float32)


@torch.library.custom_op("fused::rms_norm_grad", mutates_args=())
def _fused_rms_norm_grad(dy: Tensor, x: Tensor, weight: Tensor, rstd: Tensor) -> list[Tensor]:
    xhat = x.float() * rstd
    dxhat = dy.float() * weight.float()
    dgamma = (dy.float() * xhat).sum(tuple(range(xhat.ndim - 1)))
    dx = rstd * (dxhat - (dxhat * xhat).mean(-1, keepdim=True) * xhat)
    return [dx.to(x.dtype), dgamma]


@_fused_rms_norm_grad.register_fake
def _fused_rms_norm_grad_fake(dy, x, weight, rstd):
    return [x.new_empty(x.shape), weight.new_empty(weight.shape, dtype=torch.float32)]


def _rms_norm_setup_context(ctx, inputs, output):
    x, weight, epsilon = inputs
    _y, rstd = output
    ctx.save_for_backward(x, weight, rstd)
    ctx.epsilon = epsilon


def _rms_norm_backward(ctx, dy, drstd):
    x, weight, rstd = ctx.saved_tensors
    from torchtitan_simulator.capture.collective_facts import op_attribute_scope

    with op_attribute_scope(
        {},
        raw_name="fused.rms_norm_grad.default",
        reported_raw_name="npu.npu_rms_norm_backward.default",
    ):
        dx, dweight = torch.ops.fused.rms_norm_grad.default(dy, x, weight, rstd)
    return dx, dweight, None


def _gqa_sink_attention_math(q, k, v, allowed, sink, query_chunk):
    """The reference grouped_attention math, kept verbatim as the fused kernel."""
    b, n, h, d = q.shape
    kh = k.shape[2]
    groups = h // kh
    result = []
    for start in range(0, n, query_chunk):
        end = min(n, start + query_chunk)
        qq = q[:, start:end].float().reshape(b, end - start, kh, groups, d)
        score = torch.einsum("bqhgd,bkhd->bqhgk", qq, k.float()) / math.sqrt(d)
        score = score.masked_fill(~allowed[:, start:end, None, None, :], -torch.inf)
        extra = sink.float().view(1, 1, kh, groups, 1).expand(b, end - start, -1, -1, -1)
        prob = torch.cat((score, extra), -1).softmax(-1)[..., :-1]
        y = torch.einsum("bqhgk,bkhd->bqhgd", prob, v.float())
        result.append(y.reshape(b, end - start, h, d).to(q.dtype))
    return torch.cat(result, 1)


@torch.library.custom_op("fused::gqa_sink_attention", mutates_args=())
def _gqa_sink_attention(
    q: Tensor, k: Tensor, v: Tensor, allowed: Tensor, sink: Tensor, query_chunk: int
) -> Tensor:
    return _gqa_sink_attention_math(q, k, v, allowed, sink, query_chunk)


@_gqa_sink_attention.register_fake
def _gqa_sink_attention_fake(q, k, v, allowed, sink, query_chunk):
    return q.new_empty(q.shape)


@torch.library.custom_op("fused::gqa_sink_attention_grad", mutates_args=())
def _gqa_sink_attention_grad(
    q: Tensor, k: Tensor, v: Tensor, allowed: Tensor, sink: Tensor, dy: Tensor, query_chunk: int
) -> list[Tensor]:
    """Analytic gradient of the sink-GQA math; verified against autograd in tests."""
    b, n, h, d = q.shape
    kh = k.shape[2]
    groups = h // kh
    scale = 1.0 / math.sqrt(d)
    dq = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    dk = torch.zeros(k.shape, dtype=torch.float32, device=k.device)
    dv = torch.zeros(v.shape, dtype=torch.float32, device=v.device)
    dsink = torch.zeros((kh, groups), dtype=torch.float32, device=sink.device)
    for start in range(0, n, query_chunk):
        end = min(n, start + query_chunk)
        qq = q[:, start:end].float().reshape(b, end - start, kh, groups, d)
        dy_chunk = dy[:, start:end].float().reshape(b, end - start, kh, groups, d)
        kf, vf = k.float(), v.float()
        score = torch.einsum("bqhgd,bkhd->bqhgk", qq, kf) * scale
        score = score.masked_fill(~allowed[:, start:end, None, None, :], -torch.inf)
        extra = sink.float().view(1, 1, kh, groups, 1).expand(b, end - start, -1, -1, -1)
        prob = torch.cat((score, extra), -1).softmax(-1)
        p_vis, p_sink = prob[..., :-1], prob[..., -1:]
        g = torch.einsum("bqhgd,bkhd->bqhgk", dy_chunk, vf)
        gsum = (p_vis * g).sum(-1, keepdim=True)
        ds = p_vis * (g - gsum)
        dv += torch.einsum("bqhgk,bqhgd->bkhd", p_vis, dy_chunk)
        dq[:, start:end] = (
            torch.einsum("bqhgk,bkhd->bqhgd", ds, kf).reshape(b, end - start, h, d) * scale
        )
        dk += torch.einsum("bqhgk,bqhgd->bkhd", ds, qq) * scale
        dsink += (-p_sink * gsum).squeeze(-1).sum((0, 1))
    return [dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dsink.reshape(h).to(sink.dtype)]


@_gqa_sink_attention_grad.register_fake
def _gqa_sink_attention_grad_fake(q, k, v, allowed, sink, dy, query_chunk):
    return [q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape), sink.new_empty(sink.shape)]


def _gqa_setup_context(ctx, inputs, output):
    q, k, v, allowed, sink, query_chunk = inputs
    ctx.save_for_backward(q, k, v, allowed, sink)
    ctx.query_chunk = query_chunk


def _gqa_backward(ctx, dy):
    q, k, v, allowed, sink = ctx.saved_tensors
    from torchtitan_simulator.capture.collective_facts import op_attribute_scope

    facts = {
        "batch": int(q.shape[0]),
        "seq_q": int(q.shape[1]),
        "seq_kv": int(k.shape[1]),
        "head_num_q": int(q.shape[2]),
        "head_num_kv": int(k.shape[2]),
        "head_dim_qk": int(q.shape[3]),
        "head_dim_v": int(v.shape[3]),
        "mask_type": "dense",
        "extra_softmax_slots": 1,
    }
    with op_attribute_scope(
        facts, raw_name="fused.gqa_sink_attention_grad.default"
    ):
        dq, dk, dv, dsink = torch.ops.fused.gqa_sink_attention_grad.default(
            q, k, v, allowed, sink, dy, ctx.query_chunk
        )
    return dq, dk, dv, None, dsink, None


_fused_rms_norm.register_autograd(_rms_norm_backward, setup_context=_rms_norm_setup_context)
_gqa_sink_attention.register_autograd(_gqa_backward, setup_context=_gqa_setup_context)

_RMS_INPUTS = (
    ("x", TensorMeaning("activation", ("feature",), unknown_leading_axes=True)),
    ("weight", TensorMeaning("rms_weight", ("feature",))),
)
_RMS_OUTPUTS = (
    TensorMeaning("normalized_output", ("feature",), unknown_leading_axes=True),
    TensorMeaning("inverse_rms", ("feature",), unknown_leading_axes=True),
)
_GQA_INPUTS = (
    ("q", TensorMeaning("query", ("batch", "query_length", "head", "head_dim"))),
    ("k", TensorMeaning("key", ("batch", "key_length", "kv_head", "head_dim"))),
    ("v", TensorMeaning("value", ("batch", "key_length", "kv_head", "head_dim"))),
    ("allowed", TensorMeaning("visibility_mask", ("batch", "query_length", "key_length"))),
    ("sink", TensorMeaning("attention_sink", ("head",))),
)
_GQA_OUTPUT = TensorMeaning("attention_output", ("batch", "query_length", "head", "head_dim"))

# Every backward takes the forward tensor inputs plus dy and returns one
# gradient per forward tensor input, mirroring the kimi_sim fusion contract.
# The rms backward keeps the native npu_rms_norm_backward operand order
# (dy first) that the performance adaptor parses positionally; semantics
# bind by name, so the schema order is free.
_RMS_GRAD_INPUTS = (
    (
        "dy",
        TensorMeaning(
            "normalized_output_gradient", _RMS_OUTPUTS[0].axes, _RMS_OUTPUTS[0].unknown_leading_axes
        ),
    ),
    _RMS_INPUTS[0],
    _RMS_INPUTS[1],
    ("rstd", _RMS_OUTPUTS[1]),
)
_GQA_GRAD_INPUTS = (
    *_GQA_INPUTS,
    ("dy", TensorMeaning("attention_output_gradient", _GQA_OUTPUT.axes, _GQA_OUTPUT.unknown_leading_axes)),
)


def _gradient_meanings(inputs):
    return tuple(
        TensorMeaning(f"{meaning.role}_gradient", meaning.axes, meaning.unknown_leading_axes)
        for _, meaning in inputs
    )


register_tensor_semantics(
    str(_fused_rms_norm._opoverload), OperatorTensorSemantics(_RMS_INPUTS, _RMS_OUTPUTS)
)
register_tensor_semantics(
    str(_fused_rms_norm_grad._opoverload),
    OperatorTensorSemantics(_RMS_GRAD_INPUTS, _gradient_meanings(_RMS_INPUTS)),
)
register_tensor_semantics(
    str(_gqa_sink_attention._opoverload),
    OperatorTensorSemantics(_GQA_INPUTS, (_GQA_OUTPUT,)),
)
register_tensor_semantics(
    str(_gqa_sink_attention_grad._opoverload),
    OperatorTensorSemantics(
        _GQA_GRAD_INPUTS, _gradient_meanings(_GQA_INPUTS[:3] + _GQA_INPUTS[4:5])
    ),
)


def install_motvla_fusions(scope):
    """Bind the MotVLA RMSNorm and sink-GQA attention seams to fused boundaries."""
    from torch.distributed.tensor import DTensor

    from torchtitan_npu.models.motvla import model as motvla_model

    native_rms_norm = motvla_model.run_rms_norm
    native_attention = motvla_model.run_grouped_attention

    def rms_norm(x, weight, epsilon):
        if x.device.type != "meta":
            return native_rms_norm(x, weight, epsilon)
        local = weight.to_local() if isinstance(weight, DTensor) else weight
        from torchtitan_simulator.capture.collective_facts import op_attribute_scope

        with op_attribute_scope(
            {"epsilon": float(epsilon)},
            raw_name="fused.rms_norm.default",
            reported_raw_name="npu.npu_rms_norm.default",
        ):
            return _fused_rms_norm(x, local, epsilon)[0]

    def attention(q, k, v, allowed, sink, query_chunk):
        if q.device.type != "meta":
            return native_attention(q, k, v, allowed, sink, query_chunk)
        local = sink.to_local() if isinstance(sink, DTensor) else sink
        from torchtitan_simulator.capture.collective_facts import op_attribute_scope

        facts = {
            "batch": int(q.shape[0]),
            "seq_q": int(q.shape[1]),
            "seq_kv": int(k.shape[1]),
            "head_num_q": int(q.shape[2]),
            "head_num_kv": int(k.shape[2]),
            "head_dim_qk": int(q.shape[3]),
            "head_dim_v": int(v.shape[3]),
            # The mask mixes visual prefix visibility with causal text rows.
            # Dense pricing is conservative and avoids pretending the Meta
            # mask contains data that is unavailable during capture.
            "mask_type": "dense",
            "extra_softmax_slots": 1,
        }
        with op_attribute_scope(
            facts, raw_name="fused.gqa_sink_attention.default"
        ):
            return _gqa_sink_attention(q, k, v, allowed, local, query_chunk)

    scope.replace(motvla_model, "run_rms_norm", rms_norm)
    scope.replace(motvla_model, "run_grouped_attention", attention)
