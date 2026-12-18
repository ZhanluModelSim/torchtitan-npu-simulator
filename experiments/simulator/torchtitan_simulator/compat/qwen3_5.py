# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dispatcher-visible Meta contracts for Qwen3.5's NPU GDN kernel and text inputs.

The production Qwen3.5 path binds the Triton-Ascend GatedDeltaRule kernel
(``torchtitan_npu.ops.triton.gdn``); Triton cannot execute on Meta, so the
simulator exposes the same fusion boundary as a virtual custom op with a fake
Meta kernel and an explicit backward op, mirroring the Kimi fused-boundary fusions.
Real-device calls fail explicitly.

The upstream model owns its input path through ``get_attention_masks`` and the
transitional runner contract expects ``build_attention_masks``; the adapter
below supplies text-only synthetic inputs (no vision tower in the graph).
"""

from functools import partial

import torch

from torchtitan_simulator.capture.dispatch_capture import host_only_work, record_host_boundary
from torchtitan_simulator.capture.tensor_semantics import (
    OperatorTensorSemantics,
    TensorMeaning,
    register_tensor_semantics,
)

_TEXT_SPECIAL_TOKENS = {"image_id": -1, "video_id": -1}


def _build_sequence_metadata_meta(varlen, mesh, batch, length, *, original):
    """Run the native reset AG while replacing only Meta-unreadable data reads."""
    from torch.distributed.tensor import DTensor, Replicate, Shard
    from torchtitan_npu.override.qwen3_5.parallelize import (
        QwenCPMetadata,
    )

    expected = getattr(varlen, "_sim_qwen_cp_offsets", None)
    if expected is None or varlen.cu_seq_q.device.type != "meta":
        return original(varlen, mesh, batch, length)
    expected = tuple(int(value) for value in expected)
    if not expected or expected[0] != 0 or any(
        right <= left for left, right in zip(expected, expected[1:])
    ):
        raise ValueError("Qwen CP expected offsets must start at zero and strictly increase")
    if expected[-1] != batch * length * mesh.size():
        raise ValueError("Qwen CP expected offsets must cover the gathered global sequence")
    q_host = getattr(varlen.cu_seq_q, "_sim_host_attention_values", None)
    k_host = getattr(varlen.cu_seq_k, "_sim_host_attention_values", None)
    if q_host is None or k_host is None:
        raise ValueError("Qwen CP metadata lost its host document offsets")

    # Production selects document starts from per-rank q/k length equality.
    # Replace the boolean advanced indexing (which would trigger Meta nonzero)
    # with the equivalent integer index_put, keeping the native AG below.
    reset = torch.zeros(batch * length, dtype=torch.bool, device=varlen.cu_seq_q.device)
    q_diff = [right - left for left, right in zip(q_host, q_host[1:])]
    k_diff = [right - left for left, right in zip(k_host, k_host[1:])]
    selected = [start for start, q, k in zip(q_host[:-1], q_diff, k_diff) if q == k]
    with host_only_work():
        selected_tensor = torch.tensor(selected, dtype=torch.int64, device="meta")
    record_host_boundary((varlen.cu_seq_q, varlen.cu_seq_k), selected_tensor)
    reset[selected_tensor] = True

    # This is the production Shard(1) -> Replicate operation: functional AG and
    # its wait are captured natively, including dtype/shape and CP group facts.
    reset = DTensor.from_local(reset.view(batch, length), mesh, (Shard(1),), run_check=False)
    reset = reset.redistribute(placements=(Replicate(),)).to_local()

    # expected = [0, doc starts..., total]; production then filters nonzero.
    with host_only_work():
        starts = torch.tensor(expected[1:-1], dtype=torch.int64, device="meta")
    record_host_boundary((reset,), starts)
    cu = torch.cat((starts.new_zeros(1), starts, starts.new_tensor([reset.numel()])))
    cu = cu.to(torch.int64)
    cu_cpu = torch.tensor(expected, dtype=torch.int64)
    actual_seq_qlen = cu_cpu[1:]
    return QwenCPMetadata(cu, cu_cpu, actual_seq_qlen, actual_seq_qlen.tolist())

# Axis names mirror the production kernel boundaries: the Triton-Ascend GDN
# contracts (batch, sequence, head, dim) per torchtitan_npu.ops.triton.gdn,
# while flex attention keeps the upstream (batch, head, seq, dim) layout. The
# optional state reset mask is absent on the fixed-length text capture path.
_GDN_INPUTS = (
    ("xq_BLNK", TensorMeaning("query", ("batch", "sequence", "head", "key_head_dim"))),
    ("xk_BLNK", TensorMeaning("key", ("batch", "sequence", "head", "key_head_dim"))),
    ("xv_BLNV", TensorMeaning("value", ("batch", "sequence", "head", "value_head_dim"))),
    ("g_BLN", TensorMeaning("decay_gate", ("batch", "sequence", "head"))),
    ("beta_BLN", TensorMeaning("update_gate", ("batch", "sequence", "head"))),
    ("reset", TensorMeaning("state_reset_mask", ("batch", "sequence"), optional=True)),
)
_GDN_OUTPUT = TensorMeaning("attention_output", ("batch", "sequence", "head", "value_head_dim"))
_FLEX_INPUTS = (
    ("q_BNLH", TensorMeaning("query", ("batch", "head", "q_len", "head_dim"))),
    ("k_BNLH", TensorMeaning("key", ("batch", "head", "kv_len", "head_dim"))),
    ("v_BNLH", TensorMeaning("value", ("batch", "head", "kv_len", "head_dim"))),
    # The causal BlockMask payload enters the fusion boundary as dependency
    # inputs with declared semantics, so the recorded node keeps the block
    # structure (counts and indices per query block, full-block documentary
    # counts included) instead of dropping it.
    ("kv_num_blocks", TensorMeaning("key_block_count_mask", ("batch", "head", "query_block"), optional=True)),
    (
        "kv_indices",
        TensorMeaning("key_block_index_mask", ("batch", "head", "query_block", "selected_key_block"), optional=True),
    ),
    ("q_num_blocks", TensorMeaning("query_block_count_mask", ("batch", "head", "query_block"), optional=True)),
    (
        "q_indices",
        TensorMeaning("query_block_index_mask", ("batch", "head", "query_block", "selected_key_block"), optional=True),
    ),
    (
        "full_kv_num_blocks",
        TensorMeaning("full_key_block_count_mask", ("batch", "head", "query_block"), optional=True),
    ),
    (
        "full_kv_indices",
        TensorMeaning(
            "full_key_block_index_mask", ("batch", "head", "query_block", "selected_key_block"), optional=True
        ),
    ),
    (
        "full_q_num_blocks",
        TensorMeaning("full_query_block_count_mask", ("batch", "head", "query_block"), optional=True),
    ),
    (
        "full_q_indices",
        TensorMeaning(
            "full_query_block_index_mask", ("batch", "head", "query_block", "selected_key_block"), optional=True
        ),
    ),
)
_FLEX_OUTPUT = TensorMeaning("attention_output", ("batch", "head", "q_len", "head_dim"))

# BlockMask tensor fields captured by the flex fusion boundary. Every other
# tensor field (varlen seq_lengths, dq_* gradient layouts) is rejected
# explicitly instead of being silently dropped.
_FLEX_BLOCKMASK_FIELDS = (
    "kv_num_blocks",
    "kv_indices",
    "q_num_blocks",
    "q_indices",
    "full_kv_num_blocks",
    "full_kv_indices",
    "full_q_num_blocks",
    "full_q_indices",
)


def _register_fusion_semantics(
    forward: torch.library.CustomOpDef,
    backward: torch.library.CustomOpDef,
    inputs: tuple[tuple[str, TensorMeaning], ...],
    output: TensorMeaning,
    backward_inputs: tuple[tuple[str, TensorMeaning], ...],
    dy_name: str,
    differentiable_roles: tuple[str, ...],
) -> None:
    """Declare roles for one forward/backward op pair.

    ``differentiable_roles`` lists the forward argument names that receive a
    gradient at this boundary; non-differentiable optional inputs (the GDN
    state reset mask) keep their declared input meaning without a gradient
    output.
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
    register_tensor_semantics(
        str(backward._opoverload),
        OperatorTensorSemantics((*backward_inputs, (dy_name, output_gradient)), backward_output_meanings),
    )


@torch.library.custom_op("virt::gated_delta_rule", mutates_args=())
def gated_delta_rule(
    xq_BLNK: torch.Tensor,
    xk_BLNK: torch.Tensor,
    xv_BLNV: torch.Tensor,
    g_BLN: torch.Tensor,
    beta_BLN: torch.Tensor,
    reset: torch.Tensor | None,
) -> torch.Tensor:
    """Virtual boundary of the Triton-Ascend chunked GatedDeltaRule kernel."""
    raise RuntimeError("the virtual GDN boundary is available only for Meta simulation")


@gated_delta_rule.register_fake
def _gdn_meta(xq_BLNK, xk_BLNK, xv_BLNV, g_BLN, beta_BLN, reset):
    return torch.empty_like(xv_BLNV)


@torch.library.custom_op("virt::gated_delta_rule_grad", mutates_args=())
def gated_delta_rule_grad(
    xq_BLNK: torch.Tensor,
    xk_BLNK: torch.Tensor,
    xv_BLNV: torch.Tensor,
    g_BLN: torch.Tensor,
    beta_BLN: torch.Tensor,
    reset: torch.Tensor | None,
    dy_BLNV: torch.Tensor,
) -> list[torch.Tensor]:
    """Virtual backward of the Triton-Ascend chunked GatedDeltaRule kernel."""
    raise RuntimeError("the virtual GDN backward boundary is available only for Meta simulation")


@gated_delta_rule_grad.register_fake
def _gdn_grad_meta(xq_BLNK, xk_BLNK, xv_BLNV, g_BLN, beta_BLN, reset, dy_BLNV):
    return [torch.empty_like(t) for t in (xq_BLNK, xk_BLNK, xv_BLNV, g_BLN, beta_BLN)]


def _gdn_setup(ctx, inputs, output):
    # reset may be None (fixed-length capture); save_for_backward keeps it.
    ctx.save_for_backward(*inputs)
    ctx.has_reset = inputs[5] is not None


def _gdn_backward(ctx, dy):
    xq, xk, xv, g, beta, reset = ctx.saved_tensors
    grads = gated_delta_rule_grad(xq, xk, xv, g, beta, reset, dy)
    return (*grads, None)


gated_delta_rule.register_autograd(_gdn_backward, setup_context=_gdn_setup)


@torch.library.custom_op("virt::flex_attention", mutates_args=())
def flex_attention(
    q_BNLH: torch.Tensor,
    k_BNLH: torch.Tensor,
    v_BNLH: torch.Tensor,
    scale: float,
    enable_gqa: bool,
    kv_num_blocks: torch.Tensor | None,
    kv_indices: torch.Tensor | None,
    q_num_blocks: torch.Tensor | None,
    q_indices: torch.Tensor | None,
    full_kv_num_blocks: torch.Tensor | None,
    full_kv_indices: torch.Tensor | None,
    full_q_num_blocks: torch.Tensor | None,
    full_q_indices: torch.Tensor | None,
) -> torch.Tensor:
    """Virtual boundary of one compiled FlexAttention computation.

    The query/key/value tensors, the two scalar hyperparameters and the causal
    BlockMask payload (block counts and indices, full-block documentary counts
    included) are recorded; kernel options do not change the operator stream.
    """
    raise RuntimeError("the virtual flex attention boundary is available only for Meta simulation")


@flex_attention.register_fake
def _flex_meta(
    q_BNLH,
    k_BNLH,
    v_BNLH,
    scale,
    enable_gqa,
    kv_num_blocks,
    kv_indices,
    q_num_blocks,
    q_indices,
    full_kv_num_blocks,
    full_kv_indices,
    full_q_num_blocks,
    full_q_indices,
):
    return torch.empty_like(q_BNLH)


@torch.library.custom_op("virt::flex_attention_grad", mutates_args=())
def flex_attention_grad(
    q_BNLH: torch.Tensor,
    k_BNLH: torch.Tensor,
    v_BNLH: torch.Tensor,
    scale: float,
    enable_gqa: bool,
    kv_num_blocks: torch.Tensor | None,
    kv_indices: torch.Tensor | None,
    q_num_blocks: torch.Tensor | None,
    q_indices: torch.Tensor | None,
    full_kv_num_blocks: torch.Tensor | None,
    full_kv_indices: torch.Tensor | None,
    full_q_num_blocks: torch.Tensor | None,
    full_q_indices: torch.Tensor | None,
    dy_BNLH: torch.Tensor,
) -> list[torch.Tensor]:
    """Virtual backward of one compiled FlexAttention computation."""
    raise RuntimeError("the virtual flex attention backward boundary is available only for Meta simulation")


@flex_attention_grad.register_fake
def _flex_grad_meta(
    q_BNLH,
    k_BNLH,
    v_BNLH,
    scale,
    enable_gqa,
    kv_num_blocks,
    kv_indices,
    q_num_blocks,
    q_indices,
    full_kv_num_blocks,
    full_kv_indices,
    full_q_num_blocks,
    full_q_indices,
    dy_BNLH,
):
    return [torch.empty_like(t) for t in (q_BNLH, k_BNLH, v_BNLH)]


def _flex_setup(ctx, inputs, output):
    # The bridge passes scale/enable_gqa and the block-mask payload
    # positionally, so they land in inputs.
    ctx.save_for_backward(inputs[0], inputs[1], inputs[2], *inputs[5:])
    ctx.scale = inputs[3]
    ctx.enable_gqa = inputs[4]


def _flex_backward(ctx, dy):
    q, k, v, *mask_payload = ctx.saved_tensors
    dq, dk, dv = flex_attention_grad(q, k, v, ctx.scale, ctx.enable_gqa, *mask_payload, dy)
    # scale/enable_gqa and the integer mask payload are non-differentiable.
    return dq, dk, dv, None, None, *(None for _ in mask_payload)


flex_attention.register_autograd(_flex_backward, setup_context=_flex_setup)


_register_fusion_semantics(
    gated_delta_rule,
    gated_delta_rule_grad,
    _GDN_INPUTS,
    _GDN_OUTPUT,
    _GDN_INPUTS,
    "dy_BLNV",
    ("xq_BLNK", "xk_BLNK", "xv_BLNV", "g_BLN", "beta_BLN"),
)
_register_fusion_semantics(
    flex_attention,
    flex_attention_grad,
    _FLEX_INPUTS,
    _FLEX_OUTPUT,
    _FLEX_INPUTS,
    "dy_BNLH",
    ("q_BNLH", "k_BNLH", "v_BNLH"),
)


def _blockmask_payload(block_mask):
    """Lift the captured BlockMask fields into the fusion boundary.

    The block-structure tensors (counts and indices, full-block documentary
    counts included) become explicit dependency inputs; every other BlockMask
    tensor field (varlen ``seq_lengths``, ``dq_*`` gradient layouts) is
    rejected instead of being silently dropped from the captured graph.
    """
    from torchtitan_simulator.metadata import _BLOCKMASK_TENSOR_FIELDS

    payload = []
    for name in _FLEX_BLOCKMASK_FIELDS:
        value = getattr(block_mask, name, None)
        if value is not None and not isinstance(value, torch.Tensor):
            raise NotImplementedError(f"Qwen3.5 flex fusion received non-tensor BlockMask field {name!r}")
        payload.append(value)
    for name in _BLOCKMASK_TENSOR_FIELDS:
        if name in _FLEX_BLOCKMASK_FIELDS:
            continue
        if isinstance(getattr(block_mask, name, None), torch.Tensor):
            raise NotImplementedError(f"Qwen3.5 simulator flex fusion does not capture the BlockMask field {name!r}")
    return tuple(payload)


def _flex_bridge(q_BNLH, k_BNLH, v_BNLH, **kwargs):
    from torchtitan_npu.extensions.torchtitan.eager_flex import _make_aux_output, _requests_auxiliary_outputs

    if kwargs["score_mod"] is not None:
        raise NotImplementedError(
            "Qwen3.5 simulator flex fusion captures mask_mod BlockMask structures only; "
            "score_mod programs are outside the declared boundary"
        )
    if _requests_auxiliary_outputs(kwargs["return_aux"]):
        raise NotImplementedError("Qwen3.5 simulator flex fusion does not capture FlexAttention auxiliary outputs")
    block_mask = kwargs["block_mask"]
    if getattr(block_mask, "_sim_single_document_causal", False):
        from torchtitan_simulator.compat.attention import causal_fusion_attention_v3

        out = causal_fusion_attention_v3(q_BNLH, k_BNLH, v_BNLH, kwargs["scale"])
        return out, _make_aux_output()
    mask_payload = (None,) * len(_FLEX_BLOCKMASK_FIELDS)
    if block_mask is not None:
        mask_payload = _blockmask_payload(block_mask)
    # out_transform is None on the Qwen3.5 capture path, so the aux payload
    # is never consumed; return the empty aux to keep the (out, aux) contract.
    out = flex_attention(
        q_BNLH,
        k_BNLH,
        v_BNLH,
        kwargs["scale"],
        kwargs["enable_gqa"],
        *mask_payload,
    )
    return out, _make_aux_output()


def _gdn_bridge(xq_BLNK, xk_BLNK, xv_BLNV, g_BLN, beta_BLN, *, reset=None):
    return gated_delta_rule(xq_BLNK, xk_BLNK, xv_BLNV, g_BLN, beta_BLN, reset)


class _QwenCPAttentionMetaAutograd(torch.autograd.Function):
    """Preserve the selected native TND operator and its matching backward."""

    @staticmethod
    def forward(
        ctx,
        query,
        key,
        value,
        atten_mask,
        host_actual_seq,
        head_num,
        scale,
        pre_tockens,
        next_tockens,
        forward_op,
        backward_op,
    ):
        if not isinstance(host_actual_seq, (list, tuple)) or not host_actual_seq:
            raise ValueError("Qwen CP Meta attention requires host cumulative sequence offsets")
        result = forward_op(
            query=query,
            key=key,
            value=value,
            head_num=head_num,
            input_layout="TND",
            atten_mask=atten_mask,
            scale=scale,
            keep_prob=1.0,
            pre_tockens=pre_tockens,
            next_tockens=next_tockens,
            actual_seq_qlen=host_actual_seq,
            actual_seq_kvlen=host_actual_seq,
            sparse_mode=7,
        )
        output = result[0]
        ctx.save_for_backward(query, key, value, atten_mask, result[1], result[2], output)
        ctx.actual_seq = tuple(host_actual_seq)
        ctx.head_num = head_num
        ctx.scale = scale
        ctx.pre_tockens = pre_tockens
        ctx.next_tockens = next_tockens
        ctx.backward_op = backward_op
        return output

    @staticmethod
    def backward(ctx, dy):
        query, key, value, atten_mask, softmax_max, softmax_sum, output = ctx.saved_tensors
        gradients = ctx.backward_op(
            query=query,
            key=key,
            value=value,
            dy=dy.contiguous(),
            head_num=ctx.head_num,
            input_layout="TND",
            atten_mask=atten_mask,
            softmax_max=softmax_max,
            softmax_sum=softmax_sum,
            attention_in=output,
            scale_value=ctx.scale,
            keep_prob=1.0,
            pre_tockens=ctx.pre_tockens,
            next_tockens=ctx.next_tockens,
            actual_seq_qlen=ctx.actual_seq,
            actual_seq_kvlen=ctx.actual_seq,
            sparse_mode=7,
        )
        # Host offsets, scalar options and the native callables do not receive gradients.
        return (*gradients[:3], *((None,) * 8))


def _call_qwen_cp_fusion(fusion_attention, *, backward_op, host_actual_seq, **kwargs):
    if kwargs["query"].device.type != "meta":
        return fusion_attention(**kwargs)
    output = _QwenCPAttentionMetaAutograd.apply(
        kwargs["query"],
        kwargs["key"],
        kwargs["value"],
        kwargs["atten_mask"],
        host_actual_seq,
        kwargs["head_num"],
        kwargs["scale"],
        kwargs["pre_tockens"],
        kwargs["next_tockens"],
        fusion_attention.default,
        backward_op.default,
    )
    return (output,)


def _build_attention_masks(self, tokens, labels, extra_inputs, *, cp_mesh=None, load_balancer_type=None):
    """Text-only synthetic input path for the runner's transitional seam.

    Upstream Qwen35Model owns ``get_attention_masks`` (per-consumer dict for
    the hybrid stack); the fixed-length capture has a single document, so no
    CP sharding or load balancer is involved.
    """
    extra = dict(extra_inputs)
    extra.setdefault("special_tokens", dict(_TEXT_SPECIAL_TOKENS))
    masks = self.get_attention_masks(extra["positions"])
    if cp_mesh is not None:
        if load_balancer_type is not None:
            raise NotImplementedError("Qwen3.5 Meta CP currently requires the contiguous layout")
        from torchtitan.config import ParallelismConfig

        # Preserve the native CPVarlenMetadata and let the forward pre-hook
        # execute the real reset AG on Meta. Expected offsets are derived from
        # the global document layout and attached per consumer key.
        extra["attention_masks"] = masks
        tokens, labels, extra = self._cp_shard(
            tokens,
            labels,
            extra,
            cp_mesh=cp_mesh,
            parallelism=ParallelismConfig(
                context_parallel_degree=cp_mesh.size(),
                context_parallel_load_balancer=load_balancer_type,
            ),
        )
        for key, metadata in extra["attention_masks"].items():
            if metadata is not None:
                global_cu = masks[key].cu_seq_q
                expected = tuple(int(value) for value in global_cu.tolist())
                object.__setattr__(metadata, "_sim_qwen_cp_offsets", expected)
        return tokens, labels, extra
    # The synthetic runner supplies arange positions and one document per sample.
    # Mark only the exact Flex masks built by this text capture input adapter.
    from torch.nn.attention.flex_attention import BlockMask

    for mask in masks.values() if isinstance(masks, dict) else (masks,):
        if isinstance(mask, BlockMask):
            mask._sim_single_document_causal = True
    extra["attention_masks"] = masks
    return tokens, labels, extra


def install_qwen3_5_meta_support(scope):
    """Replace the Triton GDN and compiled-flex dispatches, bind the input adapter."""
    from torchtitan.models.common.attention import FlexAttention
    from torchtitan.models.qwen3_5.model import Qwen35Model

    import spmd_types
    from torch_npu.op_plugin.meta import _meta_registrations as native_meta

    from torchtitan_npu.override.qwen3_5 import gated_delta as gdn_owner
    from torchtitan_npu.override.qwen3_5 import parallelize as qwen_parallel
    from torchtitan_npu.override.qwen3_5 import varlen_attention as qwen_cp

    spmd_types.register_local_autograd_function(_QwenCPAttentionMetaAutograd)
    scope.replace(gdn_owner, "run_gdn", _gdn_bridge)
    scope.replace(FlexAttention, "compiled_flex_attn", _flex_bridge)
    scope.replace(Qwen35Model, "build_attention_masks", _build_attention_masks)
    # The native Meta forward is correct; its compile-only warning otherwise
    # probes the physical SoC even in a device-less Meta process.
    scope.replace(native_meta, "_warn_npu_fusion_attention_compile_once", lambda: None)
    scope.replace(qwen_cp, "_call_fusion_attention", _call_qwen_cp_fusion)
    scope.replace(
        qwen_parallel,
        "build_sequence_metadata",
        partial(_build_sequence_metadata_meta, original=qwen_parallel.build_sequence_metadata),
    )


__all__ = [
    "flex_attention",
    "flex_attention_grad",
    "gated_delta_rule",
    "gated_delta_rule_grad",
    "install_qwen3_5_meta_support",
]
