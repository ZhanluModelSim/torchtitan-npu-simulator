# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Capture the shared native TND attention and learned indexer on Meta."""

from contextvars import ContextVar
from functools import wraps
from itertools import pairwise
from types import SimpleNamespace
from warnings import catch_warnings, filterwarnings

import torch

from torchtitan_simulator.capture.dispatch_capture import capture_attention_geometry
from torchtitan_simulator.compat.patches import PatchScope


def _geometry(query_offsets: list[int], key_offsets: list[int], topk: int) -> dict:
    query_lens = tuple(end - start for start, end in pairwise((0, *query_offsets)))
    key_lens = tuple(end - start for start, end in pairwise((0, *key_offsets)))
    if query_lens != key_lens:
        raise ValueError("TND sparse attention capture requires matching query/key documents")
    # Every token selects at most topk keys from its own causal prefix.
    selected = []
    for length in query_lens:
        prefix = min(length, topk)
        selected.append(prefix * (prefix + 1) // 2 + (length - prefix) * prefix)
    return {
        "query_lens": query_lens,
        "kv_lens": key_lens,
        "dense_qk_pairs": sum(length * length for length in query_lens),
        "effective_qk_pairs": sum(selected),
        "selected_pairs_by_request": tuple(selected),
        "pair_count_source": "causal_learned_topk",
    }


class _SparseAttentionMetaAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, kv, indices, scale, query_rope, key_rope, query_offsets, key_offsets, facts, options):
        with capture_attention_geometry("npu.npu_sparse_flash_attention.default", **facts):
            out, maximum, normalizer = torch.ops.npu.npu_sparse_flash_attention(
                query,
                kv,
                kv,
                indices,
                scale,
                actual_seq_lengths_query=query_offsets,
                actual_seq_lengths_kv=key_offsets,
                query_rope=query_rope,
                key_rope=key_rope,
                **options,
            )
        ctx.save_for_backward(
            query, kv, indices, query_rope, key_rope, query_offsets, key_offsets, out, maximum, normalizer
        )
        ctx.scale = scale
        ctx.facts = facts
        ctx.options = options
        ctx.mark_non_differentiable(maximum, normalizer)
        ctx.set_materialize_grads(False)
        return out, maximum, normalizer

    @staticmethod
    def backward(ctx, grad_out, grad_maximum, grad_normalizer):  # pyrefly: ignore [bad-override]
        query, kv, indices, query_rope, key_rope, query_offsets, key_offsets, out, maximum, normalizer = (
            ctx.saved_tensors
        )
        options = ctx.options
        with capture_attention_geometry("npu.npu_sparse_flash_attention_grad.default", **ctx.facts):
            dq, dk, dv, dqr, dkr = torch.ops.npu.npu_sparse_flash_attention_grad(
                query,
                kv,
                kv,
                indices,
                grad_out.contiguous(),
                out,
                maximum,
                normalizer,
                ctx.scale,
                options.get("sparse_block_size", 1),
                query_rope=query_rope,
                key_rope=key_rope,
                actual_seq_qlen=query_offsets,
                actual_seq_kvlen=key_offsets,
                layout=options["layout_query"],
                sparse_mode=options["sparse_mode"],
                attention_mode=options["attention_mode"],
            )
        return dq, dk + dv, None, None, dqr, dkr, None, None, None, None


def _native_attention_has_gradients(op) -> bool:
    with torch.enable_grad():
        query = torch.empty(4, 16, 512, device="meta", dtype=torch.bfloat16, requires_grad=True)
        kv = torch.empty(4, 1, 512, device="meta", dtype=torch.bfloat16, requires_grad=True)
        query_rope = torch.empty(4, 16, 64, device="meta", dtype=torch.bfloat16, requires_grad=True)
        key_rope = torch.empty(4, 1, 64, device="meta", dtype=torch.bfloat16, requires_grad=True)
        indices = torch.empty(4, 1, 2048, device="meta", dtype=torch.int32)
        offsets = torch.empty(1, device="meta", dtype=torch.int32)
        out, _, _ = op(
            query,
            kv,
            kv,
            indices,
            1.0,
            actual_seq_lengths_query=offsets,
            actual_seq_lengths_kv=offsets,
            query_rope=query_rope,
            key_rope=key_rope,
            layout_query="TND",
            layout_kv="TND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=True,
        )
        if not out.requires_grad:
            return False
        with catch_warnings():
            filterwarnings("ignore", message="npu::npu_sparse_flash_attention: an autograd kernel was not registered")
            gradients = torch.autograd.grad(out.sum(), (query, kv, query_rope, key_rope), allow_unused=True)
        return all(gradient is not None for gradient in gradients)


def install_tnd_sparse_attention_meta_support(scope: PatchScope) -> str:
    """Keep host offsets beside the native Meta dispatchers and restore the module bindings on exit."""
    import spmd_types

    from torchtitan_npu.override.deepseek_v3_2.sparse_attn import ascendc as owner

    vendor = owner.torch_npu
    native_autograd = _native_attention_has_gradients(vendor.npu_sparse_flash_attention)
    if not native_autograd:
        spmd_types.register_local_autograd_function(_SparseAttentionMetaAutograd)

    host_offsets = ContextVar("tnd_sparse_attention_offsets", default=None)
    original_forward = owner.AscSparseInnerAttention._forward_sparse

    @wraps(original_forward)
    def forward(module, query, *args, attention_masks, **kwargs):
        if query.device.type != "meta":
            return original_forward(module, query, *args, attention_masks=attention_masks, **kwargs)
        token = host_offsets.set((attention_masks.actual_seq_qlen, attention_masks.actual_seq_klen))
        try:
            return original_forward(module, query, *args, attention_masks=attention_masks, **kwargs)
        finally:
            host_offsets.reset(token)

    def indexer(query, key, weights, **kwargs):
        offsets = host_offsets.get()
        if offsets is None:
            return vendor.npu_lightning_indexer(query, key, weights, **kwargs)
        facts = _geometry(*offsets, kwargs["sparse_count"])
        with capture_attention_geometry("npu.npu_lightning_indexer.default", **facts):
            return vendor.npu_lightning_indexer(query, key, weights, **kwargs)

    def attention(query, key, value, indices, scale, **kwargs):
        offsets = host_offsets.get()
        if offsets is None:
            return vendor.npu_sparse_flash_attention(query, key, value, indices, scale, **kwargs)
        if key is not value:
            raise RuntimeError("TND sparse attention requires shared latent key/value")
        facts = {**_geometry(*offsets, indices.shape[-1]), "logical_q_heads": query.shape[1], "shared_key_value": True}
        if native_autograd:
            with capture_attention_geometry("npu.npu_sparse_flash_attention.default", **facts):
                return vendor.npu_sparse_flash_attention(query, key, value, indices, scale, **kwargs)
        return _SparseAttentionMetaAutograd.apply(
            query,
            key,
            indices,
            scale,
            kwargs.pop("query_rope"),
            kwargs.pop("key_rope"),
            kwargs.pop("actual_seq_lengths_query"),
            kwargs.pop("actual_seq_lengths_kv"),
            facts,
            kwargs,
        )

    def indexer_grad(query, key, query_index, key_index, weights, indices, *args, **kwargs):
        call = vendor.npu_sparse_lightning_indexer_grad_kl_loss
        tensors = (query, key, query_index, key_index, weights, indices, *args)
        if query.device.type != "meta":
            return call(*tensors, **kwargs)
        facts = _geometry(kwargs["actual_seq_qlen"], kwargs["actual_seq_klen"], indices.shape[-1])
        with capture_attention_geometry("npu.npu_sparse_lightning_indexer_grad_kl_loss.default", **facts):
            return call(*tensors, **kwargs)

    scope.replace(owner.AscSparseInnerAttention, "_forward_sparse", forward)
    scope.replace(
        owner,
        "torch_npu",
        SimpleNamespace(
            npu_lightning_indexer=indexer,
            npu_sparse_flash_attention=attention,
            npu_sparse_lightning_indexer_grad_kl_loss=indexer_grad,
        ),
    )
    return "native" if native_autograd else "bridge"
