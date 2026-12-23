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


def _geometry(
    query_offsets: list[int], key_offsets: list[int], topk: int, *, query_tokens: int, key_tokens: int
) -> dict:
    query_lens = tuple(end - start for start, end in pairwise((0, *query_offsets)))
    key_lens = tuple(end - start for start, end in pairwise((0, *key_offsets)))
    if (
        not query_lens
        or len(query_lens) != len(key_lens)
        or query_offsets[-1] != query_tokens
        or key_offsets[-1] != key_tokens
        or topk < 1
    ):
        raise ValueError("TND sparse attention offsets must cover paired query/key documents and actual token rows")
    if any(query < 1 or key < query for query, key in zip(query_lens, key_lens, strict=True)):
        raise ValueError("TND sparse attention requires nonempty queries and an end-aligned key prefix per document")
    prefixes = tuple(key - query for query, key in zip(query_lens, key_lens, strict=True))
    selected = []
    for query, prefix in zip(query_lens, prefixes, strict=True):
        # Local query i sees prefix + i keys (with i starting at one).
        growing = min(query, max(topk - prefix, 0))
        selected.append(growing * prefix + growing * (growing + 1) // 2 + (query - growing) * topk)
    return {
        "query_lens": query_lens,
        "kv_lens": key_lens,
        "causal_prefix_lens": prefixes,
        "dense_qk_pairs": sum(query * key for query, key in zip(query_lens, key_lens, strict=True)),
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
        facts = _geometry(*offsets, kwargs["sparse_count"], query_tokens=query.shape[0], key_tokens=key.shape[0])
        with capture_attention_geometry("npu.npu_lightning_indexer.default", **facts):
            return vendor.npu_lightning_indexer(query, key, weights, **kwargs)

    def attention(query, key, value, indices, scale, **kwargs):
        offsets = host_offsets.get()
        if offsets is None:
            return vendor.npu_sparse_flash_attention(query, key, value, indices, scale, **kwargs)
        if key is not value:
            raise RuntimeError("TND sparse attention requires shared latent key/value")
        facts = _geometry(*offsets, indices.shape[-1], query_tokens=query.shape[0], key_tokens=key.shape[0])
        facts.update(logical_q_heads=query.shape[1], shared_key_value=True)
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
        facts = _geometry(
            kwargs["actual_seq_qlen"],
            kwargs["actual_seq_klen"],
            indices.shape[-1],
            query_tokens=query.shape[0],
            key_tokens=key.shape[0],
        )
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


def observe_tnd_sparse_cp(scope: PatchScope) -> None:
    """Keep the named SPMD axis when CP and FSDP reuse a process group."""
    import spmd_types as spmd
    from spmd_types._collectives import _AllGatherShard
    from torchtitan.distributed.parallel_dims import MeshAxisName
    from torchtitan.protocols import module

    from torchtitan_simulator.capture.collective_facts import op_attribute_scope, retain_op_attributes

    original = module.spmd_redistribute_per_axis
    cp = MeshAxisName.CP

    @wraps(original)
    def redistribute(x, mesh, src_types, dst_types):
        if (
            x.device.type != "meta"
            or mesh is None
            or src_types.get(cp) != spmd.S(1)
            or dst_types.get(cp) is not spmd.R
            or "cp" not in mesh.mesh_dim_names
            or mesh.size(mesh.mesh_dim_names.index("cp")) == 1
            or any(
                axis != cp and src_types.get(axis) != target and axis.value in mesh.mesh_dim_names
                for axis, target in dst_types.items()
            )
        ):
            return original(x, mesh, src_types, dst_types)
        attributes = {"native_spmd_axis": "cp"}
        with op_attribute_scope(attributes, raw_name="c10d._allgather_base_.default"):
            result = original(x, mesh, src_types, dst_types)
        if torch.is_grad_enabled() and x.requires_grad:
            if getattr(result.grad_fn, "_forward_cls", None) is not _AllGatherShard:
                raise RuntimeError("Native context-parallel all-gather backward contract requires review")
            retain_op_attributes(result, attributes, raw_name="c10d._reduce_scatter_base_.default")
        return result

    scope.replace(module, "spmd_redistribute_per_axis", redistribute)
