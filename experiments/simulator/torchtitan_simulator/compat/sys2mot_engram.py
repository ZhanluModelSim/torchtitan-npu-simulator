# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this tree.

"""Meta contract for the sys2mot Engram multihash n-gram memory boundaries.

The Engram table is the host-offload ``Sys2MotHostEngramTable`` (official
Engram training paradigm): CPU-resident in real builds, rows sharded over the
EP mesh, deduplicated lookups routed through the production DeepSeek-V4.1
all-to-all exchange, and owner-local sparse gradients fed to SparseAdam
instead of a dense table gradient. Its capture support has two halves:

- ``install_sys2mot_host_engram_meta_support`` (unconditional for the
  family): the formal ``_Sys2MotHostLookup`` autograd boundary is kept and
  its faces become Meta-visible, mirroring ``compat/system3_engram.py``. At
  EP=1 the lookup shows the host-scratch ``empty`` and the rows H2D
  ``_to_copy``; at EP>1 the three exchanges run as native functional
  all-to-alls with balanced (uniform) split geometry, mirroring the EP token
  dispatcher bridge in ``compat/routing.py``. The host sparse-gradient side
  effects are bridged explicitly for Meta (PR #19/#24 review protocol): the
  pending sparse gradient accumulates on meta tensors, the host clipping
  rescale keeps its op structure, and the per-table SparseAdam update
  records through the declared ``virt.sparse_adam_update`` boundary so the
  captured F/B/O includes the sparse work the dense gradient contract
  exempts.
- ``install_sys2mot_engram_meta_support`` (fusion opt-in): the model math
  boundaries. ``virt.ngram_hash`` reuses the ``NgramHash`` forward model
  with the ``sys2_horner_masked`` variant: the reference's rolling Horner
  hash (``code * 1000003 + shifted + 1) % buckets``) per (n-gram, head) with
  the eligibility mask carried alongside. Hashing is integer math over ids,
  so no gradient boundary exists. ``virt.engram_gate`` reuses the
  ``EngramGate`` forward model with the ``rms_ssr_residual`` variant: the
  reference's fp32 dual-RMS normalized q/k-weighted dot, sigmoid(sign *
  sqrt(clamp)) gate over the text-valid span, and residual
  ``hf + gate * value`` expansion. Its backward supplies the four gradients
  (stream, packed key/value projection, both gate weights). The row gather
  between them is NOT a fused boundary: it rides the host table's formal
  lookup, whose transfers and a2a exchanges must stay visible.

The operators declare capture boundaries, not executable NPU kernels;
real-device calls fail explicitly (the compat install only happens inside
Meta capture sessions).
"""

import torch

from torchtitan_simulator.compat.system3_engram import (
    _balanced_ep_lookup_grad_rows,
    _balanced_ep_lookup_rows,
    _meta_accumulate_sparse_gradient,
    _meta_container_clip_grad_norm,
    _meta_host_lookup_backward,
    _meta_host_lookup_execute,
    _meta_host_sparse_container_step,
    _meta_prepare_sparse_optimizer_step,
    _meta_reduce_sparse_gradient_across_replicas,
    _meta_scale_pending_sparse_grad,
)

_HASH_VARIANT = "sys2_horner_masked"
_GATE_VARIANT = "rms_ssr_residual"


def _orders_text(orders: tuple[int, ...]) -> str:
    return ",".join(str(order) for order in orders)


@torch.library.custom_op("virt::ngram_hash", mutates_args=())
def ngram_hash(
    ids: torch.Tensor,
    valid: torch.Tensor,
    hash_variant: str,
    heads: int,
    ngram_orders: str,
    output_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise RuntimeError("sys2mot virtual ngram_hash is available only for Meta simulation")


@ngram_hash.register_fake
def _ngram_hash_meta(ids, valid, hash_variant, heads, ngram_orders, output_tokens):
    if ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("ngram hash ids must be a rank-two integer matrix")
    if valid.shape != ids.shape or valid.dtype != torch.bool:
        raise ValueError("ngram hash validity must match the id matrix as bool")
    orders = tuple(int(part) for part in ngram_orders.split(","))
    if not orders or min(orders) < 1 or heads < 1:
        raise ValueError("ngram hash requires positive heads and orders")
    if output_tokens != ids.numel():
        raise ValueError("sys2mot hashes one probe set per id element")
    tokens = output_tokens
    probes = heads * len(orders)
    keys = torch.empty((tokens, probes), dtype=torch.int64, device=ids.device)
    probe_valid = torch.empty((tokens, probes), dtype=torch.bool, device=ids.device)
    return keys, probe_valid


@torch.library.custom_op("virt::engram_gate", mutates_args=())
def engram_gate(
    stream: torch.Tensor,
    table: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    mask: torch.Tensor,
    gate_variant: str,
    epsilon: float,
) -> torch.Tensor:
    raise RuntimeError("sys2mot virtual engram_gate is available only for Meta simulation")


@engram_gate.register_fake
def _engram_gate_meta(stream, table, query_weight, key_weight, mask, gate_variant, epsilon):
    if stream.ndim != 3 or min(stream.shape) <= 0:
        raise ValueError("engram gate stream must be a positive (tokens, hc_mult, dim) block")
    tokens, hc_mult, dim = stream.shape
    if stream.dtype != torch.float32 or table.dtype != torch.float32:
        raise ValueError("engram gate math runs in float32 like the reference")
    if table.shape != (tokens, (hc_mult + 1) * dim):
        raise ValueError("engram gate table must pack hc_mult keys and one value")
    if query_weight.shape != (hc_mult, dim) or key_weight.shape != (hc_mult, dim):
        raise ValueError("engram gate weights must be (hc_mult, dim) shaped")
    if query_weight.dtype != torch.float32 or key_weight.dtype != torch.float32:
        raise ValueError("engram gate weights must be float32")
    if mask.shape != (tokens,) or mask.dtype != torch.bool:
        raise ValueError("engram gate mask must be one bool row per token")
    if epsilon <= 0:
        raise ValueError("engram gate epsilon must be positive")
    return torch.empty_like(stream)


@torch.library.custom_op("virt::engram_gate_backward", mutates_args=())
def engram_gate_backward(
    stream: torch.Tensor,
    table: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    grad: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    raise RuntimeError("sys2mot virtual engram_gate backward is available only for Meta simulation")


@engram_gate_backward.register_fake
def _engram_gate_backward_meta(stream, table, query_weight, key_weight, grad):
    tokens, hc_mult, dim = stream.shape
    if table.shape != (tokens, (hc_mult + 1) * dim) or grad.shape != stream.shape:
        raise ValueError("engram gate backward operands must match the forward geometry")
    if query_weight.shape != (hc_mult, dim) or key_weight.shape != query_weight.shape:
        raise ValueError("engram gate backward weights must be (hc_mult, dim) shaped")
    stream_grad = torch.empty_like(stream)
    table_grad = torch.empty_like(table)
    query_grad = torch.empty_like(query_weight)
    key_grad = torch.empty_like(key_weight)
    return stream_grad, table_grad, query_grad, key_grad


def _gate_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:4])


def _gate_backward(ctx, grad):
    stream, table, query_weight, key_weight = ctx.saved_tensors
    stream_grad, table_grad, query_grad, key_grad = engram_gate_backward(stream, table, query_weight, key_weight, grad)
    return (stream_grad, table_grad, query_grad, key_grad, None, None, None)


engram_gate.register_autograd(_gate_backward, setup_context=_gate_setup)


def install_sys2mot_host_engram_meta_support(scope) -> str:
    """Give the host engram table a Meta-visible official training path."""
    from torchtitan_npu.extensions.torchtitan.components.optimizer.optimizer import (
        HostSparseOptimizersContainer,
    )
    from torchtitan_npu.models.sys2mot.model import Sys2MotHostEngramTable, _Sys2MotHostLookup

    original_lookup = Sys2MotHostEngramTable._lookup_rows
    original_lookup_forward = _Sys2MotHostLookup.forward

    def _meta_lookup_rows(self, flat_ids):
        if flat_ids.device.type != "meta":
            return original_lookup(self, flat_ids)
        # Meta keeps the formal autograd boundary: the rows carry a
        # _Sys2MotHostLookup backward, so the owner-local sparse gradient
        # accumulates exactly as in production (system3 PR #24 protocol).
        if self._ep_size <= 1:
            return _Sys2MotHostLookup.apply(self.weight, flat_ids, self, None, None)
        return _Sys2MotHostLookup.apply(
            self.weight, flat_ids, self, _balanced_ep_lookup_rows, _balanced_ep_lookup_grad_rows
        )

    def _meta_lookup_forward(ctx, weight, flat_ids, table, lookup_rows, lookup_grad_rows):
        if flat_ids.device.type != "meta":
            return original_lookup_forward(ctx, weight, flat_ids, table, lookup_rows, lookup_grad_rows)
        return _meta_host_lookup_execute(ctx, weight, flat_ids, table, lookup_rows, lookup_grad_rows)

    scope.replace(Sys2MotHostEngramTable, "_lookup_rows", _meta_lookup_rows)
    scope.replace(_Sys2MotHostLookup, "forward", _meta_lookup_forward)
    # The shared meta twin is the exact former body of the system3 install's
    # local backward face; the distributed branch delegates to the saved
    # callable, which is the production exchange off-capture and the balanced
    # twin in capture.
    scope.replace(_Sys2MotHostLookup, "backward", _meta_host_lookup_backward)
    # The production accumulator moves rows to CPU and reads ids by value,
    # neither of which exists on meta; the meta twin keeps the FP32 sparse
    # accumulation structure (PR #19/#24 review).
    scope.replace(Sys2MotHostEngramTable, "accumulate_sparse_gradient", _meta_accumulate_sparse_gradient)
    # The production clipping rescale coalesces; SparseMeta cannot.
    scope.replace(Sys2MotHostEngramTable, "scale_pending_sparse_grad", _meta_scale_pending_sparse_grad)
    # The production attach converts the pending gradient to the weight
    # dtype, which dispatches a sparse _to_copy; the meta twin keeps it as
    # host-only work (FP32 identity on the capture path).
    scope.replace(Sys2MotHostEngramTable, "prepare_sparse_optimizer_step", _meta_prepare_sparse_optimizer_step)
    # The production replica reduction pads and all-gathers on CPU with
    # value-read row counts; the single-process capture has no peer rows to
    # gather (see the twin docstring).
    scope.replace(
        Sys2MotHostEngramTable,
        "reduce_sparse_gradient_across_replicas",
        _meta_reduce_sparse_gradient_across_replicas,
    )
    # The native SparseAdam functional needs SparseMeta kernels that do not
    # exist; the container twin routes the sparse table optimizers through
    # the meta step, which records the per-table update through the declared
    # virtual boundary (see _meta_host_sparse_container_step).
    scope.replace(HostSparseOptimizersContainer, "step", _meta_host_sparse_container_step)
    # The production wrapper reads norms by value; the meta twin keeps the
    # op structure with symbolic scalars instead.
    scope.replace(HostSparseOptimizersContainer, "clip_grad_norm", _meta_container_clip_grad_norm)
    return (
        "host-table lookup keeps the formal autograd boundary with visible transfers (EP=1) / "
        "balanced functional a2a (EP>1); pending sparse gradient, host clip and SparseAdam "
        "updates record through the virt.sparse_adam_update boundary"
    )


def install_sys2mot_engram_meta_support(scope) -> dict[str, str]:
    """Route the sys2mot Engram memory math through the fused capture boundaries.

    The row gather between the hash and the gate stays unfused: it rides the
    host table's formal lookup (``install_sys2mot_host_engram_meta_support``),
    so its transfers and a2a exchanges remain visible in the capture.
    """
    import torchtitan_npu.models.sys2mot.model as sys2mot_model

    def engram_forward(self, h: torch.Tensor, ids: torch.Tensor, text_valid: torch.Tensor):
        batch, seq = ids.shape
        orders = tuple(range(2, self.max_ngram + 1))
        keys, probe_valid = ngram_hash(
            ids,
            text_valid,
            "sys2_horner_masked",
            self.heads,
            _orders_text(orders),
            batch * seq,
        )
        masks = probe_valid.view(batch, seq, -1)
        gathered = self.table(keys)
        emb = gathered.view(batch, seq, -1, self.dim) * masks[..., None]
        packed = self.project(emb.flatten(-2))
        mixed = engram_gate(
            h.float().reshape(batch * seq, self.hc_mult, self.width),
            packed.float().reshape(-1, (self.hc_mult + 1) * self.width),
            self.q_weight.float(),
            self.k_weight.float(),
            text_valid.reshape(-1),
            "rms_ssr_residual",
            self.eps,
        )
        return mixed.reshape(batch, seq, self.hc_mult, self.width).to(h.dtype)

    scope.replace(sys2mot_model.Engram, "forward", engram_forward)
    return {
        "engram_hash_capture_boundary": "virt.ngram_hash[sys2_horner_masked]",
        "engram_lookup_capture_boundary": "host table formal _Sys2MotHostLookup boundary (visible transfers/a2a)",
        "engram_gate_capture_boundary": "virt.engram_gate[rms_ssr_residual]",
    }


__all__ = ["install_sys2mot_engram_meta_support", "install_sys2mot_host_engram_meta_support"]
