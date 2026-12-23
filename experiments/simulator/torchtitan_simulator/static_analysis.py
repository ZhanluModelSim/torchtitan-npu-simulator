# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shape-only DeepSeek V4 training arithmetic, independent of graph capture and torch."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, fields
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

from torchtitan_simulator.config import SimulationConfig
from torchtitan_simulator.model_overrides import ModelOverrides, MoEOverrides, resolve_geometry_overrides

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class _Geometry:
    dim: int
    n_layers: int
    vocab_size: int
    n_heads: int
    head_dim: int
    rope_head_dim: int
    q_lora_rank: int
    o_lora_rank: int
    n_groups: int
    compress_ratios: list[int]
    window_size: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    moe_inter_dim: int
    num_experts: int
    num_shared_experts: int
    top_k: int
    n_hash_layers: int
    hc_mult: int


def _geometry(name: str, overrides: ModelOverrides | None) -> _Geometry:
    # Importing torchtitan_npu enables its torch/NPU patches. Locate the installed
    # native resource without importing the package or constructing the trainer.
    spec = find_spec("torchtitan_npu")
    if spec is None or spec.origin is None:
        raise ValueError("Install torchtitan-npu for the native DeepSeek V4 preset geometry")
    path = Path(spec.origin).parent / "models/deepseek_v4/geometry.json"
    if not path.is_file():
        raise ValueError("Install a matching torchtitan-npu version containing models/deepseek_v4/geometry.json")
    catalog = json.loads(path.read_text())
    if name not in catalog:
        raise ValueError(f"Static training analysis supports {', '.join(catalog)}; requested {name!r}")
    values = catalog[name]
    if overrides is not None:
        values = resolve_geometry_overrides(values, overrides)
    return _Geometry(**{f.name: values[f.name] for f in fields(_Geometry)})


def _compressed_pairs(length: int, ratio: int, top_k: int | None = None) -> int:
    """Sum min(floor(t/ratio), top_k) over query positions t=1..length."""
    prefix = min(length, top_k * ratio) if top_k is not None else length
    blocks, tail = divmod(prefix, ratio)
    return ratio * blocks * (blocks - 1) // 2 + blocks * (tail + 1) + (length - prefix) * (top_k or 0)


@dataclass(frozen=True)
class _Layer:
    params: int
    expert_params: int
    forward: dict[str, int]
    boundary_bytes: int
    intermediate_bytes: int
    workspace_bytes: int


def _layer(g: _Geometry, ratio: int, batch: int, seq: int, element_bytes: int) -> _Layer:
    tokens = batch * seq
    hd = g.head_dim
    hd_all = g.n_heads * hd
    width = min(seq, g.window_size)
    window = width * (width + 1) // 2 + (seq - width) * width
    pooled = _compressed_pairs(seq, ratio, g.index_topk if ratio == 4 else None) if ratio > 1 else 0
    candidates = _compressed_pairs(seq, 4) if ratio == 4 else 0
    qkv_weights = g.dim * g.q_lora_rank + g.q_lora_rank * hd_all + g.dim * hd
    output_weights = hd_all * g.o_lora_rank + g.n_groups * g.o_lora_rank * g.dim
    # CSA has overlapping input windows for both compressors, doubling the projection width.
    compressed_width = (2 * hd if ratio == 4 else hd) if ratio > 1 else 0
    index_width = 2 * g.index_head_dim if ratio == 4 else 0
    compressor = 2 * g.dim * (compressed_width + index_width)
    indexer = (g.q_lora_rank * g.index_n_heads * g.index_head_dim + g.dim * g.index_n_heads) if ratio == 4 else 0
    router = g.dim * g.num_experts
    expert = 3 * g.dim * g.moe_inter_dim
    hc_mix = (2 + g.hc_mult) * g.hc_mult
    hc_projection = 2 * hc_mix * g.hc_mult * g.dim
    forward = {
        "attention_projections": 2 * tokens * (qkv_weights + output_weights),
        "attention_qk_pv": 4 * batch * g.n_heads * hd * (window + pooled),
        "compressor_and_index_projections": 2 * tokens * (compressor + indexer),
        "indexer_scores": 2 * batch * g.index_n_heads * g.index_head_dim * candidates,
        "moe": 2 * tokens * (router + expert * (g.top_k + g.num_shared_experts)),
        "mhc_projections": 2 * tokens * hc_projection,
    }
    compressed_norms = (hd if ratio > 1 else 0) + (g.index_head_dim if ratio == 4 else 0)
    other_params = (
        2 * g.dim
        + g.q_lora_rank
        + hd
        + g.n_heads
        + compressed_norms
        + ratio * (compressed_width + index_width)
        + 2 * (hc_mix + 3)
    )
    expert_params = expert * g.num_experts
    params = (
        qkv_weights
        + output_weights
        + compressor
        + indexer
        + router
        + hc_projection
        + other_params
        + expert_params
        + expert * g.num_shared_experts
    )
    # Only live major tensors: fused attention keeps row LSE, Q, shared KV and O.
    # Fused SwiGLU retains gate/up and the routed expert input under uniform load.
    boundary = tokens * g.hc_mult * g.dim * element_bytes
    attn = tokens * (g.q_lora_rank + 2 * hd_all + hd) * element_bytes + tokens * g.n_heads * 4
    if ratio > 1:
        attn += batch * (seq // ratio) * hd * element_bytes
    if ratio == 4:
        attn += tokens * (g.index_n_heads * g.index_head_dim * element_bytes + min(seq // ratio, g.index_topk) * 4)
    ffn = tokens * element_bytes * (g.top_k * g.dim + (g.top_k + g.num_shared_experts) * 2 * g.moe_inter_dim)
    return _Layer(params, expert_params, forward, boundary, attn + ffn, max(attn, ffn))


def _memory(
    layers: list[_Layer],
    g: _Geometry,
    s: SimulationConfig,
    tokens: int,
    ga: int,
    shard: int,
    param_bytes: int,
    activation_bytes: int,
    checkpointed: bool,
) -> dict[str, int]:
    # DP-shard x EP is an overlaid mesh. Expert weights are split over EP first,
    # then over the remaining FSDP dimension. DP replicas do not shard storage.
    ep = s.expert_parallel_degree
    head = g.dim * g.vocab_size
    hc_head = g.hc_mult**2 * g.dim + g.hc_mult + 1
    head_params = head + g.dim + hc_head
    params = head + head_params + sum(layer.params for layer in layers)
    local_params = (params + shard - 1) // shard
    weights = local_params * param_bytes
    adam_moments = local_params * 8
    # Native hash router has an int64 [vocab, top_k] lookup buffer.
    buffers = min(g.n_layers, g.n_hash_layers) * g.vocab_size * g.top_k * 8
    base = weights + adam_moments + buffers
    gradients = local_params * 4
    prior_grad = gradients if ga > 1 else 0

    def gathered(layer: _Layer) -> int:
        dense = layer.params - layer.expert_params if shard > 1 else 0
        expert = layer.expert_params // ep if shard > ep else 0
        return (dense + expert) * activation_bytes

    saved = 0
    forward = base + prior_grad + (head * activation_bytes if shard > 1 else 0)
    for layer in layers:
        forward = max(
            forward, base + prior_grad + saved + layer.boundary_bytes + gathered(layer) + layer.workspace_bytes
        )
        saved += layer.boundary_bytes + (0 if checkpointed else layer.intermediate_bytes)
    # Native ChunkedLossWrapper defaults to 8 token chunks. Each chunk's
    # float logits can be released before the next chunk.
    logits = ((tokens + 7) // 8) * g.vocab_size * 4
    head_gather = head * activation_bytes if shard > 1 else 0
    forward = max(forward, base + prior_grad + saved + head_gather + logits)
    grad_params = head_params
    backward = base + saved + max(prior_grad, (grad_params + shard - 1) // shard * 4) + head_gather + logits
    for layer in reversed(layers):
        grad_params += layer.params
        live_grads = max(prior_grad, (grad_params + shard - 1) // shard * 4)
        backward = max(backward, base + live_grads + saved + gathered(layer) + layer.workspace_bytes)
        saved -= layer.boundary_bytes + (0 if checkpointed else layer.intermediate_bytes)
    optimizer = base + gradients
    return {
        "parameters_global": params,
        "resident_parameter_bytes": weights,
        "adam_moments_bytes": adam_moments,
        "gradient_bytes_when_full": gradients,
        "router_table_bytes": buffers,
        "forward_peak_bytes": forward,
        "backward_peak_bytes": backward,
        "optimizer_peak_bytes": optimizer,
        "peak_bytes_per_rank": max(forward, backward, optimizer),
    }


def analyze(config: Mapping[str, object]) -> dict[str, object]:
    """Estimate useful training matrix FLOPs and per-rank logical HBM from native settings."""
    # The supported subset is explicit: fields affecting retention, sharding, or
    # the operator implementation must never silently use baseline assumptions.
    defaults = SimulationConfig()
    allowed = {
        "config",
        "world_size",
        "logical_rank",
        "data_parallel_replicate_degree",
        "data_parallel_shard_degree",
        "expert_parallel_degree",
        "local_batch_size",
        "global_batch_size",
        "seq_len",
        "mixed_precision_param",
        "training_dtype",
        "mixed_precision_reduce",
        "activation_checkpoint_mode",
        "target_npu_device_type",
        "output_dir",
        "output_formats",
        "optimizer_name",
        "model_overrides",
    }
    known = {f.name for f in fields(defaults)}
    for key, value in config.items():
        if key not in known or (key not in allowed and value != getattr(defaults, key)):
            raise ValueError(f"Unsupported setting for static DeepSeek V4 training: {key}={value!r}")
    options = dict(config)
    changes = options.get("model_overrides")
    if changes is not None:
        if not isinstance(changes, dict) or not isinstance(changes.get("moe_args", {}), dict):
            raise ValueError("model_overrides and its moe_args must be tables")
        nested = dict(changes)
        try:
            options["model_overrides"] = ModelOverrides(moe_args=MoEOverrides(**nested.pop("moe_args", {})), **nested)
        except TypeError as exc:
            raise ValueError(f"Invalid model_overrides: {exc}") from exc
    s = SimulationConfig(**options)  # type: ignore[arg-type]
    s.validate()
    if s.optimizer_name not in (None, "AdamW"):
        raise ValueError("Static DeepSeek V4 training supports AdamW")
    if s.training_dtype not in (None, "float32"):
        raise ValueError("Static training accounts for FP32 persistent parameters and gradients")
    g = _geometry(s.config, s.model_overrides)
    if g.num_experts % s.expert_parallel_degree:
        raise ValueError("Routed experts must divide evenly across the expert parallel ranks")
    batch = s.local_batch_size or 1
    dp = s.world_size  # TP, PP and CP are 1 in the supported training layout.
    shard = dp // s.data_parallel_replicate_degree
    global_batch = s.global_batch_size or batch * dp
    if global_batch % (batch * dp):
        raise ValueError("global_batch_size must be a multiple of local_batch_size * data_parallel_degree")
    ga = global_batch // (batch * dp)
    tokens = s.seq_len * batch
    element_bytes = 4 if s.mixed_precision_param == "float32" else 2
    unique = {r: _layer(g, r, batch, s.seq_len, element_bytes) for r in set(g.compress_ratios)}
    layers = [unique[r] for r in g.compress_ratios]
    parts: Counter[str] = Counter()
    for layer in layers:
        parts.update(layer.forward)
    block_flops = parts.total()
    parts["lm_head_and_hc_head"] = 2 * tokens * (g.dim * g.vocab_size + g.hc_mult**2 * g.dim)
    fwd = parts.total()
    replay_min = block_flops if s.activation_checkpoint_mode == "full" else 0
    replay_max = 0 if s.activation_checkpoint_mode == "none" else block_flops
    mem_max = _memory(layers, g, s, tokens, ga, shard, 4, element_bytes, s.activation_checkpoint_mode == "full")
    mem_min = _memory(layers, g, s, tokens, ga, shard, 4, element_bytes, s.activation_checkpoint_mode != "none")
    return {
        "scene": "training",
        "model": s.config,
        "q_shape_bshd_per_rank": [batch, s.seq_len, g.n_heads, g.head_dim],
        "shared_kv_shape_bshd_per_rank": [batch, s.seq_len, 1, g.head_dim],
        "layer_counts_by_compression_ratio": dict(sorted(Counter(g.compress_ratios).items())),
        "global_batch_size": global_batch,
        "gradient_accumulation": ga,
        "compute": {
            "unit": "FLOPs",
            "forward_components_per_rank_microbatch": dict(parts),
            "forward_per_rank_microbatch": fwd,
            "backward_per_rank_microbatch_estimate": 2 * fwd,
            "recompute_per_rank_microbatch_range": [replay_min, replay_max],
            "step_global_range": [(3 * fwd + value) * ga * dp for value in (replay_min, replay_max)],
        },
        "memory": {
            **mem_max,
            "peak_bytes_per_rank_range": [mem_min["peak_bytes_per_rank"], mem_max["peak_bytes_per_rank"]],
        },
        "assumptions": [
            "One causal document per sequence. Useful MAC=2 FLOPs. MoE routing is balanced across ranks.",
            "Backward matrix FLOPs approximated as twice forward. Excludes softmax/norm/RoPE/Sinkhorn, "
            "elementwise, optimizer, communication and fused-kernel internal recompute.",
            "Selective checkpointing range spans retaining layer intermediates through whole-block replay; "
            "reported peak uses the higher storage scenario.",
            "Per-rank major-tensor estimate with FP32 parameters/gradients/AdamW moments, fused sparse attention, "
            "one gathered unit, 8 token chunks for loss and one active microbatch. Excludes allocator reserve, "
            "kernel-specific scratch, communication staging, cast temporaries and prefetch overlap.",
        ],
    }
