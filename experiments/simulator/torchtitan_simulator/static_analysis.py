# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Estimate training arithmetic and major tensor memory directly from native configurations."""

from __future__ import annotations

from collections import Counter
from dataclasses import fields
from typing import TYPE_CHECKING, Literal

from torchtitan_simulator.config import SimulationConfig
from torchtitan_simulator.model_overrides import ModelOverrides, MoEOverrides
from torchtitan_simulator.static_features.attention import Batch, indexer_work
from torchtitan_simulator.static_features.decoder import layer
from torchtitan_simulator.static_features.extractor import from_meta
from torchtitan_simulator.static_features.geometry import from_config
from torchtitan_simulator.static_features.memory import memory

if TYPE_CHECKING:
    from collections.abc import Mapping

    from torchtitan_simulator.static_features.structure import ModelStructure


def _parse(config: Mapping[str, object]) -> SimulationConfig:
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
            raise ValueError(f"Unsupported setting for static training: {key}={value!r}")
    options = dict(config)
    if not isinstance(options.get("config", defaults.config), str):
        raise ValueError("config must be a preset name")
    changes = options.get("model_overrides")
    if changes is not None:
        if not isinstance(changes, dict) or not isinstance(changes.get("moe_args", {}), dict):
            raise ValueError("model_overrides and its moe_args must be tables")
        ratios = changes.get("compress_ratios")
        if ratios is not None and (
            not isinstance(ratios, (list, tuple)) or any(type(ratio) is not int for ratio in ratios)
        ):
            raise ValueError("model_overrides.compress_ratios must be an integer array")
        nested = dict(changes)
        try:
            options["model_overrides"] = ModelOverrides(moe_args=MoEOverrides(**nested.pop("moe_args", {})), **nested)
        except TypeError as exc:
            raise ValueError(f"Invalid model_overrides: {exc}") from exc
    s = SimulationConfig(**options)  # type: ignore[arg-type]
    s.validate()
    if s.optimizer_name not in (None, "AdamW"):
        raise ValueError("Static training supports AdamW")
    if s.training_dtype not in (None, "float32"):
        raise ValueError("Static training accounts for FP32 persistent parameters and gradients")
    return s


Source = Literal["auto", "config", "meta"]


def _structure(s: SimulationConfig, source: Source) -> ModelStructure:
    if source == "auto":
        source = "meta" if s.config.startswith("deepseek_v4_1_") or s.config == "deepseek_v4_pro_20t" else "config"
    if source == "config":
        return from_config(s.config, s.model_overrides)
    if source == "meta":
        return from_meta(s)
    raise ValueError("source must be auto, config or meta")


def describe(config: Mapping[str, object], *, source: Source = "auto") -> ModelStructure:
    """Return the tensor-free structure for inspecting layer ownership and projection sizes."""
    return _structure(_parse(config), source)


def analyze(config: Mapping[str, object], *, source: Source = "auto") -> dict[str, object]:
    """Analyze one training step using native declarations or a constructor-only Meta traversal."""
    s = _parse(config)
    g = _structure(s, source)
    if any(block.experts % s.expert_parallel_degree for block in g.layers):
        raise ValueError("Routed experts must divide evenly across the expert parallel ranks")
    if g.hierarchical and any(block.attention.ratio and s.seq_len % block.attention.ratio for block in g.layers):
        raise ValueError("seq_len must be divisible by the native compressor ratio")
    batch = s.local_batch_size or 1
    dp = s.world_size  # TP, PP and CP are 1 in the supported training layout.
    shard = dp // s.data_parallel_replicate_degree
    global_batch = s.global_batch_size or batch * dp
    if global_batch % (batch * dp):
        raise ValueError("global_batch_size must be a multiple of local_batch_size * data_parallel_degree")
    ga = global_batch // (batch * dp)
    element_bytes = 4 if s.mixed_precision_param == "float32" else 2
    b = Batch(batch, s.seq_len, element_bytes)
    layers = [layer(g, b, i) for i in range(len(g.layers))]
    parts: Counter[str] = Counter()
    features: Counter[str] = Counter()
    for block in layers:
        parts.update(block.forward)
        features[block.attention.kind] += 1
        features[block.ffn.kind] += 1
    block_flops = parts.total()
    specs = [block.attention for block in g.layers]
    features["indexer"] = sum(a.owns_index for a in specs)
    ratios = {} if g.dsa else dict(sorted(Counter(a.ratio for a in specs).items()))
    parts["lm_head_and_hc_head" if g.hc_head else "lm_head"] = 2 * b.tokens * (g.lm_head + g.hc_head)
    chunks_note = "gcd(8, sequence length) loss chunks" if g.dsa else "8 token chunks for loss"
    if not g.dsa:
        features["mhc"] = sum(bool(block.matrices.mhc) for block in g.layers)
        features["hash_routing"] = sum(bool(block.hash_table_bytes) for block in g.layers)
    if g.dsa or g.hierarchical:
        features["index_reuse"] = sum(a.mode == "reuse" for a in specs)
    if g.hierarchical:
        features["kv_sources"] = sum(a.kv_source == i for i, a in enumerate(specs))
        features["kv_reuse"] = sum(a.kv_source is not None for a in specs) - features["kv_sources"]
        features["index_full"] = sum(a.mode == "full" for a in specs)
        features["index_reindex"] = sum(a.mode == "reindex" for a in specs)
        features["engram"] = sum(bool(block.host_params) for block in g.layers)
        backward_note = (
            "Backward approximates twice forward except for detached index projections (dW only) "
            "and selected Q/K gradients. Host Engram weights and SparseAdam moments are separate from device peaks. "
            "Excludes sparse host gradients. AscInnerIndexer scores all visible candidates. "
            "Recipe-limited candidate counts and scores are diagnostic only."
        )
    elif g.dsa:
        backward_note = (
            "Backward approximates two matrix products per forward product except for the detached indexer. "
            "It counts index projection weight gradients and selected-slot KL teacher/student scores and Q/K gradients."
        )
    else:
        backward_note = "Backward matrix FLOPs approximated as twice forward."
    fwd = parts.total()
    backward = 2 * fwd + sum(block.attention.backward_adjustment for block in layers)
    replay_min = block_flops if s.activation_checkpoint_mode == "full" else 0
    replay_max = 0 if s.activation_checkpoint_mode == "none" else block_flops

    def estimate(checkpointed: bool) -> dict[str, int]:
        return memory(layers, g, b, ep=s.expert_parallel_degree, ga=ga, shard=shard, checkpointed=checkpointed)

    mem_max = estimate(s.activation_checkpoint_mode == "full")
    mem_min = estimate(True) if s.activation_checkpoint_mode == "selective" else mem_max
    return {
        "scene": "training",
        "model": s.config,
        "q_shape_bshd_per_rank": [batch, s.seq_len, specs[0].heads, specs[0].qk],
        "shared_kv_shape_bshd_per_rank": [batch, s.seq_len, 1, specs[0].qk],
        "layer_counts_by_compression_ratio": ratios,
        "layers_by_feature": dict(features),
        "attention_pairs_per_rank_before_heads": sum(block.attention.pairs for block in layers),
        "indexer_pairs_per_rank_before_heads": sum(block.attention.index_pairs for block in layers),
        "indexer_per_rank_microbatch": indexer_work(g, b, [block.attention for block in layers]),
        "global_batch_size": global_batch,
        "gradient_accumulation": ga,
        "compute": {
            "unit": "FLOPs",
            "forward_components_per_rank_microbatch": dict(parts),
            "forward_per_rank_microbatch": fwd,
            "backward_per_rank_microbatch_estimate": backward,
            "recompute_per_rank_microbatch_range": [replay_min, replay_max],
            "step_global_range": [(fwd + backward + value) * ga * dp for value in (replay_min, replay_max)],
        },
        "memory": {
            **mem_max,
            "peak_bytes_per_rank_range": [mem_min["peak_bytes_per_rank"], mem_max["peak_bytes_per_rank"]],
        },
        "assumptions": [
            "One causal document per sequence. Useful MAC=2 FLOPs. MoE routing is balanced across ranks.",
            f"{backward_note} Excludes softmax/norm/RoPE/Sinkhorn, "
            "elementwise, optimizer, communication and fused-kernel internal recompute.",
            "Fixed Hadamard rotations are reported separately. Selected Q/K gradients are diagnostic, not additive.",
            "Selective checkpointing range spans retaining layer intermediates through whole-block replay; "
            "reported peak uses the higher storage scenario.",
            "Per-rank major-tensor estimate with FP32 parameters/gradients/AdamW moments, fused sparse attention, "
            f"one gathered unit, {chunks_note} and one active microbatch. Excludes allocator reserve, "
            "kernel-specific scratch, communication staging, cast temporaries and prefetch overlap.",
        ],
    }
