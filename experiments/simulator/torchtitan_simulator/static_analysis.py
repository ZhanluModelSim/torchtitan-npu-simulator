# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Estimate training arithmetic and major tensor memory directly from native configurations."""

from __future__ import annotations

from collections import Counter
from dataclasses import fields, replace
from math import gcd
from typing import TYPE_CHECKING, Literal

from torchtitan_simulator.config import SimulationConfig
from torchtitan_simulator.model_overrides import ModelOverrides, MoEOverrides
from torchtitan_simulator.static_features.extractor import from_meta
from torchtitan_simulator.static_features.geometry import from_config
from torchtitan_simulator.static_features.parallel import stage_config
from torchtitan_simulator.static_features.report import distributed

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
        "tensor_parallel_degree",
        "context_parallel_degree",
        "pipeline_parallel_degree",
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
    if s.optimizer_name not in (None, "AdamW"):
        raise ValueError("Static training supports AdamW")
    if s.training_dtype not in (None, "float32"):
        raise ValueError("Static training accounts for FP32 persistent parameters and gradients")
    return s


Source = Literal["auto", "config", "meta"]


def _structure(s: SimulationConfig, source: Source) -> ModelStructure:
    s = stage_config(s)
    if source == "auto":
        source = "meta" if s.config.startswith("deepseek_v4_1_") or s.config == "deepseek_v4_pro_20t" else "config"
    if source == "config":
        g = from_config(s.config, s.model_overrides, ep=s.expert_parallel_degree)
        if g.dsa:
            return replace(g, loss_chunks=gcd(g.loss_chunks, s.seq_len // s.context_parallel_degree))
        return g
    if source == "meta":
        return from_meta(s)
    raise ValueError("source must be auto, config or meta")


def describe(config: Mapping[str, object], *, source: Source = "auto") -> ModelStructure:
    """Return the tensor-free structure for inspecting layer ownership and projection sizes."""
    return _structure(_parse(config), source)


def analyze(
    config: Mapping[str, object], *, source: Source = "auto", engram_unique_fraction: float = 1.0
) -> dict[str, object]:
    """Analyze one training step using native declarations or a constructor-only Meta traversal."""
    s = _parse(config)
    if type(engram_unique_fraction) not in (float, int) or not 0 < engram_unique_fraction <= 1:
        raise ValueError("engram_unique_fraction must be in (0, 1]")
    g = _structure(s, source)
    report = distributed(s, g, engram_unique_fraction)
    features: Counter[str] = Counter()
    for block in g.layers:
        features[block.attention.kind] += 1
        features["moe" if block.experts else "dense_ffn"] += 1
    specs = [block.attention for block in g.layers]
    features["indexer"] = sum(a.owns_index for a in specs)
    ratios = {} if g.dsa else dict(sorted(Counter(a.ratio for a in specs).items()))
    chunks_note = f"{g.loss_chunks or 1} loss chunks"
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
        backward_note = (
            "V4 indexer projections (including the index compressor) only compute weight gradients. "
            "Q/K gradients use selected positions only."
        )
    return {
        "scene": "training",
        "model": s.config,
        "layer_counts_by_compression_ratio": ratios,
        "layers_by_feature": dict(features),
        **report,
        "assumptions": [
            "Per-rank fields select logical_rank. Global FLOPs include replicated arithmetic. "
            "Rank groups assume balanced routing and contiguous CP slabs.",
            "PP is analytical only: contiguous balanced layers, embedding first, loss last. "
            "No native PP execution or replay is implied.",
            "Communication counts logical off-rank sends, excluding self. Ring collectives, balanced EP, "
            "gradient sync per backward or once per PP schedule, and gathers per native reshard policy. "
            "Excludes protocol metadata, minor reductions and host-device transfers. "
            "Engram uses an estimated unique fraction for host rows and sparse gradient synchronization.",
            "Memory access counts weight passes, retained activation reads/writes, gradient writes and AdamW state IO. "
            "Excludes cache effects, communication and intermediate kernel IO.",
            "One causal document per sequence. Useful MAC=2 FLOPs. MoE routing is balanced across ranks.",
            f"{backward_note} Excludes softmax/norm/RoPE/Sinkhorn, "
            "elementwise, optimizer, communication and fused-kernel internal recompute.",
            "execution_matrix_step adds one QK reconstruction per attention backward and fixed Hadamard rotations "
            "including replay. Selected Q/K gradients are already counted in useful work. "
            "vector_operations separately estimates residual/attention RMSNorm, main attention softmax, "
            "main Q/K and output RoPE, and SwiGLU. Special functions count as one scalar operation.",
            "Selective checkpointing range spans retaining layer intermediates through whole-block replay; "
            "reported peak uses the higher storage scenario.",
            "Per-rank major-tensor estimate with FP32 parameters/gradients/AdamW moments, fused sparse attention, "
            f"gathered units per reshard policy, {chunks_note} and non-interleaved 1F1B. "
            "One-unit prefetch, padded FSDP storage, backward workspaces and reduction/cast buffers are estimates. "
            "Excludes allocator reserve, opaque kernel scratch and extra asynchronous overlap.",
        ],
    }
