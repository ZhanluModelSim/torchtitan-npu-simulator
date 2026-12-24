# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Harvest the resolved native training structure on Meta, without running a forward."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .structure import AttentionSpec, Block, ModelStructure, Parameter, Projections

if TYPE_CHECKING:
    from torchtitan_simulator.config import SimulationConfig


def _role(path: str, module: Any, ndim: int, *, hierarchical: bool) -> str | None:
    """Identify the row domain of each matrix. Norms, biases and APE are storage only."""
    if ndim < 2 or path in {
        "attention.compressor.ape",
        "attention.indexer.compressor.ape",
        "engram.gate.q_weight",
        "engram.gate.k_weight",
    }:
        return None
    if path == "engram.table.weight" and type(module).__name__ == "HostEngramTable":
        return "host"
    if path in {"hc_attn_pre.hc_fn", "hc_ffn_pre.hc_fn"}:
        return "mhc"
    if ndim == 3 and path.startswith("moe.routed_experts.inner_experts."):
        return "experts"
    if path.endswith(".weight") and type(module).__name__ in {"Linear", "Float32Linear", "BatchedLinear"}:
        if path in {"attention.w_uk.weight", "attention.w_uv.weight"}:
            return "absorption"
        if path.startswith("attention.indexer.compressor."):
            return "index_compressor"
        if path.startswith("attention.compressor."):
            return "compressor"
        if hierarchical and path == "attention.indexer.wk.weight":
            return "pooled_key"
        if path.startswith("attention.indexer."):
            return "indexer"
        if path.startswith("attention."):
            return "attention"
        if path.startswith(("feed_forward.", "moe.router.", "moe.shared_experts.")):
            return "ffn"
        if path == "engram.gate.wkv.weight":
            return "engram_gate"
    raise ValueError(f"Unsupported static matrix {path} ({type(module).__name__})")


def _attention(a: Any, previous: list[Block]) -> AttentionSpec:
    layer = len(previous)
    idx, inner = a.indexer, a.inner_attention
    prior = previous[-1].attention if previous else None
    if hasattr(a, "kv_lora_rank"):
        if idx is not None:
            owner, heads, width = layer, idx.index_n_heads, idx.index_head_dim
        elif prior is not None and prior.index_source is not None:
            owner, heads, width = prior.index_source, prior.index_heads, prior.index_dim
        else:
            raise ValueError("DSA index reuse requires an earlier producer")
        return AttentionSpec(
            heads=a.n_heads,
            q_rank=a.q_lora_rank,
            qk=a.kv_lora_rank + a.qk_rope_head_dim,
            rope=a.qk_rope_head_dim,
            value=a.kv_lora_rank,
            nope=a.qk_nope_head_dim,
            output=a.v_head_dim,
            mode="full" if owner == layer else "reuse",
            index_source=owner,
            index_heads=heads,
            index_dim=width,
            topk=inner.index_topk,
        )

    hierarchical = hasattr(idx, "mode")
    ratio = a.compress_ratio
    kv_source = index_source = limit = None
    mode = "none"
    if hierarchical and ratio:
        mode = idx.mode.value
        if mode not in ("full", "reindex", "reuse") or (mode == "full") != a.compressor.is_source:
            raise ValueError(f"Unsupported KV/indexer mode at layer {layer}")
        if mode == "full":
            kv_source = layer
        else:
            if prior is None or prior.kv_source is None or prior.ratio != ratio:
                raise ValueError(f"Missing compatible compressed KV source for layer {layer}")
            kv_source = prior.kv_source
            if mode == "reuse":
                index_source, limit = prior.index_source, prior.recipe_candidate_limit
        if mode != "reuse":
            index_source = layer
            pool = idx.inner_indexer
            if mode == "reindex" and pool.candidate_topk_blocks > 0:
                limit = pool.candidate_topk_blocks * pool.candidate_block_size
    elif not hierarchical and ratio > 1:
        kv_source = layer
        if idx:
            mode, index_source = "full", layer
    return AttentionSpec(
        heads=a.n_heads,
        groups=getattr(a, "n_groups", 1),
        q_rank=a.q_lora_rank,
        qk=a.head_dim,
        rope=a.rope.dim if hierarchical else a.rope_head_dim,
        value=a.head_dim,
        window=inner.window_size,
        ratio=ratio,
        mode=mode,
        hierarchical=hierarchical,
        index_heads=idx.num_index_heads if index_source is not None else 0,
        index_dim=idx.index_head_dim if index_source is not None else 0,
        topk=inner.index_topk if index_source is not None else 0,
        kv_source=kv_source,
        index_source=index_source,
        recipe_candidate_limit=limit,
    )


def _describe(cfg: Any, model: Any, fp32: set[str]) -> ModelStructure:
    if cfg.enable_weight_tying:
        raise ValueError("Tied token embeddings are unsupported in static training")
    modules = dict(model.named_modules())
    inventories: list[Counter[str]] = [Counter() for _ in cfg.layers]
    root: dict[str, int] = {}
    root_parameters: list[Parameter] = []
    per_layer: list[list[Parameter]] = [[] for _ in cfg.layers]
    seen = set()
    for path, p in model.named_parameters(remove_duplicate=False):
        if not p.is_meta or id(p) in seen:
            raise ValueError(f"Expected a unique Meta parameter at {path}")
        seen.add(id(p))
        parent, _, leaf = path.rpartition(".")
        owner = modules[parent]
        sharding = getattr(owner, "_sharding_config", None)
        layout = (getattr(sharding, "state_shardings", None) or {}).get(leaf)
        tp_axis = getattr(layout.axis_types.get("tp"), "dim", None) if layout else None
        if not path.startswith("layers."):
            if path not in {
                "tok_embeddings.weight",
                "norm.weight",
                "lm_head.weight",
                "hc_head.hc_fn",
                "hc_head.hc_base",
                "hc_head.hc_scale",
            }:
                raise ValueError(f"Unsupported static parameter {path}")
            root[path] = p.numel()
            root_parameters.append(Parameter(path, tuple(p.shape), tp_axis=tp_axis, fp32=path in fp32))
            continue
        _, number, name = path.split(".", 2)
        counts = inventories[int(number)]
        try:
            role = _role(name, owner, p.ndim, hierarchical=hasattr(cfg, "kv_source_layers"))
        except ValueError as exc:
            raise ValueError(f"Cannot analyze {path}: {exc}") from exc
        if role == "mhc" and type(owner).__name__ == "AscV41HcPre":
            # Only Sinkhorn is fused. The native linear saves the flattened FP32 stream.
            counts["fp32_mhc"] += 1
        if role == "host":
            counts["columns"] = p.shape[1]
            counts["host"] += p.numel()
        else:
            per_layer[int(number)].append(Parameter(name, tuple(p.shape), role or "", tp_axis, path in fp32))
    for path, buf in model.named_buffers():
        if path.endswith(".moe.router.tid2eid"):
            inventories[int(path.split(".")[1])]["table"] = buf.numel() * buf.element_size()

    blocks: list[Block] = []
    for i, (block, counts) in enumerate(zip(cfg.layers, inventories, strict=True)):
        a = _attention(block.attention, blocks)
        if a.hierarchical and a.owns_index:
            selector = modules[f"layers.{i}.attention.indexer.inner_indexer"]
            if type(selector).__name__ == "CPIndexer":
                selector = selector.inner
            if type(selector).__name__ != "AscInnerIndexer" or selector.index_topk != a.topk:
                raise ValueError(f"Unsupported hierarchical selection at layers.{i}")
        moe = getattr(block, "moe", None)
        shared = moe.shared_experts if moe else None
        engram = getattr(block, "engram", None)
        if engram and (not counts["host"] or engram.table.shard_over_efsdp):
            raise ValueError("Static Engram requires an EP-sharded host table")
        params = tuple(sorted(per_layer[i], key=lambda p: p.name))
        matrices = Projections.count(params)
        if (
            not matrices.attention
            or not matrices.ffn
            or bool(matrices.experts) != bool(moe)
            or bool(matrices.indexer) != a.owns_index
        ):
            raise ValueError(f"Incomplete static matrix inventory at layers.{i}")
        blocks.append(
            Block(
                attention=a,
                parameters=params,
                params=sum(p.elements for p in params),
                host_params=counts.pop("host", 0),
                host_columns=counts.pop("columns", 0),
                fp32_mhc_inputs=counts.pop("fp32_mhc", 0),
                hash_table_bytes=counts.pop("table", 0),
                matrices=matrices,
                width=moe.routed_experts.inner_experts.hidden_dim if moe else block.feed_forward.w1.out_features,
                experts=moe.num_experts if moe else 0,
                dispatch_scores=bool(
                    moe and getattr(moe.routed_experts.token_dispatcher, "absorb_router_scores", False)
                ),
                top_k=moe.router.top_k if moe else 0,
                shared_width=shared.w1.out_features if shared else 0,
                engram_width=engram.gate.memory_dim if engram else 0,
            )
        )
    embedding = root.pop("tok_embeddings.weight")
    return ModelStructure(
        dim=cfg.dim,
        vocab_size=cfg.vocab_size,
        streams=getattr(cfg, "hc_mult", 1),
        embedding_params=embedding,
        head_params=sum(root.values()),
        lm_head=root["lm_head.weight"],
        hc_head=root.get("hc_head.hc_fn", 0),
        layers=tuple(blocks),
        root=tuple(sorted(root_parameters, key=lambda p: p.name)),
    )


def from_meta(simulation: SimulationConfig) -> ModelStructure:
    """Use the same registry, overrides and module constructors as training capture."""
    from torchtitan_simulator.config import PRESET_FACTORIES, prepare_config

    name = simulation.config
    if name not in PRESET_FACTORIES or not name.startswith(("deepseek_v3_2_", "deepseek_v4_", "glm5_2_")):
        raise ValueError(f"Unsupported static training preset {name!r}")
    import torch

    with torch.random.fork_rng(devices=[]):
        prepared = prepare_config(simulation)
        cfg = prepared.trainer.model_spec.model
        # init_states loads real token metadata for host tables. Structural analysis
        # needs only constructors and never enters the capture/autograd runtime.
        with torch.device("meta"):
            model = cfg.build()
        from torchtitan_npu.models.deepseek_v4.parallelize import _dsv4_fp32_overrides, parallelize_deepseek_v4

        fp32: set[str] = set()
        if prepared.trainer.model_spec.parallelize_fn is parallelize_deepseek_v4:
            fp32 = set(_dsv4_fp32_overrides(model, prepared.trainer.training))
        return replace(
            _describe(cfg, model, fp32),
            loss_chunks=getattr(prepared.trainer.loss, "num_chunks", 0),
            fsdp_reshard_after_forward=prepared.trainer.parallelism.fsdp_reshard_after_forward,
        )
