# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Resolve the installed, dependency-free native geometry declarations."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from runpy import run_path
from typing import TYPE_CHECKING, cast

from torchtitan_simulator.config import PRESET_FACTORIES
from torchtitan_simulator.model_overrides import ModelOverrides, dsa_geometry_changes, resolve_geometry_overrides

from .structure import AttentionSpec, Block, ModelStructure, Parameter, Projections

if TYPE_CHECKING:
    from collections.abc import Callable

    from torchtitan_npu.models.deepseek_v3_2.geometry import DsaBuildOptions, DsaGeometry


@dataclass(frozen=True)
class V4Geometry:
    dim: int
    n_layers: int
    vocab_size: int
    n_heads: int
    head_dim: int
    rope_head_dim: int
    q_lora_rank: int
    o_lora_rank: int
    n_groups: int
    compress_ratios: tuple[int, ...]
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


@cache
def _dsa_factory(path: Path) -> Callable[[str], tuple[DsaGeometry, DsaBuildOptions]]:
    # A normal submodule import runs the NPU patches in torchtitan_npu.__init__.
    # Load only this fixed stdlib-only declaration file from the installed distribution.
    if not path.is_file():
        raise ValueError("Install torchtitan-npu with native DSA geometry")
    factory = run_path(str(path)).get("dsa_preset")
    if not callable(factory):
        raise ValueError("Install a matching torchtitan-npu with dsa_preset")
    return cast("Callable[[str], tuple[DsaGeometry, DsaBuildOptions]]", factory)


def _resolve_geometry(name: str, overrides: ModelOverrides | None) -> V4Geometry | DsaGeometry:
    spec = find_spec("torchtitan_npu")
    if spec is None or spec.origin is None:
        raise ValueError("Install torchtitan-npu for native training geometry")
    root = Path(spec.origin).parent / "models"
    factory = PRESET_FACTORIES.get(name, "")
    if factory.startswith(("torchtitan_npu.models.deepseek_v3_2.", "torchtitan_npu.models.glm5_2.")):
        preset = factory.rsplit(".", 1)[-1]
        geometry, options = _dsa_factory(root / "deepseek_v3_2/geometry.py")(preset)
        if overrides is not None:
            changes = dsa_geometry_changes(overrides, asdict(geometry), model_name=name)
            geometry = geometry.with_overrides(**changes)
        if geometry.n_dense_layers < geometry.n_layers:
            options.validate_router(geometry)
        return geometry

    path = root / "deepseek_v4/geometry.json"
    if not path.is_file():
        raise ValueError("Install a matching torchtitan-npu with native DeepSeek V4 geometry")
    catalog = json.loads(path.read_text())
    if name not in catalog:
        raise ValueError(
            f"Unsupported static training preset {name!r} for source='config'. "
            "Use source='meta' for registered V4.1 text or V4 Pro 20T presets."
        )
    values = catalog[name]
    if overrides is not None:
        values = resolve_geometry_overrides(values, overrides)
    values["compress_ratios"] = tuple(values["compress_ratios"])
    return V4Geometry(**{f.name: values[f.name] for f in fields(V4Geometry)})


def _compressed(g: V4Geometry, i: int, params: list[Parameter]) -> AttentionSpec:
    ratio = g.compress_ratios[i]
    hd, q, heads = g.head_dim, g.q_lora_rank, g.n_heads
    groups, rank = g.n_groups, g.o_lora_rank
    params.extend(
        (
            Parameter("attention.attn_sink", (heads,), tp_axis=0, fp32=True),
            Parameter("attention.wkv.weight", (hd, g.dim), "attention"),
            Parameter("attention.kv_norm.weight", (hd,)),
            Parameter("attention.wq_b.weight", (heads * hd, q), "attention", 0),
            Parameter("attention.wo_a.weight", (groups * rank, heads * hd // groups), "attention", 0),
            Parameter("attention.wo_b.weight", (g.dim, groups * rank), "attention", 1),
        )
    )
    mix = (2 + g.hc_mult) * g.hc_mult
    for prefix in ("hc_attn_pre", "hc_ffn_pre"):
        params.extend(
            (
                Parameter(f"{prefix}.hc_fn", (mix, g.hc_mult * g.dim), "mhc", fp32=True),
                Parameter(f"{prefix}.hc_scale", (3,), fp32=True),
                Parameter(f"{prefix}.hc_base", (mix,), fp32=True),
            )
        )

    def compressor(prefix: str, width: int, role: str) -> None:
        rows = width * (2 if ratio == 4 else 1)
        params.extend(
            (
                Parameter(f"{prefix}.ape", (ratio, rows), fp32=True),
                Parameter(f"{prefix}.wkv.weight", (rows, g.dim), role),
                Parameter(f"{prefix}.wgate.weight", (rows, g.dim), role),
                Parameter(f"{prefix}.norm.weight", (width,)),
            )
        )

    if ratio > 1:
        compressor("attention.compressor", hd, "compressor")
    if ratio == 4:
        compressor("attention.indexer.compressor", g.index_head_dim, "index_compressor")
    return AttentionSpec(
        heads=heads,
        groups=groups,
        q_rank=q,
        qk=hd,
        rope=g.rope_head_dim,
        value=hd,
        window=g.window_size,
        ratio=ratio,
        index_heads=g.index_n_heads if ratio == 4 else 0,
        index_dim=g.index_head_dim if ratio == 4 else 0,
        topk=g.index_topk if ratio == 4 else 0,
        mode="full" if ratio == 4 else "none",
        kv_source=i if ratio > 1 else None,
        index_source=i if ratio == 4 else None,
    )


def _sparse(g: DsaGeometry, i: int, owner: int, params: list[Parameter]) -> AttentionSpec:
    q, kv, rope = g.q_lora_rank, g.kv_lora_rank, g.qk_rope_head_dim
    h, d = g.n_heads, g.dim
    params.extend(
        (
            Parameter("attention.wkv_a.weight", (kv + rope, d), "attention"),
            Parameter("attention.kv_norm.weight", (kv,)),
            Parameter("attention.wq_b.weight", (h * (g.qk_nope_head_dim + rope), q), "attention", 0),
            Parameter("attention.wo.weight", (d, h * g.v_head_dim), "attention", 1),
            Parameter("attention.w_uk.weight", (h * kv, g.qk_nope_head_dim), "absorption", 0),
            Parameter("attention.w_uv.weight", (h * g.v_head_dim, kv), "absorption", 0),
        )
    )
    if owner == i:
        params.extend(
            (
                Parameter("attention.indexer.wk.weight", (g.index_head_dim, d), "indexer"),
                Parameter("attention.indexer.k_norm.weight", (g.index_head_dim,)),
                Parameter("attention.indexer.k_norm.bias", (g.index_head_dim,)),
            )
        )
    return AttentionSpec(
        heads=h,
        q_rank=q,
        qk=kv + rope,
        rope=rope,
        value=kv,
        nope=g.qk_nope_head_dim,
        output=g.v_head_dim,
        index_heads=g.index_n_heads,
        index_dim=g.index_head_dim,
        topk=g.index_topk,
        mode="full" if owner == i else "reuse",
        index_source=owner,
    )


def from_config(name: str, overrides: ModelOverrides | None, *, ep: int = 1) -> ModelStructure:
    """Expand the torch-free geometry into the same parameter inventory as the native modules."""
    g = _resolve_geometry(name, overrides)
    blocks = []
    owner = 0
    d = g.dim
    for i in range(g.n_layers):
        params = [
            Parameter("attention.wq_a.weight", (g.q_lora_rank, d), "attention"),
            Parameter("attention.q_norm.weight", (g.q_lora_rank,)),
            Parameter("attention_norm.weight", (d,)),
            Parameter("ffn_norm.weight", (d,)),
        ]
        table = 0
        if isinstance(g, V4Geometry):
            spec = _compressed(g, i, params)
            if i < g.n_hash_layers:
                table = g.vocab_size * g.top_k * 8
        else:
            if g.owns_index(i):
                owner = i
            spec = _sparse(g, i, owner, params)
        if spec.owns_index:
            params.extend(
                (
                    Parameter(
                        "attention.indexer.wq_b.weight",
                        (spec.index_heads * spec.index_dim, spec.q_rank),
                        "indexer",
                        0 if spec.nope else None,
                    ),
                    Parameter("attention.indexer.weights_proj.weight", (spec.index_heads, d), "indexer"),
                )
            )
        if not isinstance(g, V4Geometry) and i < g.n_dense_layers:
            width, shared, experts, top_k = g.inter_dim, 0, 0, 0
        else:
            width, shared = g.moe_inter_dim, g.moe_inter_dim * g.num_shared_experts
            experts, top_k = g.num_experts, g.top_k
            params.append(Parameter("moe.router.gate.weight", (experts, d), "ffn", fp32=isinstance(g, V4Geometry)))
            for leaf, axis in (("w1_EFD", 1), ("w2_EDF", 2), ("w3_EFD", 1)):
                dims = (experts, width, d) if axis == 1 else (experts, d, width)
                params.append(
                    Parameter(f"moe.routed_experts.inner_experts.{leaf}", dims, "experts", axis if ep == 1 else None)
                )
        intermediate = shared if experts else width
        if intermediate:
            prefix = "moe.shared_experts" if experts else "feed_forward"
            for proj, axis in (("w1", 0), ("w2", 1), ("w3", 0)):
                shape = (d, intermediate) if axis else (intermediate, d)
                params.append(Parameter(f"{prefix}.{proj}.weight", shape, "ffn", axis))
        inventory = tuple(sorted(params, key=lambda p: p.name))
        blocks.append(
            Block(
                attention=spec,
                parameters=inventory,
                matrices=Projections.count(inventory),
                params=sum(p.elements for p in inventory),
                width=width,
                experts=experts,
                shared_width=shared,
                top_k=top_k,
                hash_table_bytes=table,
                dispatch_scores=bool(experts),
            )
        )
    head = d * g.vocab_size
    streams = g.hc_mult if isinstance(g, V4Geometry) else 1
    hc_head = streams**2 * d if isinstance(g, V4Geometry) else 0
    root = [
        Parameter("tok_embeddings.weight", (g.vocab_size, d), tp_axis=0),
        Parameter("lm_head.weight", (g.vocab_size, d), tp_axis=0),
        Parameter("norm.weight", (d,)),
    ]
    if hc_head:
        root.extend(
            (
                Parameter("hc_head.hc_fn", (streams, streams * d), fp32=True),
                Parameter("hc_head.hc_base", (streams,), fp32=True),
                Parameter("hc_head.hc_scale", (1,), fp32=True),
            )
        )
    return ModelStructure(
        dim=d,
        vocab_size=g.vocab_size,
        streams=streams,
        embedding_params=head,
        head_params=sum(p.elements for p in root) - head,
        lm_head=head,
        hc_head=hc_head,
        layers=tuple(blocks),
        root=tuple(sorted(root, key=lambda p: p.name)),
        fsdp_reshard_after_forward="always" if isinstance(g, V4Geometry) else "default",
    )
