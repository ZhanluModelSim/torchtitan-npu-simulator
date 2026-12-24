# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Resolve the installed, dependency-free native geometry declarations."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from runpy import run_path
from typing import TYPE_CHECKING, cast

from torchtitan_simulator.config import PRESET_FACTORIES
from torchtitan_simulator.model_overrides import ModelOverrides, dsa_geometry_changes, resolve_geometry_overrides

from .structure import AttentionSpec, Block, ModelStructure, Projections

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


def _compressed(g: V4Geometry, i: int) -> tuple[AttentionSpec, Projections, int]:
    ratio = g.compress_ratios[i]
    hd, q, heads = g.head_dim, g.q_lora_rank, g.n_heads
    attention = g.dim * (q + hd) + heads * hd * (q + g.o_lora_rank) + g.n_groups * g.o_lora_rank * g.dim
    # Overlapping windows double both CSA compressor output widths.
    pool = (2 * hd if ratio == 4 else hd) if ratio > 1 else 0
    idx = 2 * g.index_head_dim if ratio == 4 else 0
    indexer = (q * g.index_head_dim + g.dim) * g.index_n_heads if ratio == 4 else 0
    spec = AttentionSpec(
        heads=heads,
        groups=g.n_groups,
        q_rank=q,
        qk=hd,
        value=hd,
        window=g.window_size,
        ratio=ratio,
        index_heads=g.index_n_heads if idx else 0,
        index_dim=g.index_head_dim if idx else 0,
        topk=g.index_topk if idx else 0,
        mode="full" if idx else "none",
        kv_source=i if pool else None,
        index_source=i if idx else None,
    )
    extra = q + hd + heads + (hd if pool else 0) + (g.index_head_dim if idx else 0) + ratio * (pool + idx)
    mix = (2 + g.hc_mult) * g.hc_mult
    weights = Projections(
        attention=attention,
        ffn=0,
        compressor=2 * g.dim * (pool + idx),
        indexer=indexer,
        mhc=2 * mix * g.hc_mult * g.dim,
    )
    return spec, weights, extra + 2 * (mix + 3)


def _sparse(g: DsaGeometry, i: int, owner: int) -> tuple[AttentionSpec, Projections, int]:
    q, kv, rope = g.q_lora_rank, g.kv_lora_rank, g.qk_rope_head_dim
    h, d = g.n_heads, g.dim
    spec = AttentionSpec(
        heads=h,
        q_rank=q,
        qk=kv + rope,
        value=kv,
        nope=g.qk_nope_head_dim,
        output=g.v_head_dim,
        index_heads=g.index_n_heads,
        index_dim=g.index_head_dim,
        topk=g.index_topk,
        mode="full" if owner == i else "reuse",
        index_source=owner,
    )
    indexer = q * g.index_n_heads * g.index_head_dim + d * (g.index_head_dim + g.index_n_heads)
    weights = Projections(
        attention=d * q + q * h * (g.qk_nope_head_dim + rope) + d * (kv + rope) + h * g.v_head_dim * d,
        ffn=0,
        absorption=h * kv * (g.qk_nope_head_dim + g.v_head_dim),
        indexer=indexer if owner == i else 0,
    )
    return spec, weights, q + kv + (2 * g.index_head_dim if owner == i else 0)


def from_config(name: str, overrides: ModelOverrides | None) -> ModelStructure:
    """Project lightweight native declarations into the same structure as the Meta traversal."""
    g = _resolve_geometry(name, overrides)
    blocks = []
    owner = 0
    for i in range(g.n_layers):
        table = 0
        if isinstance(g, V4Geometry):
            spec, weights, extra = _compressed(g, i)
            if i < g.n_hash_layers:
                table = g.vocab_size * g.top_k * 8
        else:
            if g.owns_index(i):
                owner = i
            spec, weights, extra = _sparse(g, i, owner)
        if not isinstance(g, V4Geometry) and i < g.n_dense_layers:
            width, shared, experts, top_k = g.inter_dim, 0, 0, 0
            ffn = 3 * g.dim * width
        else:
            width, shared = g.moe_inter_dim, g.moe_inter_dim * g.num_shared_experts
            experts, top_k = g.num_experts, g.top_k
            ffn = g.dim * (experts + 3 * shared)
        weights = replace(weights, ffn=ffn, experts=3 * g.dim * width * experts)
        params = sum(asdict(weights).values()) + extra + 2 * g.dim
        blocks.append(
            Block(
                attention=spec,
                matrices=weights,
                params=params,
                width=width,
                experts=experts,
                shared_width=shared,
                top_k=top_k,
                hash_table_bytes=table,
            )
        )
    head = g.dim * g.vocab_size
    streams = g.hc_mult if isinstance(g, V4Geometry) else 1
    hc_head = streams**2 * g.dim if isinstance(g, V4Geometry) else 0
    return ModelStructure(
        dim=g.dim,
        vocab_size=g.vocab_size,
        streams=streams,
        embedding_params=head,
        head_params=head + g.dim + (hc_head + streams + 1 if hc_head else 0),
        lm_head=head,
        hc_head=hc_head,
        layers=tuple(blocks),
        fsdp_reshard_after_forward="always" if isinstance(g, V4Geometry) else "default",
    )
