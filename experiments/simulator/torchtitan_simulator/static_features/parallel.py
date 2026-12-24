# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Training mesh, stage ownership and local projection sizes, independent of graph capture."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torchtitan_simulator.config import SimulationConfig

    from .attention import Batch
    from .structure import Block, ModelStructure


def stage_config(s: SimulationConfig) -> SimulationConfig:
    """Validate the complete rank first. Native constructors only see a single PP stage's mesh."""
    world, pp, rank = s.world_size, s.pipeline_parallel_degree, s.logical_rank
    if any(type(n) is not int for n in (world, pp, rank)) or not 0 <= rank < world:
        raise ValueError("Expected integer degrees and logical_rank in [0, world_size)")
    if pp < 1 or world % pp:
        raise ValueError("pipeline_parallel_degree must be positive and divide world_size")
    if s.config.startswith("deepseek_v4_1_") and s.tensor_parallel_degree != 1:
        raise ValueError("DeepSeek V4.1 requires tensor_parallel_degree=1")
    stage = replace(s, pipeline_parallel_degree=1, world_size=world // pp, logical_rank=rank % (world // pp))
    stage.validate()
    return stage


@dataclass(frozen=True)
class Mesh:
    replicas: int
    shard: int
    tp: int
    cp: int
    ep: int
    pp: int
    batch: int
    ga: int

    @classmethod
    def resolve(cls, s: SimulationConfig, g: ModelStructure) -> Mesh:
        tp, cp = s.tensor_parallel_degree, s.context_parallel_degree
        pp, ep = s.pipeline_parallel_degree, s.expert_parallel_degree
        dp = s.world_size // (pp * tp * cp)
        batch = s.local_batch_size or 1
        global_batch = s.global_batch_size or batch * dp
        if global_batch % (batch * dp):
            raise ValueError("global_batch_size must be a multiple of local_batch_size * data_parallel_degree")
        if pp > len(g.layers):
            raise ValueError("pipeline_parallel_degree cannot exceed the number of decoder layers")
        if cp > 1 and not g.dsa and batch != 1:
            raise ValueError("DeepSeek V4/V4.1 context parallelism requires local_batch_size=1")
        if s.seq_len % (cp * tp):
            raise ValueError("seq_len must be divisible by CP * TP for sequence parallelism")
        if g.vocab_size % tp:
            raise ValueError("vocab_size must be divisible by tensor_parallel_degree")
        for block in g.layers:
            a = block.attention
            if block.experts % ep:
                raise ValueError("Routed experts must divide evenly across the expert parallel ranks")
            if a.ratio and (g.hierarchical or cp > 1) and (s.seq_len // cp) % a.ratio:
                raise ValueError("CP-local seq_len must be divisible by the native compressor ratio")
            if a.heads % tp or (a.index_heads if g.dsa else a.groups) % tp:
                raise ValueError("Attention heads and output groups or DSA index heads must be divisible by TP")
            if block.shared_width % tp or ((not block.experts or ep == 1) and block.width % tp):
                raise ValueError("Sharded FFN intermediate widths must be divisible by TP")
        replicas = s.data_parallel_replicate_degree
        return cls(replicas, dp // replicas, tp, cp, ep, pp, batch, global_batch // (batch * dp))

    @property
    def dp(self) -> int:
        return self.replicas * self.shard

    @property
    def fsdp(self) -> int:
        return self.shard * self.cp

    @property
    def expert_fsdp(self) -> int:
        # Without EP, the routed FFNs use TP and the same FSDP group as dense weights.
        return self.fsdp * self.tp // self.ep if self.ep > 1 else self.fsdp

    def local_experts(self, total: int) -> int:
        return total // (self.ep if self.ep > 1 else self.tp)

    def persistent(self, dense: int, experts: int) -> int:
        # EP * EFSDP == TP * FSDP. Round once for the logical parameter budget.
        return (dense + experts // self.tp + self.fsdp - 1) // self.fsdp

    def stages(self, depth: int) -> list[range]:
        width, extra = divmod(depth, self.pp)
        edges = [i * width + min(i, extra) for i in range(self.pp + 1)]
        return [range(edges[i], edges[i + 1]) for i in range(self.pp)]


def _local_block(block: Block, dim: int, mesh: Mesh) -> Block:
    a, m, tp = block.attention, block.matrices, mesh.tp
    # wq_a and the shared KV projection stay replicated. wo_a/wo_b, wq_b,
    # the absorbed MLA matrices and the per-head sinks belong to local heads.
    replicated = dim * (a.q_rank + a.qk)
    attention = replicated + (m.attention - replicated) // tp
    index_q = a.q_rank * a.index_heads * a.index_dim if a.nope and a.owns_index else 0
    router = dim * block.experts
    sink = 0 if a.nope else a.heads
    sharded = m.attention - replicated + m.absorption + sink + index_q + m.ffn - router
    # Leave the routed inventory global for the EP/EFSDP overlay. A replicated
    # router consumes sequence-sharded rows when EP dispatch is enabled.
    projections = replace(
        m,
        attention=attention,
        absorption=m.absorption // tp,
        indexer=m.indexer - index_q + index_q // tp,
        ffn=(m.ffn - router) // tp + (router // tp if mesh.ep > 1 else router),
    )
    return replace(
        block,
        attention=replace(a, heads=a.heads // tp),
        matrices=projections,
        params=block.params - sharded + sharded // tp,
    )


def tensor_partition(g: ModelStructure, mesh: Mesh) -> ModelStructure:
    if mesh.tp == 1:
        return g
    return replace(
        g,
        embedding_params=g.embedding_params // mesh.tp,
        head_params=g.head_params - g.lm_head + g.lm_head // mesh.tp,
        lm_head=g.lm_head // mesh.tp,
        layers=tuple(_local_block(block, g.dim, mesh) for block in g.layers),
    )


@dataclass(frozen=True)
class Stage:
    model: ModelStructure  # TP-local projections, global layer numbers and routed expert counts.
    mesh: Mesh
    batch: Batch
    index: int
    indices: range

    @property
    def live(self) -> int:
        return min(self.mesh.ga, self.mesh.pp - self.index)

    @property
    def keep_weights(self) -> bool:
        # TorchTitan distributed/fsdp.py: default avoids resharding within PP.
        policy = self.model.fsdp_reshard_after_forward
        return policy == "never" or (policy == "default" and self.mesh.pp > 1)

    @property
    def embedding(self) -> int:
        return self.model.embedding_params if self.index == 0 else 0

    @property
    def head(self) -> int:
        return self.model.head_params if self.index + 1 == self.mesh.pp else 0

    @property
    def experts(self) -> int:
        return sum(self.model.layers[i].matrices.experts for i in self.indices)

    @property
    def dense(self) -> int:
        return self.embedding + self.head + sum(self.model.layers[i].params for i in self.indices) - self.experts

    def shared(self, edge: int) -> tuple[int, int]:
        """Extra forward and gradient bytes carried across a cut before layer edge."""
        if edge == 0 or edge == len(self.model.layers):
            return 0, 0
        a, b = self.model.layers[edge].attention, self.batch
        # V4.1 threads the differentiable FP32 pre_mix across every cut.
        values = b.tokens * self.model.streams * 4 if a.hierarchical else 0
        indices = 0
        if a.kv_source is not None and a.kv_source < edge:
            values += b.tokens * b.cp // a.ratio * (a.qk + a.index_dim) * b.element_bytes
        if a.index_source is not None and a.index_source < edge:
            indices = b.tokens * a.topk * 4
            if a.hierarchical:
                values += indices  # FP32 scores, in addition to int32 indices.
        return values + indices, values
