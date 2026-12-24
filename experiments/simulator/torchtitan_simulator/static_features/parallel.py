# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Training mesh, stage ownership and local projection sizes, independent of graph capture."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING

from .structure import Projections
from .weights import StageWeights, weight_layout

if TYPE_CHECKING:
    from torchtitan_simulator.config import SimulationConfig

    from .attention import Batch
    from .structure import Block, ModelStructure, Parameter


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

    def stages(self, depth: int) -> list[range]:
        width, extra = divmod(depth, self.pp)
        edges = [i * width + min(i, extra) for i in range(self.pp + 1)]
        return [range(edges[i], edges[i + 1]) for i in range(self.pp)]


def _partition(p: Parameter, tp: int) -> Parameter:
    # Expert matrices stay global until EP or expert TP is applied by weight_layout.
    if p.tp_axis is None or p.role == "experts":
        return p
    shape = list(p.shape)
    if shape[p.tp_axis] % tp:
        raise ValueError(f"{p.name} axis {p.tp_axis} is not divisible by tensor_parallel_degree")
    shape[p.tp_axis] //= tp
    return replace(p, shape=tuple(shape))


def _local_block(block: Block, mesh: Mesh) -> Block:
    params = tuple(_partition(p, mesh.tp) for p in block.parameters)
    projections = Projections.count(params)
    # Under EP the replicated router only receives the sequence-local rows.
    if mesh.ep > 1 and block.experts:
        router = sum(p.elements for p in params if p.name.startswith("moe.router."))
        projections = replace(projections, ffn=projections.ffn - router + router // mesh.tp)
    return replace(
        block,
        attention=replace(block.attention, heads=block.attention.heads // mesh.tp),
        parameters=params,
        matrices=projections,
        params=sum(p.elements for p in params),
    )


def tensor_partition(g: ModelStructure, mesh: Mesh) -> ModelStructure:
    if mesh.tp == 1:
        return g
    root = tuple(_partition(p, mesh.tp) for p in g.root)
    embedding = sum(p.elements for p in root if p.name == "tok_embeddings.weight")
    return replace(
        g,
        root=root,
        embedding_params=embedding,
        head_params=sum(p.elements for p in root) - embedding,
        lm_head=g.lm_head // mesh.tp,
        layers=tuple(_local_block(block, mesh) for block in g.layers),
    )


@dataclass(frozen=True)
class Stage:
    model: ModelStructure  # TP-local projections, global layer numbers and routed expert counts.
    mesh: Mesh
    batch: Batch
    index: int
    indices: range

    @cached_property
    def weights(self) -> StageWeights:
        return weight_layout(self)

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
