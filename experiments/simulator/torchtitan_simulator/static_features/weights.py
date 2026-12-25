# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-tensor FSDP capacities shared by communication and memory accounting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .parallel import Stage
    from .structure import Parameter


@dataclass
class Group:
    degree: int
    elements: int = 0
    padded: int = 0
    logical_bytes: int = 0
    gather_bytes: int = 0
    replicated_bytes: int = 0
    fp32_extra_bytes: int = 0
    ffn_gradient_bytes: int = 0

    @property
    def local(self) -> int:
        return self.padded // self.degree

    @property
    def gathered(self) -> int:
        return self.gather_bytes if self.degree > 1 else 0

    def add(self, p: Parameter, stage: Stage) -> None:
        mesh = stage.mesh
        elements, extent = p.elements, p.shape[0]
        dtype = 4 if p.fp32 else stage.batch.element_bytes
        if p.role == "experts":
            elements = mesh.local_experts(elements)
            # TorchTitan switches to Shard(1) when there are fewer experts
            # than ranks in the combined expert and data sharding mesh.
            axis = int(self.degree * mesh.ep > p.shape[0])
            extent = p.shape[axis]
            if mesh.ep > 1 and axis == 0:
                extent //= mesh.ep
            if mesh.ep == 1 and p.tp_axis == axis:
                extent //= mesh.tp
        elif p.tp_axis is None:
            self.replicated_bytes += elements * dtype
        if p.role in ("experts", "ffn"):
            self.ffn_gradient_bytes += elements * dtype
        padding = (-extent % self.degree) * (elements // extent)
        self.elements += elements
        self.logical_bytes += elements * dtype
        self.padded += elements + padding
        self.gather_bytes += (elements + padding) * dtype
        self.fp32_extra_bytes += (elements + padding) * (dtype - stage.batch.element_bytes)


@dataclass
class Unit:
    dense: Group
    experts: Group

    @property
    def gathered(self) -> int:
        return self.dense.gathered + self.experts.gathered

    @property
    def local(self) -> int:
        return self.dense.local + self.experts.local

    @property
    def full(self) -> int:
        return self.dense.padded + self.experts.padded

    @property
    def ffn_gradients(self) -> int:
        return self.dense.ffn_gradient_bytes + self.experts.ffn_gradient_bytes

    @property
    def reduction_elements(self) -> int:
        return sum(g.padded for g in (self.dense, self.experts) if g.degree > 1)


@dataclass
class StageWeights:
    embedding: Unit
    head: Unit
    separate_head_bytes: int
    layers: list[Unit] = field(default_factory=list)

    @property
    def units(self) -> list[Unit]:
        return [self.embedding, *self.layers, self.head]


def weight_layout(stage: Stage) -> StageWeights:
    def unit(params: Iterable[Parameter]) -> Unit:
        result = Unit(Group(stage.mesh.fsdp), Group(stage.mesh.expert_fsdp))
        for p in params:
            group = result.experts if p.role == "experts" and stage.mesh.ep > 1 else result.dense
            group.add(p, stage)
        return result

    root = stage.model.root
    return StageWeights(
        unit(p for p in root if stage.embedding and p.name == "tok_embeddings.weight"),
        unit(p for p in root if stage.head and p.name != "tok_embeddings.weight"),
        unit(p for p in root if stage.head and p.name.startswith("hc_head.")).dense.gather_bytes,
        [unit(stage.model.layers[i].parameters) for i in stage.indices],
    )
