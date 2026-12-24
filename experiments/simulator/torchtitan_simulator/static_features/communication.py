# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Logical off-rank tensor payloads. All numbers are bytes per optimizer step."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .parallel import Stage


def _remote(size: int, group: int) -> int:
    """One ring gather/scatter or a balanced personalized exchange, excluding self."""
    return size * (group - 1) // group


@dataclass
class Traffic:
    send: Counter[str] = field(default_factory=Counter)
    receive: Counter[str] = field(default_factory=Counter)

    def add(self, name: str, send: int, receive: int | None = None) -> None:
        self.send[name] += send
        self.receive[name] += send if receive is None else receive


def _weights(out: Traffic, stage: Stage, reduce_bytes: int) -> None:
    mesh, b = stage.mesh, stage.batch

    def group(name: str, params: int, degree: int, kept: int = 0) -> None:
        # The PP estimate treats GA microbatches as a single pipeline
        # schedule with a final REDUCE_GRAD. Ordinary training syncs each backward.
        syncs = 1 if mesh.pp > 1 else mesh.ga
        forward = _remote(params * b.element_bytes, degree)
        if stage.keep_weights:
            # The pipeline keeps gathered weights through the schedule.
            gathers = forward
        else:
            backward = _remote((params - kept) * b.element_bytes, degree)
            gathers = (forward + backward) * mesh.ga
        grad = params * reduce_bytes
        out.add(f"{name}.all_gather", gathers)
        out.add(f"{name}.reduce_scatter", _remote(grad, degree) * syncs)
        out.add("dp.all_reduce", 2 * _remote(grad // degree, mesh.replicas) * syncs)

    # V4 uses "always". The default FSDP policy keeps the last norm/head group.
    kept = stage.head if stage.model.fsdp_reshard_after_forward != "always" else 0
    experts = mesh.local_experts(stage.experts)
    if mesh.ep == 1:
        group("fsdp", stage.dense + experts, mesh.fsdp, kept)
    else:
        group("fsdp", stage.dense, mesh.fsdp, kept)
        group("expert_fsdp", experts, mesh.expert_fsdp)


def _pipeline(out: Traffic, stage: Stage) -> None:
    b, mesh, g = stage.batch, stage.mesh, stage.model
    hidden = b.tokens // mesh.tp * g.streams * g.dim * b.element_bytes

    def link(edge: int, sending: bool) -> None:
        fwd, grad = stage.shared(edge)
        forward = (hidden + fwd) * mesh.ga
        backward = (hidden + grad) * mesh.ga
        out.add("pp.activations", forward if sending else 0, 0 if sending else forward)
        out.add("pp.gradients", 0 if sending else backward, backward if sending else 0)

    if stage.index:
        link(stage.indices.start, False)
    if stage.index + 1 < mesh.pp:
        link(stage.indices.stop, True)


def _context(out: Traffic, stage: Stage, i: int, forwards: int) -> None:
    b, mesh = stage.batch, stage.mesh
    a = stage.model.layers[i].attention
    # All CP ranks contribute their local slab. Autograd returns a reduce-scatter.
    if a.nope:
        width = a.qk + (a.index_dim if a.owns_index else 0)
        gathered = b.tokens * width
    elif a.kv_source == i:
        gathered = b.tokens // a.ratio * (a.qk + a.index_dim)
    else:
        gathered = 0
    volume = gathered * b.element_bytes * (mesh.cp - 1)
    out.add("cp.all_gather", volume * forwards)
    out.add("cp.reduce_scatter", volume * mesh.ga)
    if a.nope:
        return

    # Contiguous queries may need keys from more than one preceding slab.
    def exchange(name: str, sent: int, received: int) -> None:
        out.add(name, sent * forwards + received * mesh.ga, received * forwards + sent * mesh.ga)

    after = b.seq * (mesh.cp - 1) - b.offset
    key = b.size * a.qk * b.element_bytes
    exchange("cp.window", min(after, a.window - 1) * key, min(b.offset, a.window - 1) * key)
    if a.ratio == 4 and not a.hierarchical:
        # Both V4 compressors take a four-token overlap from the preceding rank.
        # The indexer takes x.detach(), so only the main path returns dX.
        carry = 4 * b.size * stage.model.dim * b.element_bytes
        sent, received = carry if after else 0, carry if b.offset else 0
        out.add("cp.compressor", 2 * sent * forwards + received * mesh.ga, 2 * received * forwards + sent * mesh.ga)


def _experts(out: Traffic, stage: Stage, i: int, forwards: int) -> None:
    b, mesh = stage.batch, stage.mesh
    block = stage.model.layers[i]
    rows = b.tokens // mesh.tp * block.top_k
    volume = _remote(rows * stage.model.dim * b.element_bytes, mesh.ep)
    # Each assignment dispatches a hidden state and combines one result.
    out.add("ep.all_to_all", 2 * volume * (forwards + mesh.ga))
    if block.host_params:
        # Upper estimate before lookup.py deduplicates row IDs. int64 IDs,
        # FP32 host rows and FP32 sparse gradients. Exclude split-count metadata.
        lookups = b.tokens * block.engram_width // block.host_columns
        ids = _remote(lookups * 8, mesh.ep)
        rows = _remote(lookups * block.host_columns * 4, mesh.ep)
        out.add("ep.engram", (ids + rows) * forwards + rows * mesh.ga)
        # The host table is sharded only on EP. Sparse gradients are
        # all-gathered across copies of the same shard before gradient clipping.
        replicas = mesh.expert_fsdp * mesh.replicas
        out.add("dp.engram_all_gather", lookups * (8 + 4 * block.host_columns) * mesh.ga * (replicas - 1))


def traffic(stage: Stage, reduce_bytes: int, replay: bool) -> Traffic:
    out = Traffic()
    b, mesh, g = stage.batch, stage.mesh, stage.model
    forwards = mesh.ga * (1 + int(replay))
    _weights(out, stage, reduce_bytes)
    _pipeline(out, stage)
    # Sequence-parallel boundaries gather the hidden state and scatter the
    # projection result. Embedding and loss each have just one boundary.
    hidden = _remote(b.tokens * g.dim * b.element_bytes, mesh.tp)
    edges = int(bool(stage.embedding)) + int(bool(stage.head))
    out.add("tp.all_gather", edges * hidden * mesh.ga)
    out.add("tp.reduce_scatter", edges * hidden * mesh.ga)
    for i in stage.indices:
        block = g.layers[i]
        a = block.attention
        # Without EP the shared and routed FFNs reuse the same gathered
        # input, but each partial output is scattered before the residual add.
        inputs = 1 + int(not block.experts or mesh.ep == 1 or bool(block.shared_width))
        outputs = inputs + int(bool(block.experts and mesh.ep == 1 and block.shared_width))
        out.add("tp.all_gather", hidden * (inputs * forwards + outputs * mesh.ga))
        out.add("tp.reduce_scatter", hidden * (outputs * forwards + inputs * mesh.ga))
        if a.nope and a.owns_index:
            query = _remote(b.tokens * a.index_heads * a.index_dim * b.element_bytes, mesh.tp)
            out.add("tp.index_all_gather", query * forwards)
            out.add("tp.index_reduce_scatter", query * mesh.ga)
        if mesh.cp > 1:
            _context(out, stage, i, forwards)
        if mesh.ep > 1 or block.host_params:
            _experts(out, stage, i, forwards)
    return out
