# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Resolve opaque framework ProcessGroup names to parallel-dimension names."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from torchtitan_simulator.capture.comm_events import CommEvent
    from torchtitan_simulator.rank_table import RankTable


_DIMENSION_ALIASES = {
    "dp_shard": "fsdp",
    "efsdp": "fsdp",
}

_MODEL_COMMUNICATION_DIMENSIONS = {
    "pp",
    "dp_replicate",
    "dp_shard",
    "fsdp",
    "cp",
    "tp",
    "ep",
    "efsdp",
    "etp",
}

_DIMENSION_PRIMITIVES = {
    "pp": {"p2p_send", "p2p_recv"},
    "dp_replicate": {"allreduce"},
    "fsdp": {"allgather", "reduce_scatter"},
    "cp": {"allgather", "all_to_all", "p2p_send", "p2p_recv"},
    "tp": {"allgather", "allreduce", "reduce_scatter", "all_to_all"},
    "ep": {"all_to_all"},
    "etp": {"allgather", "allreduce", "reduce_scatter", "all_to_all"},
}


def _semantic_dimension(dimension: str) -> str:
    return _DIMENSION_ALIASES.get(dimension, dimension)


class CommGroupResolver:
    """Compare only the observed rank's row, preserving its process-group order."""

    def __init__(self, rank_table: RankTable, *, capture_rank: int) -> None:
        if not 0 <= capture_rank < rank_table.world_size:
            raise ValueError("Capture rank is outside the logical world")
        self._capture_rank = capture_rank
        self._warned: set[tuple[str, str, str]] = set()
        self._by_name = rank_table.dim_by_group_name
        self._verified: dict[tuple[str, str], tuple[Sequence[int], str]] = {}
        self._rows: dict[str, np.ndarray] = {}
        rows: dict[int, np.ndarray] = {}
        for key, matrix in rank_table.groups.items():
            if id(matrix) not in rows:
                locations = np.flatnonzero(matrix == capture_rank)
                if locations.size != 1:
                    continue
                rows[id(matrix)] = matrix[int(locations[0]) // matrix.shape[1]]
            self._rows[key] = rows[id(matrix)]

    def resolve(self, event: CommEvent) -> None:
        raw = event.raw_group_name or event.group_name
        event.raw_group_name = raw
        role = event.callsite_dimension
        event.comm_dim = event.group_name = _semantic_dimension(role or self._by_name.get(raw, raw))
        event.group_key = None
        if event.comm_primitive.startswith("p2p"):
            return
        if len(event.comm_ranks) != 1:
            self._warn_unbound(event, "missing or ambiguous observed group")
            return
        observed = event.comm_ranks[0]
        if len(observed) != event.world_size:
            self._warn_unbound(event, "observed group width disagrees with process group")
            return
        # Only reuse the exact immutable native observation. Equal raw names
        # or a previous label inferred from membership are insufficient.
        identity = (raw, role)
        verified = self._verified.get(identity)
        if verified is not None and verified[0] is observed:
            event.group_key = verified[1]
            return
        event.group_key = self._associate(event, observed)
        if event.group_key is not None and type(observed) is tuple:
            self._verified[identity] = (observed, event.group_key)

    def _warn_unbound(self, event: CommEvent, reason: str) -> None:
        identity = (event.raw_group_name, event.callsite_dimension, reason)
        if identity in self._warned:
            return
        self._warned.add(identity)
        logging.getLogger(__name__).warning(
            "Unbound collective rank=%d op=%s op_id=%d group=%r role=%r reason=%s",
            self._capture_rank,
            event.comm_primitive,
            event.op_id,
            event.raw_group_name,
            event.callsite_dimension,
            reason,
        )

    def _associate(self, event: CommEvent, observed: Sequence[int]) -> str | None:
        raw = event.raw_group_name
        role = event.callsite_dimension
        key = self._by_name.get(raw)
        # Fake DTensor can lower to WORLD while the active context supplies TP.
        # FSDP and loss can instead share the same actual process group.
        if role in ("tp", "cp") and raw in ("default", "0"):
            key = role
        elif key is None and raw in ("0", "default") and "world" in self._rows:
            key = "world"
        if key is not None:
            if key in self._rows and np.array_equal(self._rows[key], observed):
                return key
            self._warn_unbound(event, "observed members disagree with the registered layout")
            return None

        candidates = [
            name
            for name, row in self._rows.items()
            if name in _MODEL_COMMUNICATION_DIMENSIONS
            and len(row) > 1
            and (not role or _semantic_dimension(name) == event.comm_dim)
            and np.array_equal(row, observed)
        ]
        if role and len({id(self._rows[name]) for name in candidates}) == 1:
            # Aliases share a view only after full-matrix equality at construction.
            return role if role in candidates else candidates[0]
        # Preserve the historical display label without inferring concurrency.
        labels = {_semantic_dimension(name) for name in candidates}
        if len(labels) == 1:
            label = next(iter(labels))
            if event.comm_primitive in _DIMENSION_PRIMITIVES.get(label, set()):
                event.group_name = event.comm_dim = label
        self._warn_unbound(event, "unresolved or ambiguous concurrent layout")
        return None


def resolve_comm_event_groups(
    comm_events: Iterable[CommEvent],
    rank_table: RankTable,
    *,
    capture_rank: int,
) -> dict[int, CommEvent]:
    resolver = CommGroupResolver(rank_table, capture_rank=capture_rank)
    by_op: dict[int, CommEvent] = {}
    for event in comm_events:
        resolver.resolve(event)
        if event.op_id:
            by_op[event.op_id] = event
    return by_op
