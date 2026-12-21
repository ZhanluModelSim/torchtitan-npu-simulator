# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Deterministic core-allocation planner for the affinity extension.

Pure function: TopologyInfo in, Plan out.

Domain partition: when the probe chain produced one pairwise-disjoint core
domain per device and the node runs one rank per device (world_size ==
domain count), rank r's cores are exactly domain r — the same slicing
geometry official CPU_AFFINITY_CONF binding uses — ordered within by
frequency only. The guard is computed from shared topology data alone, so
every rank reaches the same partition without coordination.

Stride fallback: otherwise usable cores are ordered by (freq desc,
core_id asc) — identically on every rank — and split by stride (rank r
takes ranked[r::world_size]); NPU locality may then only reorder this
rank's own slice, which cannot break the partition.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .topology import TopologyInfo

logger = logging.getLogger(__name__)

RESERVED_THREAD_TYPES = ("main", "acl", "release", "watchdog")


@dataclass(frozen=True)
class Plan:
    """Immutable allocation plan."""

    assignments: dict[str, int]
    reserved: frozenset[int]
    other_pool: frozenset[int]
    numa_aware: bool


def _domain_partition(domains: dict[int, frozenset[int]] | None, world_size: int) -> bool:
    """True when the per-device domains can serve as the cross-rank
    partition: one domain per rank, all present, pairwise disjoint."""
    if domains is None or world_size < 1 or len(domains) != world_size:
        return False
    union: set[int] = set()
    total = 0
    for r in range(world_size):
        d = domains.get(r)
        if not d:
            return False
        total += len(d)
        union.update(d)
    return len(union) == total


def plan(topology: TopologyInfo, *, npu_id: int | None = None, rank: int = 0, world_size: int = 1) -> Plan:
    cores = sorted(topology.usable)
    if not cores:
        raise RuntimeError("[affinity] no usable cores")

    if world_size < 1:
        world_size = 1
    if not 0 <= rank < world_size:
        logger.warning("[affinity] rank %d out of range [0, %d); using 0", rank, world_size)
        rank = 0

    def by_freq(core: int) -> tuple[int, int]:
        return (-topology.freq.get(core, 0), core)

    domains = topology.npu_local_cores
    if domains is not None and _domain_partition(domains, world_size):
        # The compound guard guarantees non-None at runtime; re-assert for
        # the type checker, which cannot carry the narrowing across the
        # second conjunct's function call.
        assert domains is not None
        # Both phases query the SAME domain key: the rank's own device when
        # known (npu_id — the logical index current_device() reports),
        # falling back to the one-rank-per-device convention when it is not.
        # _assist_region() in __init__.py mirrors this exactly, so the
        # first-touch domain and the final precise plan can never disagree.
        key = npu_id if npu_id is not None else rank
        domain = sorted(domains[key], key=by_freq)
        numa_aware = True
        mode = "domain"
    else:
        # stride: identical ranked list on every rank, so the strided split
        # partitions the core set; NPU locality must NOT be part of this key
        ranked = sorted(cores, key=by_freq)
        domain = ranked[rank::world_size] if world_size > 1 else ranked
        local = domains.get(npu_id) if domains is not None and npu_id is not None else None
        numa_aware = False
        if local is not None:
            numa_aware = True
            # Bind to a non-Optional name: narrowing does not cross into the
            # lambda closure for the type checker.
            local_set: frozenset[int] = local
            # reorder only this rank's own slice; disjointness is unaffected
            domain = sorted(domain, key=lambda core: (0 if core in local_set else 1, *by_freq(core)))
        mode = "NPU-local + freq" if numa_aware else "freq-ranked"

    if len(domain) < len(RESERVED_THREAD_TYPES):
        logger.warning(
            "[affinity] rank %d/%d: only %d cores for %d types; all share",
            rank,
            world_size,
            len(domain),
            len(RESERVED_THREAD_TYPES),
        )
        return Plan(
            assignments=dict.fromkeys(RESERVED_THREAD_TYPES, -1),
            reserved=frozenset(),
            other_pool=frozenset(domain),
            numa_aware=numa_aware,
        )

    assignments: dict[str, int] = {}
    used: set[int] = set()
    for thread_type, core in zip(RESERVED_THREAD_TYPES, domain, strict=False):
        assignments[thread_type] = core
        used.add(core)

    other_pool = frozenset(c for c in domain if c not in used)
    logger.info(
        "[affinity] plan rank=%d/%d (%s): %s | domain=%d cores | other_pool=%d",
        rank,
        world_size,
        mode,
        assignments,
        len(domain),
        len(other_pool),
    )

    return Plan(assignments=assignments, reserved=frozenset(used), other_pool=other_pool, numa_aware=numa_aware)
