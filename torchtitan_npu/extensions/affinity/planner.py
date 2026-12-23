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

Other known device domains retain locality, with a warning when exclusivity
cannot be established. Only missing domains use a frequency-ranked stride
fallback. Both initialization phases use select_region; final planning
never leaves an explicitly supplied early region.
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


def select_region(topology: TopologyInfo, npu_id: int | None, rank: int, world_size: int) -> frozenset[int]:
    """Choose once; locality takes precedence over unproven rank exclusivity."""
    world_size = max(world_size, 1)
    if not 0 <= rank < world_size:
        logger.warning("[affinity] rank %d out of range; using 0", rank)
        rank = 0
    domains = topology.npu_local_cores or {}
    key = rank if npu_id is None else npu_id
    local = domains.get(key, frozenset()) & topology.usable
    if local:
        if not _domain_partition(domains, world_size) or key != rank:
            logger.warning(
                "[affinity] device %d: preserving locality; cross-rank exclusivity is unverified. "
                "Shared-device ranks require launcher-assigned disjoint CPU sets/manual ranges.",
                key,
            )
        return local
    logger.warning("[affinity] device %s has no usable domain; using rank CPU share without locality guarantee", key)
    if len(topology.usable) < world_size:
        logger.warning("[affinity] fewer cores than ranks; sharing usable CPUs")
        return topology.usable
    ranked = sorted(topology.usable, key=lambda c: (-topology.freq.get(c, 0), c))
    return frozenset(ranked[rank::world_size])


def plan(
    topology: TopologyInfo,
    *,
    npu_id: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    region: frozenset[int] | None = None,
) -> Plan:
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

    selected = select_region(topology, npu_id, rank, world_size)
    if region is not None:
        if selected != region:
            logger.warning("[affinity] final device selection differs; retaining early CPU region")
        selected = region & topology.usable
    domain = sorted(selected, key=by_freq)
    local = (topology.npu_local_cores or {}).get(npu_id if npu_id is not None else rank, frozenset())
    numa_aware = bool(selected) and selected <= local
    mode = "NPU-local" if numa_aware else "rank-region"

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
