# Copyright (c) 2026, jiesihu and contributors.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Device-agnostic Muon bucket composition; execution stays in native FlexShard."""

from dataclasses import dataclass
from heapq import heapify, heappop, heappush


@dataclass(frozen=True)
class Work:
    name: str
    tasks: tuple[int, ...]


def greedy_loads(parameters, ranks):
    heap = [(0, rank) for rank in range(ranks)]
    heapify(heap)
    jobs = sorted((-cost, p.name, i) for p in parameters for i, cost in enumerate(p.tasks))
    for negative_cost, _, _ in jobs:
        load, rank = heappop(heap)
        heappush(heap, (load - negative_cost, rank))
    return tuple(load for load, rank in sorted(heap, key=lambda pair: pair[1]))


def pack(parameters, ranks, target):
    """One compatible communication group; no Local costs or hardware model."""
    parameters = tuple(parameters)
    if ranks < 1 or target < 1 or not parameters:
        raise ValueError("Expected positive ranks/target and nonempty parameters")
    if len({p.name for p in parameters}) != len(parameters):
        raise ValueError("Duplicate parameter")
    if any(not p.tasks or any(c < 0 for c in p.tasks) for p in parameters):
        raise ValueError("Expected nonempty tasks with nonnegative compute costs")
    ordered = sorted(parameters, key=lambda p: (-max(p.tasks), p.name))
    denominator = ranks * target
    average = (sum(sum(p.tasks) for p in ordered) + denominator - 1) // denominator
    suffix = [0] * (len(ordered) + 1)
    for i in range(len(ordered) - 1, -1, -1):
        suffix[i] = max(suffix[i + 1], max(greedy_loads((ordered[i],), ranks)))
    buckets, loads = [], []
    for i, parameter in enumerate(ordered):
        for b in range(len(buckets) + 1):
            existing = b < len(buckets)
            before = max(loads[b]) if existing else 0
            capacity = max(average, suffix[i], before)
            trial = (*buckets[b], parameter) if existing else (parameter,)
            after = greedy_loads(trial, ranks)
            if max(after) <= capacity:
                if existing:
                    buckets[b], loads[b] = trial, after
                else:
                    buckets.append(trial)
                    loads.append(after)
                break
        else:
            raise AssertionError("Singleton must fit its own capacity")
    return buckets


def assign_local(buckets, local, volumes):
    """Place whole fixed-rank Local vectors using frozen R-only byte quotas."""
    result = [list(b) for b in buckets]
    if not local:
        return result
    world = len(next(iter(local.values())))
    if not result or len(volumes) != len(result) or any(v < 0 for v in volumes):
        raise ValueError("Expected nonempty buckets and nonnegative volume weights")
    if not world or any(len(v) != world or min(v) < 0 for v in local.values()):
        raise ValueError("Invalid Local cost vectors")
    volume = sum(volumes)
    total = max(sum(v[r] for v in local.values()) for r in range(world))
    assigned = [[0] * world for _ in result]
    for name in sorted(local, key=lambda n: (-max(local[n]), n)):
        costs = local[name]

        def excess(i):
            # Integer arithmetic preserves exact quota ties.
            before = max(assigned[i])
            after = max(a + b for a, b in zip(assigned[i], costs, strict=True))  # noqa: B023
            return (
                max(0, after * volume - total * volumes[i]) - max(0, before * volume - total * volumes[i])
                if volume
                else 0
            )

        chosen = min((i for i in range(len(result)) if not volume or volumes[i]), key=lambda i: (excess(i), i))
        result[chosen].append(name)
        assigned[chosen] = [a + b for a, b in zip(assigned[chosen], costs, strict=True)]
    return result


def reference_counts(layers, redistributed_domains=1):
    if layers < 1 or redistributed_domains < 1:
        raise ValueError("Expected positive layer and redistribution domain counts")
    counts = dict.fromkeys((2 * layers, layers, (2 * layers + 2) // 3, (layers + 1) // 2))
    return [(k, (k + redistributed_domains - 1) // redistributed_domains) for k in counts]
