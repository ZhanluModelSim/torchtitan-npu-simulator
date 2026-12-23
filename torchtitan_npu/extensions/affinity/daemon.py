# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Gap-filler daemon: rebind every unmanaged thread to this rank's core pool.

Scans /proc/self/task each round (1s warmup, then 5s). A thread is unmanaged
when its mask is not where this extension placed or exempted it: floating on
every core, stuck on the pinned main's core, matching a shape produced by
the official per-type binding geometry, or narrowed since the previous
round. Threads needing a rebind for _BLACKLIST_THRESHOLD consecutive
rounds are given up on (circuit breaker).
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .planner import Plan
    from .topology import TopologyInfo

logger = logging.getLogger(__name__)

_ROUND_INTERVAL = 5.0
_WARMUP_INTERVAL = 1.0
_WARMUP_ROUNDS = 30
_BLACKLIST_THRESHOLD = 3


@dataclass(frozen=True)
class RebindRules:
    """Static classification inputs shared by every per-thread decision."""

    main_tid: int
    reserved_tids: frozenset[int]
    usable: frozenset[int]
    pool: frozenset[int]
    main_mask: frozenset[int] | None
    patterns: frozenset[frozenset[int]]


def is_unmanaged(rules: RebindRules, tid: int, mask: frozenset[int], prev: frozenset[int] | None) -> bool:
    """True when the thread is not where this extension placed or exempted
    it: floating on every core / stuck on main's core / matching a known
    official binding shape / narrowed since the last round.
    """
    if tid == rules.main_tid or tid in rules.reserved_tids or mask == rules.pool:
        return False
    return (
        mask == rules.usable
        or mask == rules.main_mask
        or mask in rules.patterns
        or (prev is not None and len(mask) < len(prev))
    )


class AffinityDaemon:
    """Background thread that periodically fixes thread affinity."""

    def __init__(
        self,
        topology: TopologyInfo,
        plan: Plan,
        *,
        reserved_tids: frozenset[int] = frozenset(),
        victim_masks: frozenset[frozenset[int]] = frozenset(),
    ) -> None:
        main_core = plan.assignments.get("main", -1)
        self._rules = RebindRules(
            main_tid=os.getpid(),
            reserved_tids=frozenset(reserved_tids),
            usable=topology.usable,
            pool=frozenset(plan.other_pool or plan.reserved),
            main_mask=frozenset({main_core}) if main_core >= 0 else None,
            patterns=frozenset(victim_masks),
        )
        self._stop_event = threading.Event()
        self._blacklist: dict[int, int] = {}  # tid → consecutive-rescue strikes
        self._prev_masks: dict[int, frozenset[int]] = {}
        self._rescued_prev_round: set[int] = set()
        self._thread: threading.Thread | None = None
        if not plan.other_pool:
            logger.warning("[affinity] empty worker pool; sharing only this rank's reserved region")

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="affinity-daemon", daemon=True)
        try:
            self._thread.start()
        except Exception:
            self._thread = None
            raise
        logger.info(
            "[affinity] daemon started: pool=%d cores, victim_sigs=%d",
            len(self._rules.pool),
            len(self._rules.patterns),
        )

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                logger.warning("[affinity] daemon stop timed out; retaining thread for later cleanup")
                return
            self._thread = None
        logger.info("[affinity] daemon stopped")

    def _run(self) -> None:
        # get_native_id() is the kernel TID that /proc/self/task exposes;
        # threading.get_ident() never matches it
        tid = threading.get_native_id()
        try:
            if self._rules.pool:
                os.sched_setaffinity(tid, self._rules.pool)
        except (OSError, AttributeError) as exc:
            logger.warning("[affinity] daemon self placement failed: %s", exc)
        self._rules = replace(self._rules, reserved_tids=self._rules.reserved_tids | {tid})
        rounds = 0
        while not self._stop_event.wait(_WARMUP_INTERVAL if rounds < _WARMUP_ROUNDS else _ROUND_INTERVAL):
            try:
                self._one_round()
            except Exception as exc:  # never crash training
                logger.warning("[affinity] daemon round failed: %s", exc)
            rounds += 1

    def _one_round(self) -> None:
        if not self._rules.pool:
            return
        try:
            tids = [int(entry.name) for entry in Path("/proc/self/task").iterdir() if entry.name.isdigit()]
        except OSError:
            return

        current: dict[int, frozenset[int]] = {}
        unmanaged = 0
        bound_this_round: set[int] = set()

        for tid in tids:
            try:
                mask = frozenset(os.sched_getaffinity(tid))
            except OSError:
                continue
            current[tid] = mask

            if not is_unmanaged(self._rules, tid, mask, self._prev_masks.get(tid)):
                continue
            if self._blacklist.get(tid, 0) >= _BLACKLIST_THRESHOLD:
                continue

            try:
                os.sched_setaffinity(tid, self._rules.pool)
            except OSError as exc:
                logger.warning("[affinity] widen tid=%d failed: %s", tid, exc)
                continue
            # the rebinding just widened this thread; record the pool as its
            # current mask so the next round's narrowing check compares
            # against the pool, not the pre-rescue mask (a thread re-narrowed
            # from pool to another single core would otherwise compare
            # len 1 < 1 and slip through)
            current[tid] = self._rules.pool

            unmanaged += 1
            bound_this_round.add(tid)
            logger.debug("[affinity] rebind tid=%d mask=%s", tid, sorted(mask))

            if tid in self._rescued_prev_round:
                strikes = self._blacklist.get(tid, 0) + 1
                self._blacklist[tid] = strikes
                if strikes >= _BLACKLIST_THRESHOLD:
                    logger.warning(
                        "[affinity] tid=%d needed rescue %d consecutive rounds; blacklisted",
                        tid,
                        strikes,
                    )
            else:
                self._blacklist.pop(tid, None)

        # keep per-round state only for threads that still exist
        self._prev_masks = current
        self._blacklist = {t: s for t, s in self._blacklist.items() if t in current}
        self._rescued_prev_round = bound_this_round

        if unmanaged:
            hard = sum(1 for s in self._blacklist.values() if s >= _BLACKLIST_THRESHOLD)
            logger.info("[affinity] round: unmanaged=%d blacklisted=%d", unmanaged, hard)
