# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Unified binder: rebind the four reserved thread types to planned cores.

main goes through the official torch_npu reset API first (arms the
kStartMainThreadBind flag), then syscalls to the planned core; acl/release/
watchdog are found by comm name and syscalled to theirs.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .planner import Plan

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BindResult:
    """Outcome of a bind_all call."""

    success: bool
    bound: dict[str, int]  # thread_type -> core
    failures: list[str]  # thread types that failed
    tids: dict[str, int] = field(default_factory=dict)  # thread_type -> tid


def _find_tid_by_comm(comm: str) -> int | None:
    """Find a thread ID by its comm name in /proc/self/task.

    Multi-comm-group setups (DP/EP/DeepEP) can carry several threads with
    the same comm name. The first one found takes the plan's reserved core
    for that type; the remaining same-named threads are deliberately NOT
    stacked onto it (several hot runtime threads on one core would only
    serialize them) — they stay on the inherited mask, and the daemon
    classifies and rehomes them into the worker pool.
    """
    task_root = Path("/proc/self/task")
    try:
        for entry in task_root.iterdir():
            comm_file = entry / "comm"
            try:
                if comm_file.read_text().strip() == comm:
                    return int(entry.name)
            except (OSError, ValueError):
                continue
    except OSError:
        return None
    return None


def _bind_tid(tid: int, cores: frozenset[int], label: str) -> bool:
    """Bind a thread to the given cores, verify, and log."""
    try:
        os.sched_setaffinity(tid, cores)
    except OSError as exc:
        logger.warning("[affinity] bind failed for %s(tid=%d): %s", label, tid, exc)
        return False
    try:
        actual = frozenset(os.sched_getaffinity(tid))
        if not actual <= cores:
            logger.warning(
                "[affinity] bind for %s(tid=%d) verified mask=%s != expected=%s",
                label,
                tid,
                sorted(actual),
                sorted(cores),
            )
            return False
    except OSError:
        pass
    logger.info("[affinity] bound %s(tid=%d) → core %s", label, tid, sorted(cores))
    return True


def _official_reset() -> bool:
    """Call torch_npu's _npu_reset_thread_affinity (official API for main)."""
    try:
        import torch_npu

        api = getattr(torch_npu._C, "_npu_reset_thread_affinity", None)
        if api is None:
            logger.info("[affinity] official API unavailable; syscall only")
            return False
        api()
        logger.info("[affinity] official API: kStartMainThreadBind=true")
        return True
    except Exception as exc:  # never crash training
        logger.warning("[affinity] official API call failed: %s", exc)
        return False


_COMM_MAP = {
    "acl": "acl_thread",
    "release": "release_thread",
    "watchdog": "hccl_watchdog_t",
}


def bind_main(info_cores: frozenset[int], *, official_reset: bool = True) -> BindResult:
    """Bind only the main thread (mode 1 assist).

    official_reset=False keeps torch_npu's native binding switch untouched —
    the early phase must not enable it: CANN/HCCL/DeepEP threads born inside
    upstream Trainer.__init__() would be claimed onto NUMA-blind native
    slices instead of inheriting the domain mask.
    """
    if official_reset:
        _official_reset()
    # native_id pins the CALLING thread exactly like tid 0 would, and keeps
    # the bound thread identical to the recorded tid (os.getpid() equals the
    # main-thread TID only when called from the main thread itself)
    main_tid = threading.get_native_id()
    core = next(iter(info_cores)) if len(info_cores) == 1 else -1
    mask = info_cores if core < 0 else frozenset({core})
    ok = _bind_tid(main_tid, mask, "main")
    return BindResult(
        success=ok,
        bound={"main": core} if ok else {},
        failures=[] if ok else ["main"],
        tids={"main": main_tid} if ok else {},
    )


def bind_all(p: Plan) -> BindResult:
    """Rebind all four reserved thread types to planned cores (mode 2)."""
    bound: dict[str, int] = {}
    tids: dict[str, int] = {}
    failures: list[str] = []

    # Arm the native binding switch only when the plan actually places
    # reserved threads: a degenerate <4-core plan binds nothing, and arming
    # it there would re-enable the NUMA-blind native binding early_start
    # deliberately kept off — fighting the daemon for the same threads.
    if any(core >= 0 for core in p.assignments.values()):
        _official_reset()
    main_core = p.assignments.get("main", -1)
    if main_core >= 0:
        main_tid = threading.get_native_id()
        if _bind_tid(main_tid, frozenset({main_core}), "main"):
            bound["main"] = main_core
            tids["main"] = main_tid
        else:
            failures.append("main")

    for thread_type in ("acl", "release", "watchdog"):
        core = p.assignments.get(thread_type, -1)
        if core < 0:
            continue
        comm = _COMM_MAP[thread_type]
        tid = _find_tid_by_comm(comm)
        if tid is None:
            logger.info("[affinity] %s (comm=%s) not found; skipping", thread_type, comm)
            failures.append(thread_type)
            continue
        if _bind_tid(tid, frozenset({core}), thread_type):
            bound[thread_type] = core
            tids[thread_type] = tid
        else:
            failures.append(thread_type)

    logger.info(
        "[affinity] verified: %s",
        " ".join(f"{k}=[{v}]" for k, v in sorted(bound.items())),
    )
    return BindResult(
        success=not failures,
        bound=bound,
        failures=failures,
        tids=tids,
    )
