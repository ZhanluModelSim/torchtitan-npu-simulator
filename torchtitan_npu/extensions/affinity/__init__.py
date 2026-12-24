# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""AffinityExtension: automatic CPU affinity for torchtitan-npu training.

Two-phase mount: early_start() at TrainerEx.__init__() head binds main and
every existing thread to this rank's device domain BEFORE the model, the
DeepEP-dedicated HCCL group, and the pinned pools allocate memory — so
first-touch pages land on the NPU-local node. finalize() at the init tail
rebinds precisely now that the runtime threads exist. Single-phase callers
keep start() (early + finalize back to back).

The turbo sub-option is the opt-in switch — without it the extension stays
inactive and official semantics run untouched:

    CPU_AFFINITY_CONF=0 / unset / other   → disabled (official only)
    CPU_AFFINITY_CONF=1 / 2 (no turbo)    → disabled (turbo off by default)
    CPU_AFFINITY_CONF=1,turbo:<spec>      → assist: main binds inside this rank's device domain
    CPU_AFFINITY_CONF=2,turbo:<spec>      → full: topology + planner + binder + daemon
    turbo:auto / turbo:0-7 / turbo:0,3,5  → opt in (auto-detect or manual cores)
    turbo:off                             → stay inactive (explicit default)

NPU-local cores per device come from the probe chain in topology.py
(manual npuN: segments → npu-smi topo → libdcmi → sysfs local_cpulist →
sysfs numa_node → device-count range split).

Never raises: affinity problems log and disable themselves.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from .topology import TopologyInfo, TurboSpec, _parse_cpu_list, _probe_usable, probe

if sys.platform == "linux":
    from .binder import bind_all, bind_main
    from .daemon import AffinityDaemon
    from .planner import plan as make_plan

logger = logging.getLogger(__name__)


def _conf_tokens(conf: str) -> dict[str, list[str]]:
    """Split CPU_AFFINITY_CONF into sub-options, mirroring torch_npu's
    scanner: a colon segment starts a sub-option ("lazy_bind:0"), a bare
    segment continues the previous one's values ("turbo:0,3,5").
    """
    tokens: dict[str, list[str]] = {}
    current: str | None = None
    for segment in conf.split(","):
        segment = segment.strip()
        if not segment:
            continue
        head, sep, tail = segment.partition(":")
        if sep and head:
            current = head
            tokens.setdefault(current, []).append(tail)
        elif current is not None:
            tokens[current].append(segment)
    return tokens


@dataclass(frozen=True)
class _Intent:
    """Parsed CPU_AFFINITY_CONF result."""

    mode: int  # 0=off, 1=assist, 2=full
    turbo: TurboSpec


def _turbo_mode_of(values: list[str]) -> str:
    """Classify turbo sub-option values: "auto" | "off" | "manual"."""
    stripped = [v.strip() for v in values if v.strip()]
    if not stripped or all(v in ("off", "none") for v in stripped):
        return "off"
    if stripped == ["auto"]:
        return "auto"
    return "manual"


def _parse_turbo(conf: str, usable: frozenset[int]) -> TurboSpec:
    """Parse turbo:<spec> from CPU_AFFINITY_CONF."""
    values = _conf_tokens(conf).get("turbo")
    if not values:
        return TurboSpec(mode="auto")
    mode = _turbo_mode_of(values)
    if mode != "manual":
        return TurboSpec(mode=mode)
    cores = _parse_cpu_list(",".join(values))
    if not cores:
        logger.warning("[affinity] turbo:%r is not a valid core spec; using auto", values)
        return TurboSpec(mode="auto")
    valid = cores & usable
    if not valid:
        logger.warning("[affinity] turbo spec has no usable cores; using auto")
        return TurboSpec(mode="auto")
    if valid != cores:
        logger.warning("[affinity] turbo spec includes unavailable cores; using intersection")
    return TurboSpec(mode="manual", cores=frozenset(valid))


def _parse_conf() -> _Intent:
    raw = os.environ.get("CPU_AFFINITY_CONF", "").strip()
    if not raw or raw == "0":
        return _Intent(mode=0, turbo=TurboSpec(mode="off"))
    head = raw.split(",")[0].strip()
    if head == "1":
        mode = 1
    elif head.isdigit() and int(head) >= 2:
        mode = 2
        if int(head) > 2:
            logger.info("[affinity] CONF mode %s treated as 2", head)
    elif head.startswith("mode:"):
        val = head.split(":", 1)[1]
        mode = int(val) if val.isdigit() else 0
    else:
        mode = 0
    # absent turbo means the extension stays completely inactive; manual
    # core specs are validated later in _start via _parse_turbo
    turbo = TurboSpec(mode="off")
    values = _conf_tokens(raw).get("turbo")
    if values is not None:
        turbo = TurboSpec(mode=_turbo_mode_of(values))
    return _Intent(mode=mode, turbo=turbo)


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw.isdigit() else None


def _local_rank_world() -> tuple[int, int]:
    """Node-local rank/world from torchrun; each node partitions only among
    its own processes, so it is multi-node safe.
    """
    world = _env_int("LOCAL_WORLD_SIZE") or 1
    rank = _env_int("LOCAL_RANK") or 0
    if world < 1:
        world = 1
    if not 0 <= rank < world:
        logger.warning("[affinity] LOCAL_RANK=%d invalid (world=%d); using 0", rank, world)
        rank = 0
    return rank, world


def _device_count() -> int:
    """Visible NPU count: Python API first, ASCEND_RT_VISIBLE_DEVICES fallback."""
    n: int | None = None
    try:
        import torch_npu

        getters = (
            getattr(torch_npu.npu, "device_count", None),
            getattr(torch_npu, "device_count", None),
        )
        for getter in getters:
            if getter is None:
                continue
            try:
                v = getter()
            except Exception:
                continue
            if isinstance(v, int) and v > 0:
                n = v
                break
    except Exception:
        pass
    if n is None:
        raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
        if raw:
            n = len([p for p in raw.split(",") if p.strip().isdigit()])
    return n if isinstance(n, int) and n > 0 else 1


def _resolve_npu_id() -> int | None:
    """Device index used for the NPU-local lookup (chain keys are device indices
    as the process sees them); LOCAL_RANK is the fallback when the runtime
    is not initialized yet.
    """
    try:
        import torch_npu

        return int(torch_npu.npu.current_device())
    except Exception:
        pass
    rank = _env_int("LOCAL_RANK")
    if rank is not None:
        logger.info("[affinity] npu.current_device() unavailable; using LOCAL_RANK=%d", rank)
        return rank
    logger.info("[affinity] device identity unresolved; NPU-local ranking disabled")
    return None


def _assist_region(info: TopologyInfo, npu_id: int | None, rank: int, world: int) -> frozenset[int]:
    """Assist binding region for the main thread.

    With one domain per rank (the one-rank-per-die node layout) the main
    thread binds inside this rank's device domain — manual ``npuN:`` segments
    or auto-detected alike, used as written including node-level ranges
    shared by several devices, mirroring what official binding gives this
    device's threads. The domain key is the SAME one plan() uses (the
    rank's own device when known, else the rank index), so the early
    first-touch bind and the final precise bind never disagree. Otherwise —
    no domain for the device, or a rank/device count mismatch such as
    per-rank device isolation — it falls back to the rank's contiguous
    share of the usable cores.
    """
    domains = info.npu_local_cores or {}
    key = npu_id if npu_id is not None else rank
    domain = domains.get(key)
    if domain and len(domains) == world:
        return domain
    if domains and len(domains) != world:
        logger.warning(
            "[affinity] NPU-local domains=%d do not match local world=%d; "
            "using rank-range fallback. Set ASCEND_RT_VISIBLE_DEVICES "
            "to the visible devices for non-full-card runs.",
            len(domains),
            world,
        )
    elif domain is None:
        logger.warning(
            "[affinity] no NPU-local domain for device=%s; using rank-range fallback",
            key,
        )
    cores = sorted(info.usable)
    block = len(cores) // world
    if block < 1:
        # fewer usable cores than ranks: an empty share would make
        # sched_setaffinity fail with EINVAL; share the usable set instead,
        # mirroring _fallback_range_split's degenerate-case behavior
        return info.usable
    return frozenset(cores[rank * block : (rank + 1) * block])


def _early_npu_id(rank: int) -> int:
    """LOGICAL device index for the early phase, BEFORE set_device runs.
    torch_npu's current_device() cannot be used here — upstream
    Trainer.__init__ calls set_device inside super().__init__(), so every
    rank would read device 0 and take device 0's domain. The topology
    probe keys npu_local_cores by these same logical indices (position
    inside ASCEND_RT_VISIBLE_DEVICES): with exactly one visible device
    every rank owns logical device 0 (per-rank isolation), otherwise the
    one-rank-per-device convention maps rank r to logical device r.
    """
    raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    ids = [int(p) for p in raw.split(",") if p.strip().isdigit()]
    if len(ids) == 1:
        return 0
    return rank


def _bind_all_current_threads(region: frozenset[int]) -> int:
    """Rehome every existing thread of this process onto the region
    (taskset -a semantics): the OMP pool and import-born ACL threads roam
    otherwise, and their first-touch scatters across NUMA nodes. Threads
    created later inherit a bound creator.
    """
    if not region:
        return 0
    rehomed = 0
    try:
        tasks = [e for e in Path("/proc/self/task").iterdir() if e.name.isdigit()]
    except OSError:
        return 0
    for entry in tasks:
        try:
            os.sched_setaffinity(int(entry.name), region)
            rehomed += 1
        except OSError:
            continue  # thread died mid-scan; its successor inherits anyway
    return rehomed


def _victim_signatures(info: TopologyInfo) -> frozenset[frozenset[int]]:
    """Masks torch_npu's native per-type binding may pin workers to.

    torch_npu slices online cores per device (block = base // devices) and,
    in mode >= 2, pins device threads onto the slice head cores (one per
    reserved type) or the slice remainder. Both the host-online and usable
    views are considered because sysconf may report either in a container.
    """
    sigs: set[frozenset[int]] = set()
    devices = _device_count()
    bases = {n for n in (os.cpu_count(), len(info.usable)) if n and n > 0}
    for base in bases:
        block = base // devices
        if block < 1:
            continue
        for d in range(devices):
            lo = d * block
            hi = min((d + 1) * block, base)
            if hi - lo < 5:
                # torch_npu binds every type to the whole slice when tiny
                whole = frozenset(c for c in range(lo, hi) if c in info.usable)
                if whole and whole != info.usable:
                    sigs.add(whole)
                continue
            for k in range(4):
                if lo + k in info.usable:
                    sigs.add(frozenset({lo + k}))
            rest = frozenset(c for c in range(lo + 4, hi) if c in info.usable)
            if rest:
                sigs.add(rest)
    return frozenset(sigs)


class AffinityExtension:
    """Main entry point. early_start() at TrainerEx init head, finalize() at
    init tail (or start() alone for a single-phase mount). stop() at close().
    """

    def __init__(self) -> None:
        self._daemon: AffinityDaemon | None = None
        self._info: TopologyInfo | None = None
        self._early_region: frozenset[int] | None = None

    @classmethod
    def start(cls) -> AffinityExtension | None:
        """Legacy single-phase mount: early_start + finalize back to back."""
        ext = cls.early_start()
        if ext is None:
            return None
        return ext.finalize()

    @classmethod
    def early_start(cls) -> AffinityExtension | None:
        """Bind main and every existing thread to this rank's device domain
        before the model/DeepEP-HCCL/pinned-pool allocations run, so
        first-touch pages land on the NPU-local node. Never raises.
        """
        if sys.platform != "linux":
            logger.info("[affinity] non-linux host; disabled")
            return None

        try:
            return cls()._early_start()
        except Exception as exc:  # never fail training
            logger.warning("[affinity] early bind disabled after unexpected error: %s", exc)
            return None

    def _probe(self, intent: _Intent) -> TopologyInfo:
        """Single topology probe: manual turbo cores are validated against the
        usable universe (a cheap sysfs read) before the probe, so the full
        probe — npu-smi subprocesses, dcmi, sysfs — runs only once. usable,
        numa_nodes and npu_local_cores do not depend on turbo; only freq does.
        """
        raw_conf = os.environ.get("CPU_AFFINITY_CONF", "").strip()
        device_count = _device_count()
        turbo = intent.turbo
        if turbo.mode == "manual":
            turbo = _parse_turbo(raw_conf, _probe_usable(Path("/sys")))
        return probe(turbo=turbo, conf=raw_conf, device_count=device_count)

    def _early_start(self) -> AffinityExtension | None:
        intent = _parse_conf()
        if intent.mode == 0:
            logger.info("[affinity] extension disabled (mode=0)")
            return None
        if intent.turbo.mode == "off":
            logger.info("[affinity] extension disabled (turbo off; official semantics only)")
            return None

        logger.info("[affinity] mode=%d, turbo=%s", intent.mode, intent.turbo.mode)

        info = self._probe(intent)
        self._info = info

        rank, world = _local_rank_world()
        # NOT _resolve_npu_id(): see _early_npu_id — current_device() is 0
        # for every rank until set_device runs inside super().__init__().
        npu_id = _early_npu_id(rank)
        main_region = _assist_region(info, npu_id, rank, world)
        self._early_region = main_region
        # official_reset stays OFF during the init window: enabling native
        # binding here lets it claim the CANN/HCCL/DeepEP threads born
        # inside super().__init__() onto NUMA-blind native slices.
        result = bind_main(main_region, official_reset=False)
        threads = _bind_all_current_threads(main_region)
        logger.info(
            "[affinity] early: rank=%d device=%d main bound to %d-core domain %s, %d threads rehomed",
            rank,
            npu_id,
            len(main_region),
            "ok" if result.success else "failed",
            threads,
        )
        return self

    def finalize(self) -> AffinityExtension | None:
        """Rebind threads precisely now that the runtime threads exist;
        mode 1 keeps the early domain bind as its final state. Never raises.
        """
        if sys.platform != "linux":
            return None
        try:
            return self._finalize()
        except Exception as exc:  # never fail training
            logger.warning("[affinity] finalize disabled after unexpected error: %s", exc)
            return self

    def _finalize(self) -> AffinityExtension | None:
        intent = _parse_conf()
        if intent.mode == 0 or intent.turbo.mode == "off":
            return self  # early_start already reported why

        if intent.mode == 1:
            # assist: the early domain bind already did everything mode 1
            # wants — main stays on the whole device domain, and native
            # binding is never enabled (the whole-process-binder model).
            logger.info("[affinity] assist mode: main domain bind stands (early)")
            return self

        info = self._info if self._info is not None else self._probe(intent)
        npu_id = _resolve_npu_id()
        rank, world = _local_rank_world()
        p = make_plan(info, npu_id=npu_id, rank=rank, world_size=world)
        bind_result = bind_all(p)

        # Threads rehomed onto the whole domain by the early phase carry a
        # mask the daemon does not otherwise classify; teach it that mask so
        # they get rehomed into the pool instead of wandering freely onto the
        # reserved cores (main/acl/release/watchdog isolation).
        victims = _victim_signatures(info)
        if self._early_region:
            victims |= {self._early_region}

        self._daemon = AffinityDaemon(
            info,
            p,
            reserved_tids=frozenset(bind_result.tids.values()),
            victim_masks=victims,
        )
        self._daemon.start()

        if bind_result.failures:
            logger.warning("[affinity] bind failures: %s", bind_result.failures)
        else:
            logger.info("[affinity] all %d threads bound", len(bind_result.bound))

        return self

    def stop(self) -> None:
        if self._daemon is not None:
            self._daemon.stop()
            self._daemon = None
