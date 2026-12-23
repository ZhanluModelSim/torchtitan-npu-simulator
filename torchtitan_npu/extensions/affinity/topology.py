# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""CPU topology probing for the affinity extension.

Layers: usable cores (cgroup cpuset ∩ cpu/online, intersected with the
process mask unless torch_npu's eager lazy_bind already pinned main to a
single core), frequency tiering (cpufreq, or the turbo: manual override),
NUMA nodes (sysfs node cpulists), and per-device NPU-local cores.

NPU-local probe chain (first match wins per device; keys are device indices
as the process sees them, the official CPU_AFFINITY_CONF convention):

1. manual        — CPU_AFFINITY_CONF ``npuN:<range>`` segments
                    (official parseDeviceCoreRange semantics)
2. npu-smi       — ``npu-smi info -t topo`` CPU Affinity column (HDK 26.x+)
3. fallback       — usable cores block-split by device count
                    (official getNPUDefaultCores geometry)

No sysfs PCI layer: on hosts where the NPUs live outside the PCI tree
(devdrv-class), a vendor/class match on the PCI bus picks up unrelated
Huawei devices (e.g. hisi_zip) and pollutes the device map with their
cpulists, so local_cpulist/numa_node probing is deliberately absent.

No DCMI layer: the driver's libdcmi does not export the Dcmi* entry points
a ctypes probe can resolve (the a3 driver ships none of them), so that
source never succeeded in a real environment — npu-smi covers the same
per-card affinity and the range split covers its absence.

Sources are per-device: a device they do not cover falls to the next level,
so the planner always ends up with a per-device locality hint. Auto sources
are post-processed with split_shared_ranges so chips reporting the same
range each get a disjoint slice (mirrors official npu_affine).
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_TURBO_SENTINEL_FREQ = 9999999
_NPU_SMI_TIMEOUT = 10.0
_NPU_SMI_ABS = (
    "/usr/local/Ascend/driver/tools/npu-smi",
    "/usr/local/bin/npu-smi",
    "/usr/local/sbin/npu-smi",
    "/usr/bin/npu-smi",
    "/usr/sbin/npu-smi",
)
_NPU_KEY_RE = re.compile(r"^npu(\d{1,2})$")
_NPU_ROW_RE = re.compile(r"(?:NPU)?(\d{1,2})$")
_CPU_LIST_RE = re.compile(r"[\d,\-]+")


@dataclass(frozen=True)
class TopologyInfo:
    """Immutable snapshot of host CPU topology."""

    usable: frozenset[int]
    freq: dict[int, int]
    numa_nodes: dict[int, frozenset[int]]
    npu_local_cores: dict[int, frozenset[int]] | None
    npu_local_source: str | None = None
    """Per-level provenance summary, e.g. ``manual(1)+npu-smi(6)``."""

    def has_freq_tiers(self) -> bool:
        return len(set(self.freq.values())) > 1

    def top_freq_cores(self) -> frozenset[int]:
        """Cores in the highest frequency tier (empty when uniform/unreadable)."""
        if not self.freq or not self.has_freq_tiers():
            return frozenset()
        top = max(self.freq.values())
        return frozenset(c for c, f in self.freq.items() if f == top)

    def has_numa_affinity(self) -> bool:
        return self.npu_local_cores is not None and len(self.numa_nodes) > 1

    def local_cores(self, npu_id: int) -> frozenset[int] | None:
        if self.npu_local_cores is None:
            return None
        return self.npu_local_cores.get(npu_id)


@dataclass(frozen=True)
class TurboSpec:
    """Parsed turbo sub-option from CPU_AFFINITY_CONF."""

    mode: str  # "auto" | "off" | "manual"
    cores: frozenset[int] = frozenset()


def _read(path: Path) -> str | None:
    try:
        text = path.read_text().strip()
        return text if text else None
    except (OSError, PermissionError):
        return None


def _parse_cpu_list(text: str) -> frozenset[int]:
    cores: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, _, hi = part.partition("-")
            if lo.strip().isdigit() and hi.strip().isdigit():
                lo_i, hi_i = int(lo), int(hi)
                if lo_i <= hi_i:
                    cores.update(range(lo_i, hi_i + 1))
        elif part.isdigit():
            cores.add(int(part))
    return frozenset(cores)


def _usable_cores(text: str | None, usable: frozenset[int]) -> frozenset[int]:
    """Parse a cpulist string and intersect it with the usable cores."""
    return _parse_cpu_list(text) & usable if text else frozenset()


def _self_cgroup_rel_paths() -> list[str]:
    """This process's cgroup-relative paths from /proc/self/cgroup.

    v2 unified (``0::/a/b``) and v1 controller lines (``2:cpuset:/a/b``)
    both yield ``/a/b``. In a cgroup namespace the path is ``/``, which
    makes the per-process candidates below collapse onto the root view —
    exactly right, since the sysfs mount is then already the container's
    own cgroup. Unreadable → ``/`` (root view only).
    """
    try:
        text = Path("/proc/self/cgroup").read_text()
    except OSError:
        return ["/"]
    out: list[str] = []
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[2]:
            out.append(parts[2])
    return out or ["/"]


def _cgroup_cpuset(sys_root: Path) -> frozenset[int] | None:
    """Pod-level CPU allocation from the cgroup cpuset (v2, then v1).

    The process's OWN cgroup (from /proc/self/cgroup) is probed before
    the root view: on hosts where /sys/fs/cgroup shows the whole
    hierarchy (Slurm/K8s sub-groups without a cgroup namespace) the root
    cpuset is the whole machine and would misreport usable cores — and
    later sched_setaffinity calls onto cgroup-external cores would fail
    or, under taskset, claim CPUs the launcher reserved for other jobs.
    Missing per-process files simply fall through to the next candidate.
    """
    v2_rels: list[str] = []
    v1_rels: list[str] = []
    for rel in _self_cgroup_rel_paths():
        v2_rels.append(f"fs/cgroup{rel}/cpuset.cpus.effective")
        v1_rels.append(f"fs/cgroup/cpuset{rel}/cpuset.cpus")
    root_rels = (
        "fs/cgroup/cpuset.cpus.effective",
        "fs/cgroup/cpuset/cpuset.cpus",
    )
    for rel in (*v2_rels, *v1_rels, *root_rels):
        text = _read(sys_root / rel)
        if text:
            cores = _parse_cpu_list(text)
            if cores:
                return cores
    return None


def _probe_usable(sys_root: Path) -> frozenset[int]:
    cgroup = _cgroup_cpuset(sys_root)
    if cgroup is not None:
        allowed = cgroup
        # A taskset/numactl launcher restriction lives only in the
        # process mask; intersect it in unless torch_npu's eager
        # lazy_bind already pinned main to a single core (that pin is
        # not a real allocation and must not shrink the universe).
        if hasattr(os, "sched_getaffinity"):
            mask = frozenset(os.sched_getaffinity(0))
            if len(mask) > 1:
                if mask & allowed:
                    allowed = mask & allowed
                else:
                    logger.warning("[affinity] cgroup∩mask empty; using cgroup set")
    elif hasattr(os, "sched_getaffinity"):
        allowed = frozenset(os.sched_getaffinity(0))
    else:
        allowed = frozenset()
    online_text = _read(sys_root / "devices/system/cpu/online")
    online = _parse_cpu_list(online_text) if online_text else frozenset()

    if allowed and online:
        usable = allowed & online
        if usable:
            return usable
        logger.warning("[affinity] allowed∩online empty; using allowed")
        return allowed
    if online:
        return online
    if allowed:
        return allowed
    count = os.cpu_count() or 0
    if count:
        logger.info("[affinity] cpu/online unreadable; using os.cpu_count()=%d", count)
        return frozenset(range(count))
    raise RuntimeError("[affinity] cannot determine any usable CPU set")


def _probe_freq(sys_root: Path, usable: frozenset[int], turbo: TurboSpec | None) -> dict[int, int]:
    if turbo is not None and turbo.mode == "off":
        logger.info("[affinity] turbo:off; no frequency layering")
        return {}
    if turbo is not None and turbo.mode == "manual":
        logger.info("[affinity] turbo: manual high-freq cores %s", sorted(turbo.cores))
        return {c: _TURBO_SENTINEL_FREQ if c in turbo.cores else 0 for c in usable}

    freq: dict[int, int] = {}
    for core in sorted(usable):
        candidates = []
        for name in ("cpuinfo_max_freq", "scaling_max_freq"):
            text = _read(sys_root / f"devices/system/cpu/cpu{core}/cpufreq/{name}")
            if text and text.isdigit() and int(text) > 0:
                candidates.append(int(text))
        if candidates:
            freq[core] = min(candidates)
    if not freq:
        logger.info("[affinity] cpufreq unreadable; no frequency layering")
    return freq


def _probe_numa_nodes(sys_root: Path, usable: frozenset[int]) -> dict[int, frozenset[int]]:
    nodes: dict[int, frozenset[int]] = {}
    node_root = sys_root / "devices/system/node"
    if not node_root.is_dir():
        logger.info("[affinity] NUMA layout unreadable; treating all cores as one domain")
        return nodes
    for entry in sorted(node_root.iterdir()):
        m = re.match(r"node(\d+)$", entry.name)
        if not m or not entry.is_dir():
            continue
        cores = _usable_cores(_read(entry / "cpulist"), usable)
        if cores:
            nodes[int(m.group(1))] = cores
    if len(nodes) <= 1:
        logger.info("[affinity] single NUMA node (%d nodes)", len(nodes))
    return nodes


def _is_core_value(text: str) -> bool:
    """Official value grammar: a single core id or an ``a-b`` range."""
    head, sep, tail = text.partition("-")
    if not sep:
        return head.isdigit()
    return head.isdigit() and tail.isdigit()


def parse_manual_npu_local(conf: str, device_count: int, usable: frozenset[int]) -> dict[int, frozenset[int]]:
    """Parse ``npuN:<core-range>`` segments with official parseDeviceCoreRange
    semantics: colon-less segments ignored, repeated keys accumulate, device
    ids outside [0, device_count) and values without usable cores rejected.
    """
    mapping: dict[int, set[int]] = {}
    for segment in conf.split(","):
        head, sep, tail = segment.partition(":")
        if not sep:
            continue
        m = _NPU_KEY_RE.match(head.strip())
        if not m:
            continue
        value = tail.strip()
        dev = int(m.group(1))
        if dev >= device_count or dev < 0:
            logger.warning("[affinity] manual npu%d outside [0, %d); segment ignored", dev, device_count)
            continue
        if not _is_core_value(value):
            logger.warning("[affinity] manual npu%d value %r is not a core/range; ignored", dev, value)
            continue
        cores = _usable_cores(value, usable)
        if not cores:
            logger.warning("[affinity] manual npu%d cores %r do not intersect usable; ignored", dev, value)
            continue
        mapping.setdefault(dev, set()).update(cores)
    return {dev: frozenset(cores) for dev, cores in mapping.items()}


def _driver_lib_dirs(root: Path | None = None) -> list[str]:
    """Driver library directories, used to harden npu-smi loading."""
    base = (root or Path("/")) / "usr/local/Ascend/driver"
    dirs: list[str] = []
    if not base.is_dir():
        return dirs
    for entry in sorted(base.iterdir()):
        if not entry.name.startswith("lib64"):
            continue
        for sub in (entry, entry / "common", entry / "driver"):
            if sub.is_dir():
                dirs.append(str(sub))
    return dirs


def _run_npu_smi_topo(lib_dirs: list[str]) -> str | None:
    """Run ``npu-smi info -t topo`` and return its stdout, or None.

    The CLI needs driver libs on LD_LIBRARY_PATH, so the PATH lookup is
    retried with the dirs prepended, then through absolute-path
    candidates for containers whose PATH omits the install dirs. No
    login shell: profile banners printed to stdout would corrupt the
    first header line the parser keys on, and one more hanging attempt
    would block every rank's startup. A non-zero exit means the run
    failed even when usage/errors reached stdout, so those are never
    returned as topology text.
    """
    base_env = dict(os.environ)
    augmented = dict(base_env)
    if lib_dirs:
        existing = augmented.get("LD_LIBRARY_PATH", "")
        augmented["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys([*lib_dirs, existing] if existing else lib_dirs))
    attempts = [(["npu-smi", "info", "-t", "topo"], base_env)]
    if lib_dirs:
        # with no driver dirs the augmented env equals the base env, so the
        # second attempt would rerun the identical command — skip it
        attempts.append((["npu-smi", "info", "-t", "topo"], augmented))
    for path in _NPU_SMI_ABS:
        attempts.append(([path, "info", "-t", "topo"], augmented if lib_dirs else base_env))
    for argv, env in attempts:
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=_NPU_SMI_TIMEOUT, env=env)
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            continue
        if proc.returncode == 0 and proc.stdout and proc.stdout.strip():
            return proc.stdout
    return None


def _is_cpulist(token: str) -> bool:
    return bool(_CPU_LIST_RE.fullmatch(token)) and any(ch.isdigit() for ch in token)


def _visible_devices() -> list[int] | None:
    """Physical device ids this process can see, or None when every device
    is visible (ASCEND_RT_VISIBLE_DEVICES unset/empty).
    """
    raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not raw:
        return None
    ids = [int(p) for p in raw.split(",") if p.strip().isdigit()]
    return ids or None


def _to_logical(physical: dict[int, frozenset[int]], visible: list[int] | None) -> dict[int, frozenset[int]]:
    """Re-key physical-device results onto this process's logical device
    indices (position inside ASCEND_RT_VISIBLE_DEVICES, matching
    current_device()); identity when every device is visible. Devices
    outside the visible list are dropped, so downstream consumers
    (planner/assist/early bind) all speak the same logical key space.
    """
    if visible is None:
        return physical
    out: dict[int, frozenset[int]] = {}
    for dev, cores in physical.items():
        if dev in visible:
            out[visible.index(dev)] = cores
    return out


def _parse_npu_smi_topo(text: str, usable: frozenset[int]) -> dict[int, frozenset[int]] | None:
    """Parse the CPU Affinity column of ``npu-smi info -t topo``.

    Real outputs vary: an interconnect matrix whose device rows carry the
    affinity as their trailing column ("NPU0 X UB ... 288-383"), or plain
    column listings ("0 288-311" / "0 NUMA3 288-311"). When the header ends
    with the affinity column, its value is taken from exactly that trailing
    position — a missing/N-A cell skips the row instead of grabbing some
    unrelated earlier numeric column (a bare NUMA/Socket ID can otherwise
    masquerade as a one-core affinity). Without such a header the rows fall
    back to the last cpulist-looking token, where a bare mid-row number is
    only accepted as the trailing token. Rows without affinity are
    skipped; no mapped rows at all → None.
    """
    lines = text.splitlines()
    header = lines[0].split() if lines else []
    # "CPU Affinity" splits into two tokens; either spelling ends the header
    affinity_last = bool(header) and header[-1].rstrip(":") == "Affinity"

    def _row_affinity(tokens: list[str]) -> str | None:
        if not tokens[1:]:
            return None
        if affinity_last:
            v = tokens[-1]
            return v if _is_cpulist(v) else None  # missing/NA → row skipped
        for i in range(len(tokens) - 1, 0, -1):
            tok = tokens[i]
            if _is_cpulist(tok):
                if "-" in tok or "," in tok or i == len(tokens) - 1:
                    return tok
                continue  # bare number mid-row: keep scanning backwards
        return None

    mapping: dict[int, frozenset[int]] = {}
    for line in lines:
        tokens = line.split()
        if not tokens:
            continue
        m = _NPU_ROW_RE.fullmatch(tokens[0])
        if not m:
            continue
        dev = int(m.group(1))
        value = _row_affinity(tokens)
        if value is None:
            logger.info("[affinity] npu-smi row %r has no affinity; device %d skipped", line.strip(), dev)
            continue
        cores = _usable_cores(value, usable)
        if not cores:
            logger.info("[affinity] npu-smi device %d affinity %r outside usable; skipped", dev, value)
            continue
        mapping[dev] = cores
    return mapping or None


def split_shared_ranges(raw: dict[int, frozenset[int]]) -> dict[int, frozenset[int]]:
    """torch_npu GetExclusiveAffinityCPU semantics for shared ranges.

    Devices reporting the same affinity set get contiguous disjoint slices
    (equal size, remainder to the last device); a set smaller than the
    group is shared whole. Identical on every rank.
    """
    groups: dict[frozenset[int], list[int]] = {}
    for dev, cores in raw.items():
        groups.setdefault(cores, []).append(dev)
    out: dict[int, frozenset[int]] = {}
    for cores, devs in groups.items():
        ordered = sorted(cores)
        devs.sort()
        per = len(ordered) // len(devs)
        if per == 0:
            for d in devs:
                out[d] = frozenset(ordered)
            continue
        for i, d in enumerate(devs):
            out[d] = (
                frozenset(ordered[i * per :]) if i == len(devs) - 1 else frozenset(ordered[i * per : (i + 1) * per])
            )
    return out


def _fallback_range_split(usable: frozenset[int], device_count: int) -> dict[int, frozenset[int]]:
    """Official getNPUDefaultCores geometry: block = cores // devices, the
    trailing remainder stays unassigned — so extension placement agrees
    with official binding even when no source was readable.
    """
    ordered = sorted(usable)
    if device_count <= 0:
        return {}
    block = len(ordered) // device_count
    if block < 1:
        return {dev: frozenset(ordered) for dev in range(device_count)}
    return {dev: frozenset(ordered[dev * block : (dev + 1) * block]) for dev in range(device_count)}


_SOURCE_ORDER = ("manual", "npu-smi", "fallback-range")


def _probe_npu_local(
    usable: frozenset[int],
    conf: str | None,
    device_count: int,
) -> tuple[dict[int, frozenset[int]], str]:
    """Resolve per-device local core sets down the fallback chain: manual
    segments win per device, auto sources fill the rest in chain order,
    anything still uncovered lands in the range split.
    """
    if conf is None:
        conf = os.environ.get("CPU_AFFINITY_CONF", "")
    if device_count <= 0:
        return {}, "none"

    resolved: dict[int, frozenset[int]] = {}
    sources: dict[int, str] = {}

    # npu_local_cores speaks the process's LOGICAL device indices (the view
    # of current_device()); every source is re-keyed from its own physical
    # numbering through the visible-devices list, identity when all visible.
    visible = _visible_devices()

    # manual npuN: segments name physical cards as npu-smi prints them, so
    # the segment ceiling is the physical universe under a visibility
    # restriction — the logical re-key below drops invisible cards
    manual_ceiling = max(visible) + 1 if visible else device_count
    manual = parse_manual_npu_local(conf, manual_ceiling, usable) if conf else {}
    for dev, cores in _to_logical(manual, visible).items():
        if 0 <= dev < device_count:
            resolved[dev] = cores
            sources[dev] = "manual"

    def _merge(name: str, got: dict[int, frozenset[int]] | None) -> None:
        """Fill still-missing devices from one auto source, chain priority."""
        if not got:
            logger.info("[affinity] NPU-local source %s unavailable; trying next", name)
            return
        got = split_shared_ranges(got)
        got = _to_logical(got, visible)
        for d in [d for d in range(device_count) if d not in resolved]:
            if d in got:
                resolved[d] = got[d]
                sources[d] = name

    # auto sources run lazily in chain order and stop as soon as every
    # device is covered — no npu-smi subprocesses when manual segments
    # already resolved the whole device set
    if len(resolved) < device_count:
        npu_smi_text = _run_npu_smi_topo(_driver_lib_dirs(None))
        _merge("npu-smi", _parse_npu_smi_topo(npu_smi_text, usable) if npu_smi_text else None)
    remaining = [d for d in range(device_count) if d not in resolved]

    if remaining:
        fallback = _fallback_range_split(usable, device_count)
        for d in remaining:
            resolved[d] = fallback[d]
            sources[d] = "fallback-range"

    counts: dict[str, int] = {}
    for name in sources.values():
        counts[name] = counts.get(name, 0) + 1
    summary = "+".join(f"{name}({counts[name]})" for name in _SOURCE_ORDER if name in counts)
    return resolved, (summary or "none")


def probe(
    sys_root: Path | None = None,
    *,
    turbo: TurboSpec | None = None,
    conf: str | None = None,
    device_count: int = 1,
) -> TopologyInfo:
    """Probe host topology. Never raises — affinity problems log and disable."""
    root = sys_root or Path("/sys")
    usable = _probe_usable(root)
    freq = _probe_freq(root, usable, turbo)
    numa_nodes = _probe_numa_nodes(root, usable)
    npu_local, source = _probe_npu_local(usable, conf, device_count)

    parts = [f"{len(usable)} cores"]
    if len(set(freq.values())) > 1:
        parts.append(f"freq {min(freq.values())}-{max(freq.values())}")
    else:
        parts.append("uniform freq")
    parts.append(f"NPU-local[{source}]: { {k: len(v) for k, v in npu_local.items()} }" if npu_local else "no NPU-local")
    logger.info("[affinity] topology: %s", ", ".join(parts))

    return TopologyInfo(
        usable=usable,
        freq=freq,
        numa_nodes=numa_nodes,
        npu_local_cores=npu_local,
        npu_local_source=source,
    )
