# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Unit tests for the affinity extension's pure-logic components."""

import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from torchtitan_npu.extensions.affinity import (
    AffinityExtension,
    _assist_region,
    _bind_all_current_threads,
    _early_npu_id,
    _parse_conf,
    _parse_turbo,
    _resolve_npu_id,
    _victim_signatures,
)
from torchtitan_npu.extensions.affinity.binder import BindResult, bind_all
from torchtitan_npu.extensions.affinity.daemon import AffinityDaemon, RebindRules, is_unmanaged
from torchtitan_npu.extensions.affinity.planner import plan
from torchtitan_npu.extensions.affinity.topology import (
    _NPU_SMI_ABS,
    _TURBO_SENTINEL_FREQ,
    TopologyInfo,
    TurboSpec,
    _driver_lib_dirs,
    _fallback_range_split,
    _parse_cpu_list,
    _parse_npu_smi_topo,
    _probe_usable,
    _run_npu_smi_topo,
    parse_manual_npu_local,
    probe,
    split_shared_ranges,
)


class TestTopologyInfo:
    def test_freq_tier_helpers(self):
        uniform = TopologyInfo(
            usable=frozenset(range(8)),
            freq=dict.fromkeys(range(8), 3000000),
            numa_nodes={0: frozenset(range(8))},
            npu_local_cores=None,
        )
        assert not uniform.has_freq_tiers()
        assert uniform.top_freq_cores() == frozenset()
        tiered = TopologyInfo(
            usable=frozenset(range(8)),
            freq={0: 2600000, 1: 2600000, 2: 3500000, 3: 3500000},
            numa_nodes={0: frozenset(range(8))},
            npu_local_cores=None,
        )
        assert tiered.has_freq_tiers()
        assert tiered.top_freq_cores() == frozenset({2, 3})

    def test_numa_affinity_and_local_lookup(self):
        bare = TopologyInfo(
            usable=frozenset(range(8)),
            freq={},
            numa_nodes={0: frozenset(range(8))},
            npu_local_cores=None,
        )
        assert not bare.has_numa_affinity()
        info = TopologyInfo(
            usable=frozenset(range(8)),
            freq={},
            numa_nodes={0: frozenset(range(4)), 1: frozenset(range(4, 8))},
            npu_local_cores={0: frozenset(range(4))},
        )
        assert info.has_numa_affinity()
        assert info.local_cores(0) == frozenset(range(4))
        assert info.local_cores(1) is None


class TestParseConf:
    def _parse(self, monkeypatch, value):
        monkeypatch.setenv("CPU_AFFINITY_CONF", value)
        return _parse_conf()

    def test_turbo_defaults_to_off(self, monkeypatch):
        intent = self._parse(monkeypatch, "2")
        assert intent.mode == 2
        assert intent.turbo.mode == "off"

    def test_turbo_auto(self, monkeypatch):
        intent = self._parse(monkeypatch, "2,turbo:auto")
        assert intent.mode == 2
        assert intent.turbo.mode == "auto"

    def test_turbo_manual_deferred(self, monkeypatch):
        intent = self._parse(monkeypatch, "2,turbo:0-7")
        assert intent.mode == 2
        assert intent.turbo.mode == "manual"

    def test_turbo_off_terminated_by_next_suboption(self, monkeypatch):
        """A following sub-option must not extend the turbo value."""
        assert self._parse(monkeypatch, "2,turbo:off,lazy_bind:0").turbo.mode == "off"
        assert self._parse(monkeypatch, "1,turbo:none,npu0:0-3").turbo.mode == "off"
        assert self._parse(monkeypatch, "2,turbo:auto,npu_affine:1").turbo.mode == "auto"
        assert self._parse(monkeypatch, "2,turbo:0-3,lazy_bind:0").turbo.mode == "manual"

    def test_unset_disables(self, monkeypatch):
        monkeypatch.delenv("CPU_AFFINITY_CONF", raising=False)
        intent = _parse_conf()
        assert intent.mode == 0
        assert intent.turbo.mode == "off"

    def test_mode_colon_clamps_high_values(self, monkeypatch, caplog):
        """mode:<n> must clamp like the bare-number branch: the contract is
        0/1/2 and mode:3 must not leak out as an unclamped 3 (review 5).
        """
        caplog.set_level("INFO")
        assert self._parse(monkeypatch, "mode:3,turbo:auto").mode == 2
        assert self._parse(monkeypatch, "mode:2,turbo:auto").mode == 2
        assert self._parse(monkeypatch, "mode:1,turbo:auto").mode == 1
        assert self._parse(monkeypatch, "mode:0").mode == 0
        assert self._parse(monkeypatch, "mode:9,turbo:auto").mode == 2
        assert "treated as 2" in caplog.text


class TestExtensionGate:
    def test_mode_zero_disables_start(self, monkeypatch):
        monkeypatch.setenv("CPU_AFFINITY_CONF", "0")
        assert AffinityExtension.start() is None

    def test_turbo_off_with_suboptions_disables_start(self, monkeypatch):
        monkeypatch.setenv("CPU_AFFINITY_CONF", "2,turbo:off,lazy_bind:0")
        assert AffinityExtension.start() is None


class TestParseTurbo:
    def _usable(self):
        return frozenset(range(40))

    def test_range_spec(self):
        t = _parse_turbo("2,turbo:0-7", self._usable())
        assert t.mode == "manual"
        assert t.cores == frozenset(range(8))

    def test_scattered_list(self):
        t = _parse_turbo("2,turbo:0,3,5", self._usable())
        assert t.mode == "manual"
        assert t.cores == frozenset({0, 3, 5})

    def test_list_terminated_by_next_suboption(self):
        t = _parse_turbo("2,turbo:0-3,npu_affine:1", self._usable())
        assert t.mode == "manual"
        assert t.cores == frozenset(range(4))
        t = _parse_turbo("2,turbo:0,3,5,lazy_bind:0", self._usable())
        assert t.mode == "manual"
        assert t.cores == frozenset({0, 3, 5})

    def test_auto_and_off(self):
        assert _parse_turbo("2,turbo:auto", self._usable()).mode == "auto"
        assert _parse_turbo("2,turbo:off", self._usable()).mode == "off"

    def test_absent(self):
        assert _parse_turbo("2", self._usable()).mode == "auto"


class TestParseCpuList:
    def test_range_and_scattered(self):
        assert _parse_cpu_list("0-7") == frozenset(range(8))
        assert _parse_cpu_list("0,3,5,7") == frozenset({0, 3, 5, 7})

    def test_mixed(self):
        assert _parse_cpu_list("0-3,8,10-11") == frozenset({0, 1, 2, 3, 8, 10, 11})

    def test_empty_or_invalid(self):
        assert _parse_cpu_list("") == frozenset()
        assert _parse_cpu_list("abc") == frozenset()


class TestPlanner:
    def _make_topo(self, cores, freq=None, npu_local=None):
        return TopologyInfo(
            usable=frozenset(cores),
            freq=freq or dict.fromkeys(cores, 0),
            numa_nodes={0: frozenset(cores)},
            npu_local_cores=npu_local,
        )

    def test_homogeneous_ascending(self):
        """On homogeneous cores, allocation should be ascending id order."""
        info = self._make_topo(range(8))
        p = plan(info)
        assert p.assignments == {"main": 0, "acl": 1, "release": 2, "watchdog": 3}
        assert p.other_pool == frozenset(range(4, 8))
        assert p.reserved == frozenset({0, 1, 2, 3})
        assert not p.numa_aware

    def test_heterogeneous_freq_first(self):
        """High-freq cores should be assigned to high-priority types."""
        info = self._make_topo(
            range(16), freq={**dict.fromkeys(range(8), 2600000), **dict.fromkeys(range(8, 16), 3500000)}
        )
        p = plan(info)
        assert p.assignments == {"main": 8, "acl": 9, "release": 10, "watchdog": 11}
        assert p.other_pool == frozenset(list(range(8)) + list(range(12, 16)))

    def test_numa_local_preferred(self):
        """NPU-local cores should rank first."""
        info = self._make_topo(range(16), npu_local={0: frozenset(range(8, 16))})
        p = plan(info, npu_id=0)
        assert p.numa_aware
        # top 4 cores should all be from the local set (8-15)
        assert all(p.assignments[t] >= 8 for t in ("main", "acl", "release", "watchdog"))

    def test_insufficient_cores(self):
        """Fewer than 4 cores → all types share."""
        info = self._make_topo(range(3))
        p = plan(info)
        assert all(v == -1 for v in p.assignments.values())
        assert p.other_pool == frozenset(range(3))


class TestPlannerRankIsolation:
    def _make_topo(self, cores, freq=None):
        return TopologyInfo(
            usable=frozenset(cores),
            freq=freq or dict.fromkeys(cores, 0),
            numa_nodes={0: frozenset(cores)},
            npu_local_cores=None,
        )

    def test_two_ranks_disjoint(self):
        """Rank domains must partition usable cores with zero overlap."""
        info = self._make_topo(range(8))
        p0 = plan(info, rank=0, world_size=2)
        p1 = plan(info, rank=1, world_size=2)
        d0 = set(p0.assignments.values()) | set(p0.other_pool)
        d1 = set(p1.assignments.values()) | set(p1.other_pool)
        assert d0 & d1 == set()
        assert d0 | d1 == set(range(8))

    def test_stride_spreads_freq_tiers(self):
        """Both ranks draw reserved cores from the high-freq tier."""
        info = self._make_topo(
            range(16),
            freq={**dict.fromkeys(range(8), 2600000), **dict.fromkeys(range(8, 16), 3500000)},
        )
        for r in (0, 1):
            p = plan(info, rank=r, world_size=2)
            assert all(p.assignments[t] >= 8 for t in ("main", "acl", "release", "watchdog"))

    def test_rank_out_of_range_falls_back(self):
        info = self._make_topo(range(8))
        p = plan(info, rank=5, world_size=2)
        assert p.assignments == plan(info, rank=0, world_size=2).assignments

    def test_domain_too_small_shares(self):
        info = self._make_topo(range(8))
        p = plan(info, rank=3, world_size=8)
        assert all(v == -1 for v in p.assignments.values())
        assert p.other_pool == frozenset({3})

    def _make_numa_topo(self, cores, local):
        return TopologyInfo(
            usable=frozenset(cores),
            freq=dict.fromkeys(cores, 0),
            numa_nodes={0: frozenset(cores)},
            npu_local_cores=local,
        )

    def test_numa_aware_two_ranks_disjoint(self):
        """Per-rank NPU locality must not break the cross-rank partition.

        Regression: unequal per-rank local sets (7 vs 9 cores) made the old
        locality-aware pre-split ranking collide the two domains completely.
        """
        info = self._make_numa_topo(range(16), {0: frozenset(range(7)), 1: frozenset(range(7, 16))})
        p0 = plan(info, npu_id=0, rank=0, world_size=2)
        p1 = plan(info, npu_id=1, rank=1, world_size=2)
        assert p0.numa_aware and p1.numa_aware
        d0 = set(p0.assignments.values()) | set(p0.other_pool)
        d1 = set(p1.assignments.values()) | set(p1.other_pool)
        assert d0 & d1 == set()
        assert d0 | d1 == set(range(16))

    def test_reserved_prefer_local_within_domain(self):
        """After the split, reserved cores come from this rank's local set first."""
        info = self._make_numa_topo(range(16), {0: frozenset(range(7)), 1: frozenset(range(7, 16))})
        p1 = plan(info, npu_id=1, rank=1, world_size=2)
        assert set(p1.assignments.values()) <= set(range(7, 16))


class TestIsUnmanaged:
    _RULES = RebindRules(
        main_tid=100,
        reserved_tids=frozenset({101, 102}),
        usable=frozenset(range(8)),
        pool=frozenset(range(4, 8)),
        main_mask=frozenset({0}),
        patterns=frozenset({frozenset({1})}),
    )

    def _is_unmanaged(self, mask, prev=None, tid=999, **kw):
        rules = replace(self._RULES, **kw) if kw else self._RULES
        return is_unmanaged(rules, tid, frozenset(mask), frozenset(prev) if prev is not None else None)

    def test_floating(self):
        assert self._is_unmanaged(range(8))

    def test_at_pool(self):
        assert not self._is_unmanaged(range(4, 8))

    def test_on_main_core(self):
        assert self._is_unmanaged(frozenset({0}))

    def test_matching_pattern(self):
        assert self._is_unmanaged(frozenset({1}))

    def test_narrowed_since_last_round(self):
        assert self._is_unmanaged(frozenset({2}), prev=range(4, 8))

    def test_widened(self):
        assert not self._is_unmanaged(range(4, 8), prev=frozenset({2}))

    def test_deliberately_narrow(self):
        assert not self._is_unmanaged(frozenset({3}))


class TestVictimSignatures:
    def _make_topo(self, cores):
        return TopologyInfo(
            usable=frozenset(cores),
            freq={},
            numa_nodes={0: frozenset(cores)},
            npu_local_cores=None,
        )

    def test_two_devices_small_block(self, monkeypatch):
        import torchtitan_npu.extensions.affinity as aff

        monkeypatch.setattr(aff, "_device_count", lambda: 2)
        monkeypatch.setattr(aff.os, "cpu_count", lambda: 8)
        sigs = _victim_signatures(self._make_topo(range(8)))
        # block = 8 // 2 = 4 < 5 → whole-slice signatures per device
        assert frozenset(range(4)) in sigs
        assert frozenset(range(4, 8)) in sigs

    def test_two_devices_block20(self, monkeypatch):
        """The production geometry: 40 cores, 2 devices, block=20 per slice."""
        import torchtitan_npu.extensions.affinity as aff

        monkeypatch.setattr(aff, "_device_count", lambda: 2)
        monkeypatch.setattr(aff.os, "cpu_count", lambda: 40)
        sigs = _victim_signatures(self._make_topo(range(40)))
        # device-0 slice [0..19]: head cores and remainder
        assert frozenset({0}) in sigs
        assert frozenset({3}) in sigs
        assert frozenset(range(4, 20)) in sigs
        # device-1 slice [20..39]: head cores and remainder
        assert frozenset({20}) in sigs
        assert frozenset({23}) in sigs
        assert frozenset(range(24, 40)) in sigs


class TestProbeUsable:
    """The usable-core universe must survive main being pre-pinned (eager)."""

    def _setup_sys(self, root):
        (root / "devices/system/cpu").mkdir(parents=True)
        (root / "devices/system/cpu/online").write_text("0-7")
        (root / "fs/cgroup").mkdir(parents=True)

    def test_cgroup_wins_over_pinned_main(self, tmp_path, monkeypatch):
        self._setup_sys(tmp_path)
        (tmp_path / "fs/cgroup/cpuset.cpus.effective").write_text("0-7")
        # main already pinned to a single core by eager binding
        monkeypatch.setattr(
            "torchtitan_npu.extensions.affinity.topology.os.sched_getaffinity",
            lambda pid: {0},
        )
        assert _probe_usable(tmp_path) == frozenset(range(8))

    def test_v1_cgroup_path(self, tmp_path, monkeypatch):
        self._setup_sys(tmp_path)
        (tmp_path / "fs/cgroup/cpuset").mkdir()
        (tmp_path / "fs/cgroup/cpuset/cpuset.cpus").write_text("2-5")
        monkeypatch.setattr(
            "torchtitan_npu.extensions.affinity.topology.os.sched_getaffinity",
            lambda pid: {0},
        )
        assert _probe_usable(tmp_path) == frozenset(range(2, 6))

    def test_affinity_fallback_without_cgroup(self, tmp_path, monkeypatch):
        self._setup_sys(tmp_path)
        monkeypatch.setattr(
            "torchtitan_npu.extensions.affinity.topology.os.sched_getaffinity",
            lambda pid: frozenset(range(8)),
        )
        assert _probe_usable(tmp_path) == frozenset(range(8))

    def test_self_cgroup_path_preferred_over_root(self, tmp_path, monkeypatch):
        """Sub-group hosts (Slurm/K8s, no cgroup namespace): the process's
        own cgroup from /proc/self/cgroup is read before the root view,
        which there spans the whole machine (review 1).
        """
        import torchtitan_npu.extensions.affinity.topology as topo

        self._setup_sys(tmp_path)
        (tmp_path / "fs/cgroup/cpuset.cpus.effective").write_text("0-7")  # root: whole machine
        sub = tmp_path / "fs/cgroup/pod.slice/abc123"
        sub.mkdir(parents=True)
        (sub / "cpuset.cpus.effective").write_text("2-5")
        monkeypatch.setattr(topo, "_self_cgroup_rel_paths", lambda: ["/pod.slice/abc123"])
        monkeypatch.setattr(
            "torchtitan_npu.extensions.affinity.topology.os.sched_getaffinity",
            lambda pid: {0},
        )
        assert _probe_usable(tmp_path) == frozenset(range(2, 6))

    def test_taskset_mask_intersects_cgroup(self, tmp_path, monkeypatch):
        """A taskset/numactl launcher restriction lives only in the process
        mask: a multi-core mask must constrain the cgroup set so the
        extension never claims CPUs reserved for other jobs (review 1).
        """
        self._setup_sys(tmp_path)
        (tmp_path / "fs/cgroup/cpuset.cpus.effective").write_text("0-7")
        monkeypatch.setattr(
            "torchtitan_npu.extensions.affinity.topology.os.sched_getaffinity",
            lambda pid: frozenset({2, 3, 4, 5}),
        )
        assert _probe_usable(tmp_path) == frozenset({2, 3, 4, 5})

    def test_disjoint_mask_keeps_cgroup_with_warning(self, tmp_path, monkeypatch, caplog):
        """A mask disjoint from the cgroup set cannot be trusted; the
        cgroup wins and the disagreement is logged (review 1).
        """
        self._setup_sys(tmp_path)
        (tmp_path / "fs/cgroup/cpuset.cpus.effective").write_text("0-7")
        monkeypatch.setattr(
            "torchtitan_npu.extensions.affinity.topology.os.sched_getaffinity",
            lambda pid: frozenset({20, 21}),
        )
        assert _probe_usable(tmp_path) == frozenset(range(8))
        assert "cgroup∩mask empty" in caplog.text


class TestCircuitBreaker:
    def _make_daemon(self):
        info = TopologyInfo(
            usable=frozenset(range(8)),
            freq={},
            numa_nodes={0: frozenset(range(8))},
            npu_local_cores=None,
        )
        p = plan(info, rank=0, world_size=1)
        return AffinityDaemon(info, p, reserved_tids=frozenset({100}))

    def _fake_proc(self, monkeypatch, masks):
        import torchtitan_npu.extensions.affinity.daemon as daemon_mod

        calls = []
        monkeypatch.setattr(
            daemon_mod.os,
            "sched_getaffinity",
            lambda tid: masks.get(tid, frozenset(range(8))),
            raising=False,
        )
        monkeypatch.setattr(
            daemon_mod.os,
            "sched_setaffinity",
            lambda tid, cores: calls.append(tid),
            raising=False,
        )

        class FakeEntry:
            def __init__(self, name):
                self.name = name

        class FakePath:
            def __init__(self, path):
                self._path = str(path)

            def iterdir(self):
                if "task" in self._path:
                    return [FakeEntry(t) for t in ("100", "101", "102")]
                return []

        monkeypatch.setattr(daemon_mod, "Path", FakePath)
        return calls

    def test_consecutive_rescues_blacklist_after_threshold(self, monkeypatch):
        d = self._make_daemon()
        # 101 simulates instant revert: mask is always full regardless of binds
        masks = {100: frozenset({0}), 101: frozenset(range(8)), 102: frozenset(range(4, 8))}
        calls = self._fake_proc(monkeypatch, masks)
        for _ in range(6):
            d._one_round()
        # rescued rounds 1-4 (strikes 0,1,2,3), skipped from round 5 on
        assert calls.count(101) == 4
        assert 102 not in calls
        assert 100 not in calls
        assert d._blacklist[101] >= 3

    def test_occasional_renarrow_never_blacklists(self, monkeypatch):
        d = self._make_daemon()
        masks = {100: frozenset({0}), 101: frozenset(range(8)), 102: frozenset(range(4, 8))}
        calls = self._fake_proc(monkeypatch, masks)
        d._one_round()  # rescue 101
        masks[101] = frozenset(range(4, 8))
        d._one_round()  # 101 settles at pool
        masks[101] = frozenset(range(8))
        d._one_round()  # narrows again later — not consecutive
        masks[101] = frozenset(range(4, 8))
        d._one_round()
        masks[101] = frozenset(range(8))
        d._one_round()
        assert calls.count(101) == 3
        assert d._blacklist.get(101, 0) == 0

    def test_rebound_current_mask_updates_for_next_round(self, monkeypatch):
        """After a rescue the recorded mask must be the pool, not the
        pre-rescue mask: re-narrowed onto a DIFFERENT single core
        (len 1 < 1, never "narrower") would otherwise slip the shrink
        check (review 7).
        """
        d = self._make_daemon()
        masks = {100: frozenset({0}), 101: frozenset({0}), 102: frozenset(range(4, 8))}
        calls = self._fake_proc(monkeypatch, masks)
        d._one_round()  # 101 pinned on main's core -> rescued onto the pool
        assert calls.count(101) == 1
        assert d._prev_masks[101] == frozenset(range(4, 8))  # the pool, not {0}
        masks[101] = frozenset({5})  # re-narrowed to a different single core
        d._one_round()
        assert calls.count(101) == 2  # still caught as narrowed


class TestDaemonReservesItself:
    def test_daemon_native_tid_in_reserved(self, monkeypatch):
        """The daemon thread must reserve its kernel TID, not its Python ident.

        /proc/self/task exposes kernel TIDs; threading.get_ident() is a
        Python-internal handle that never matches, which used to leave the
        daemon unreserved so its first round re-classified itself.
        """
        import torchtitan_npu.extensions.affinity.daemon as daemon_mod

        class FakePath:
            def __init__(self, path):
                self._path = str(path)

            def iterdir(self):
                return []  # hermetic: no real /proc scanning in _one_round

        monkeypatch.setattr(daemon_mod, "Path", FakePath)
        monkeypatch.setattr(daemon_mod.os, "sched_setaffinity", lambda *args: None, raising=False)
        info = TopologyInfo(
            usable=frozenset(range(8)),
            freq={},
            numa_nodes={0: frozenset(range(8))},
            npu_local_cores=None,
        )
        p = plan(info, rank=0, world_size=1)
        d = AffinityDaemon(info, p)
        try:
            d.start()
            assert d._thread is not None
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if d._thread.native_id in d._rules.reserved_tids:
                    break
                time.sleep(0.05)
            assert d._thread.native_id in d._rules.reserved_tids
        finally:
            d.stop()


# ===========================================================================
# NPU-local probe chain: every level's failure must fall through to the next
# ===========================================================================


class TestManualNpuLocal:
    """Level 1: CPU_AFFINITY_CONF npuN:<range> segments (official semantics)."""

    def test_full_mapping(self):
        m = parse_manual_npu_local("2,turbo:auto,npu0:0-3,npu1:8-11", 2, frozenset(range(16)))
        assert m == {0: frozenset(range(4)), 1: frozenset(range(8, 12))}

    def test_repeated_key_accumulates(self):
        m = parse_manual_npu_local("2,npu0:0-3,npu0:12-13", 1, frozenset(range(16)))
        assert m == {0: frozenset({0, 1, 2, 3, 12, 13})}

    def test_bare_segment_not_continued(self):
        """Official parseDeviceCoreRange ignores colon-less segments."""
        m = parse_manual_npu_local("2,npu0:0-3,4-7", 1, frozenset(range(16)))
        assert m == {0: frozenset(range(4))}

    def test_device_out_of_range(self):
        assert parse_manual_npu_local("2,npu1:0-3", 1, frozenset(range(8))) == {}

    def test_invalid_value_ignored(self):
        assert parse_manual_npu_local("2,npu0:abc", 1, frozenset(range(8))) == {}
        assert parse_manual_npu_local("2,npu0:3-1", 1, frozenset(range(8))) == {}

    def test_intersect_usable(self):
        assert parse_manual_npu_local("2,npu0:0-15", 1, frozenset(range(8))) == {0: frozenset(range(8))}

    def test_outside_usable_dropped(self):
        assert parse_manual_npu_local("2,npu0:100-200", 1, frozenset(range(8))) == {}


class TestNpuSmiTopoParse:
    """Level 2: npu-smi info -t topo CPU Affinity column."""

    def test_affinity_with_neighbor_columns(self):
        expected = {0: frozenset(range(288, 312)), 1: frozenset(range(312, 336))}
        text = "NPU\tCPU Affinity\tNIC\n0\t288-311\tNIC0\n1\t312-335\tNIC1\n"
        assert _parse_npu_smi_topo(text, frozenset(range(384))) == expected
        # "CPU Affinity" split across two tokens with a leading column
        text = "NPU\tHBM\tCPU Affinity\n0\t64G\t288-311\n1\t64G\t312-335\n"
        assert _parse_npu_smi_topo(text, frozenset(range(384))) == expected

    def test_matrix_topology_trailing_affinity(self):
        """A5 interconnect matrix (reported bug): device rows carry the
        affinity as the trailing column while the header's token count does
        not align with the data rows, so the old header-column anchor grabbed
        a UB cell and skipped every device.
        """
        header = "NPU\t" + "\t".join(f"NPU{i}" for i in range(8)) + "\tCPU Affinity\n"
        lines = [header]
        for r in range(8):
            cells = "\t".join("X" if c == r else "UB" for c in range(8))
            # cards 0-3 sit on node 3 (288-383), cards 4-7 on node 1 (96-191)
            affinity = "288-383" if r < 4 else "96-191"
            lines.append(f"NPU{r}\t{cells}\t{affinity}")
        text = "\n".join(lines) + "\n"
        raw = _parse_npu_smi_topo(text, frozenset(range(384)))
        assert raw == {r: frozenset(range(288, 384)) if r < 4 else frozenset(range(96, 192)) for r in range(8)}
        # the chain's shared-range split turns the node-level ranges into
        # per-card slices, matching the A5 CPU_AFFINITY_CONF layout
        split = split_shared_ranges(raw)
        assert split[0] == frozenset(range(288, 312))
        assert split[3] == frozenset(range(360, 384))
        assert split[4] == frozenset(range(96, 120))
        assert split[7] == frozenset(range(168, 192))

    def test_legacy_numa_prefix(self):
        text = "0 NUMA3 288-311\n1 NUMA3 312-335\n"
        assert _parse_npu_smi_topo(text, frozenset(range(384))) == {
            0: frozenset(range(288, 312)),
            1: frozenset(range(312, 336)),
        }

    def test_no_rows_yields_none(self):
        assert _parse_npu_smi_topo("This device does not support querying topo.", frozenset(range(8))) is None
        assert _parse_npu_smi_topo("random garbage\nno npu rows here", frozenset(range(8))) is None

    def test_empty_affinity_cell_skips_device(self):
        m = _parse_npu_smi_topo("NPU\tCPU Affinity\n0\t288-311\n1\tN/A\n", frozenset(range(384)))
        assert m == {0: frozenset(range(288, 312))}

    def test_matrix_rows_skipped(self):
        """Interconnect matrix rows must not poison the affinity parse."""
        text = "NPU0 X HCCS HCCS\nNPU1 HCCS X HCCS\n0 288-311\n1 312-335\n"
        assert _parse_npu_smi_topo(text, frozenset(range(384))) == {
            0: frozenset(range(288, 312)),
            1: frozenset(range(312, 336)),
        }

    def test_device_outside_usable_skipped(self):
        m = _parse_npu_smi_topo("0 0-15\n1 32-47\n", frozenset(range(16)))
        assert m == {0: frozenset(range(16))}


class TestRunNpuSmiTopo:
    """Level 2 subprocess hardening: direct → driver lib dirs → absolute paths."""

    def test_direct_success(self, monkeypatch):
        import torchtitan_npu.extensions.affinity.topology as topo

        calls = []

        class P:
            stdout = "ok"
            returncode = 0

        def fake_run(argv, **kwargs):
            calls.append(argv)
            return P()

        monkeypatch.setattr(topo.subprocess, "run", fake_run)
        assert _run_npu_smi_topo([]) == "ok"
        assert calls[0][0] == "npu-smi"

    def test_retry_with_augmented_env_then_abs_paths(self, monkeypatch):
        import torchtitan_npu.extensions.affinity.topology as topo

        calls = []

        class P:
            stdout = "from-abs-path"
            returncode = 0

        def fake_run(argv, **kwargs):
            calls.append((argv, kwargs.get("env")))
            if argv[0] == "npu-smi":
                # bare environments cannot even load npu-smi's libc_sec.so
                raise FileNotFoundError("npu-smi")
            return P()

        monkeypatch.setattr(topo.subprocess, "run", fake_run)
        assert _run_npu_smi_topo(["/driver/lib64"]) == "from-abs-path"
        assert [c[0][0] for c in calls] == ["npu-smi", "npu-smi", _NPU_SMI_ABS[0]]
        # the absolute-path attempt carries the augmented LD_LIBRARY_PATH
        # (driver dirs prepended to whatever the host already has)
        assert calls[2][1]["LD_LIBRARY_PATH"].split(":")[0] == "/driver/lib64"

    def test_all_attempts_fail(self, monkeypatch):
        import torchtitan_npu.extensions.affinity.topology as topo

        class P:
            stdout = ""
            returncode = 1

        def fake_run(argv, **kwargs):
            if argv[0] == "npu-smi":
                raise OSError("nope")
            return P()

        monkeypatch.setattr(topo.subprocess, "run", fake_run)
        assert _run_npu_smi_topo([]) is None


class TestSplitSharedRanges:
    def test_two_devices_split_half(self):
        out = split_shared_ranges({0: frozenset(range(40)), 1: frozenset(range(40))})
        assert out == {0: frozenset(range(20)), 1: frozenset(range(20, 40))}

    def test_uneven_last_takes_remainder(self):
        out = split_shared_ranges({0: frozenset(range(7)), 1: frozenset(range(7))})
        assert out == {0: frozenset(range(3)), 1: frozenset(range(3, 7))}

    def test_too_few_cores_shared_whole(self):
        out = split_shared_ranges({0: frozenset({1}), 1: frozenset({1}), 2: frozenset({1})})
        assert all(v == frozenset({1}) for v in out.values())

    def test_distinct_ranges_untouched(self):
        out = split_shared_ranges({0: frozenset(range(4)), 1: frozenset(range(8, 12))})
        assert out == {0: frozenset(range(4)), 1: frozenset(range(8, 12))}


class TestBindAllResetGate:
    """bind_all arms the official native-binding switch only when the plan
    actually places reserved threads (review 6): a degenerate <4-core plan
    binds nothing, and arming it there would re-enable the NUMA-blind
    native binding early_start deliberately kept off, fighting the daemon.
    """

    def _plan(self, cores):
        info = TopologyInfo(
            usable=frozenset(cores),
            freq={},
            numa_nodes={0: frozenset(cores)},
            npu_local_cores=None,
        )
        return plan(info)

    def _patch_binder(self, monkeypatch):
        import torchtitan_npu.extensions.affinity.binder as binder_mod

        reset = Mock()
        monkeypatch.setattr(binder_mod, "_official_reset", reset)
        monkeypatch.setattr(binder_mod, "_bind_tid", lambda tid, cores, label: True)
        monkeypatch.setattr(binder_mod, "_find_tid_by_comm", lambda comm: 4242)
        return reset

    def test_degenerate_plan_does_not_arm_official_reset(self, monkeypatch):
        p = self._plan(range(3))  # < 4 cores: all assignments -1
        assert all(v == -1 for v in p.assignments.values())
        reset = self._patch_binder(monkeypatch)
        bind_all(p)
        reset.assert_not_called()

    def test_real_plan_arms_official_reset_once(self, monkeypatch):
        p = self._plan(range(8))
        reset = self._patch_binder(monkeypatch)
        result = bind_all(p)
        reset.assert_called_once()
        assert set(result.bound) == {"main", "acl", "release", "watchdog"}


class TestDriverLibDirs:
    def test_discovers_common_and_driver(self, tmp_path):
        base = tmp_path / "usr/local/Ascend/driver"
        for sub in ("lib64", "lib64/common", "lib64/driver", "lib"):
            (base / sub).mkdir(parents=True)
        dirs = _driver_lib_dirs(tmp_path)
        assert str(base / "lib64") in dirs
        assert str(base / "lib64/common") in dirs
        assert str(base / "lib64/driver") in dirs
        assert all("lib64" in d for d in dirs)

    def test_missing_tree(self, tmp_path):
        assert _driver_lib_dirs(tmp_path) == []


class TestFallbackRangeSplit:
    """Level 4: official getNPUDefaultCores geometry."""

    def test_two_devices(self):
        out = _fallback_range_split(frozenset(range(40)), 2)
        assert out == {0: frozenset(range(20)), 1: frozenset(range(20, 40))}

    def test_remainder_stays_unassigned(self):
        out = _fallback_range_split(frozenset(range(41)), 2)
        assert out == {0: frozenset(range(20)), 1: frozenset(range(20, 40))}

    def test_single_device_whole_set(self):
        assert _fallback_range_split(frozenset(range(40)), 1) == {0: frozenset(range(40))}

    def test_more_devices_than_cores_shares_all(self):
        out = _fallback_range_split(frozenset({5, 6}), 4)
        assert all(v == frozenset({5, 6}) for v in out.values())


class TestProbeChain:
    """probe() walks manual → npu-smi → fallback, per device."""

    def _fake_sys(self, root, monkeypatch, cores="0-39"):
        (root / "devices/system/cpu").mkdir(parents=True)
        (root / "devices/system/cpu/online").write_text(cores)
        (root / "fs/cgroup").mkdir(parents=True)
        (root / "fs/cgroup/cpuset.cpus.effective").write_text(cores)
        # pin the process mask wide so cgroup∩mask is the fake cgroup
        # itself, independent of the host launcher restrictions (taskset /
        # pod cpuset) the pytest process happens to run under
        monkeypatch.setattr(
            "torchtitan_npu.extensions.affinity.topology.os.sched_getaffinity",
            lambda pid: frozenset(range(1024)),
        )
        # hermetic device visibility: qrun reservations inject
        # ASCEND_RT_VISIBLE_DEVICES, which would otherwise re-key the
        # simulated topologies and change the expected sources
        monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)

    def _patch_sources(self, monkeypatch, npu_smi=None):
        import torchtitan_npu.extensions.affinity.topology as topo

        monkeypatch.setattr(topo, "_run_npu_smi_topo", lambda dirs: npu_smi)

    def test_manual_wins_over_npu_smi(self, tmp_path, monkeypatch):
        self._fake_sys(tmp_path, monkeypatch)
        self._patch_sources(monkeypatch, npu_smi="NPU\tCPU Affinity\n0 0-3\n1 4-7\n")
        info = probe(tmp_path, conf="2,turbo:auto,npu0:20-23", device_count=2)
        assert info.npu_local_cores == {0: frozenset({20, 21, 22, 23}), 1: frozenset(range(4, 8))}
        assert info.npu_local_source == "manual(1)+npu-smi(1)"

    def test_npu_smi_next(self, tmp_path, monkeypatch):
        self._fake_sys(tmp_path, monkeypatch)
        self._patch_sources(monkeypatch, npu_smi="0 0-19\n1 20-39\n")
        info = probe(tmp_path, conf="2,turbo:auto", device_count=2)
        assert info.npu_local_cores == {0: frozenset(range(20)), 1: frozenset(range(20, 40))}
        assert info.npu_local_source == "npu-smi(2)"

    def test_fallback_range_when_nothing_works(self, tmp_path, monkeypatch):
        self._fake_sys(tmp_path, monkeypatch)
        self._patch_sources(monkeypatch, npu_smi=None)
        info = probe(tmp_path, conf="2", device_count=2)
        assert info.npu_local_cores == {0: frozenset(range(20)), 1: frozenset(range(20, 40))}
        assert info.npu_local_source == "fallback-range(2)"

    def test_partial_manual_rest_fallback(self, tmp_path, monkeypatch):
        self._fake_sys(tmp_path, monkeypatch)
        self._patch_sources(monkeypatch, npu_smi=None)
        info = probe(tmp_path, conf="2,npu0:4-7", device_count=2)
        assert info.npu_local_cores == {0: frozenset({4, 5, 6, 7}), 1: frozenset(range(20, 40))}
        assert info.npu_local_source == "manual(1)+fallback-range(1)"

    def test_isolation_rejects_out_of_range_manual(self, tmp_path, monkeypatch):
        """Single visible device: only npu0 segments apply (official rule)."""
        self._fake_sys(tmp_path, monkeypatch)
        self._patch_sources(monkeypatch, npu_smi=None)
        info = probe(tmp_path, conf="2,npu1:4-7,npu0:0-3", device_count=1)
        assert info.npu_local_cores == {0: frozenset(range(4))}

    def test_npu_smi_partial_coverage_rest_fallback(self, tmp_path, monkeypatch):
        self._fake_sys(tmp_path, monkeypatch)
        self._patch_sources(monkeypatch, npu_smi="0 0-19\n")
        info = probe(tmp_path, conf="2", device_count=2)
        assert info.npu_local_cores == {0: frozenset(range(20)), 1: frozenset(range(20, 40))}
        assert info.npu_local_source == "npu-smi(1)+fallback-range(1)"


class TestProbeFreqLayering:
    """turbo:manual sentinel mapping and cpufreq auto-detection through probe()."""

    def _sys(self, root, monkeypatch, cores="0-7"):
        (root / "devices/system/cpu").mkdir(parents=True)
        (root / "devices/system/cpu/online").write_text(cores)
        (root / "fs/cgroup").mkdir(parents=True)
        (root / "fs/cgroup/cpuset.cpus.effective").write_text(cores)
        monkeypatch.setattr(
            "torchtitan_npu.extensions.affinity.topology.os.sched_getaffinity",
            lambda pid: frozenset(range(1024)),
        )
        # hermetic device visibility (qrun injects ASCEND_RT_VISIBLE_DEVICES)
        monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)

    def test_turbo_manual_sentinel(self, tmp_path, monkeypatch):
        self._sys(tmp_path, monkeypatch)
        info = probe(tmp_path, turbo=TurboSpec(mode="manual", cores=frozenset({2, 3})))
        assert info.freq == {c: (_TURBO_SENTINEL_FREQ if c in (2, 3) else 0) for c in range(8)}
        assert info.has_freq_tiers()
        assert info.top_freq_cores() == frozenset({2, 3})

    def test_turbo_off_no_layering(self, tmp_path, monkeypatch):
        self._sys(tmp_path, monkeypatch)
        info = probe(tmp_path, turbo=TurboSpec(mode="off"))
        assert info.freq == {}

    def test_auto_reads_cpufreq(self, tmp_path, monkeypatch):
        self._sys(tmp_path, monkeypatch)
        for core, freq in ((0, 2600000), (1, 2600000), (2, 3500000), (3, 3500000)):
            d = tmp_path / f"devices/system/cpu/cpu{core}/cpufreq"
            d.mkdir(parents=True)
            (d / "cpuinfo_max_freq").write_text(str(freq))
            (d / "scaling_max_freq").write_text(str(freq))
        info = probe(tmp_path, turbo=TurboSpec(mode="auto"))
        assert info.has_freq_tiers()
        assert info.top_freq_cores() == frozenset({2, 3})

    def test_auto_uniform_cpufreq(self, tmp_path, monkeypatch):
        self._sys(tmp_path, monkeypatch)
        for core in range(4):
            d = tmp_path / f"devices/system/cpu/cpu{core}/cpufreq"
            d.mkdir(parents=True)
            (d / "cpuinfo_max_freq").write_text("3000000")
        info = probe(tmp_path, turbo=TurboSpec(mode="auto"))
        assert not info.has_freq_tiers()
        assert info.top_freq_cores() == frozenset()

    def test_manual_turbo_with_manual_locality(self, tmp_path, monkeypatch):
        """End-to-end: turbo:manual cores + npuN manual locality → reserved
        threads land on the manual turbo cores first.
        """
        import torchtitan_npu.extensions.affinity.topology as topo

        self._sys(tmp_path, monkeypatch, cores="0-15")
        monkeypatch.setattr(topo, "_run_npu_smi_topo", lambda dirs: None)
        info = probe(
            tmp_path,
            turbo=TurboSpec(mode="manual", cores=frozenset({2, 3, 4, 5})),
            conf="2,turbo:2-5,npu0:0-7",
            device_count=1,
        )
        assert info.npu_local_cores == {0: frozenset(range(8))}
        assert info.top_freq_cores() == frozenset({2, 3, 4, 5})
        p = plan(info, npu_id=0, rank=0, world_size=1)
        assert set(p.assignments.values()) == {2, 3, 4, 5}
        assert p.numa_aware


class TestDomainPartition:
    """Domain-as-partition: rank r's cores are exactly domain r when the
    per-device domains are one-per-rank and pairwise disjoint; otherwise
    the stride fallback keeps the old behavior.
    """

    def _info(self, usable, freq=None, domains=None):
        return TopologyInfo(
            usable=frozenset(usable),
            freq=freq or dict.fromkeys(usable, 0),
            numa_nodes={0: frozenset(usable)},
            npu_local_cores=domains,
        )

    def test_main_lands_on_domain_first_core(self):
        info = self._info(range(16), domains={0: frozenset(range(8)), 1: frozenset(range(8, 16))})
        p0 = plan(info, npu_id=0, rank=0, world_size=2)
        p1 = plan(info, npu_id=1, rank=1, world_size=2)
        assert p0.assignments == {"main": 0, "acl": 1, "release": 2, "watchdog": 3}
        assert p1.assignments == {"main": 8, "acl": 9, "release": 10, "watchdog": 11}
        assert p0.numa_aware and p1.numa_aware
        d0 = set(p0.assignments.values()) | p0.other_pool
        d1 = set(p1.assignments.values()) | p1.other_pool
        assert d0 & d1 == set()
        assert d0 | d1 == set(range(16))

    def test_partition_uses_npu_id_not_rank(self):
        """Review A2: the domain branch keys on the rank's OWN device when
        known (npu_id — what current_device() reports), falling back to the
        rank convention only when it is not; _assist_region() mirrors this,
        so the early first-touch domain and the final plan agree.
        """
        info = self._info(range(16), domains={0: frozenset(range(8)), 1: frozenset(range(8, 16))})
        p1 = plan(info, npu_id=0, rank=1, world_size=2)
        assert p1.assignments["main"] == 0  # device 0's domain, not rank 1's
        # device unknown: rank convention takes over
        p2 = plan(info, npu_id=None, rank=1, world_size=2)
        assert p2.assignments["main"] == 8

    def test_freq_priority_within_domain(self):
        freq = dict.fromkeys(range(16), 2600000)
        freq.update({10: 3500000, 13: 3500000})
        info = self._info(range(16), freq=freq, domains={0: frozenset(range(8)), 1: frozenset(range(8, 16))})
        p1 = plan(info, npu_id=1, rank=1, world_size=2)
        assert p1.assignments == {"main": 10, "acl": 13, "release": 8, "watchdog": 9}

    def test_single_rank_owns_its_domain(self):
        info = self._info(range(16), domains={0: frozenset(range(8))})
        p = plan(info, npu_id=0, rank=0, world_size=1)
        assert p.assignments == {"main": 0, "acl": 1, "release": 2, "watchdog": 3}
        assert p.other_pool == frozenset(range(4, 8))

    def test_overlapping_domains_preserve_shared_locality(self, caplog):
        info = self._info(
            range(16),
            domains={0: frozenset(range(11)), 1: frozenset(range(5, 16))},
        )
        p0 = plan(info, npu_id=0, rank=0, world_size=2)
        p1 = plan(info, npu_id=1, rank=1, world_size=2)
        assert p1.assignments["main"] == 5
        d0 = set(p0.assignments.values()) | p0.other_pool
        d1 = set(p1.assignments.values()) | p1.other_pool
        assert d0 & d1 == set(range(5, 11))
        assert d0 | d1 == set(range(16))
        assert "exclusivity is unverified" in caplog.text

    def test_missing_domain_falls_back_to_stride(self):
        info = self._info(range(16), domains={0: frozenset(range(8)), 2: frozenset(range(8, 16))})
        p1 = plan(info, npu_id=None, rank=1, world_size=2)
        assert p1.assignments["main"] == 1
        assert not p1.numa_aware

    def test_world_mismatch_preserves_locality(self):
        info = self._info(range(16), domains={0: frozenset(range(16))})
        p1 = plan(info, npu_id=0, rank=1, world_size=2)
        assert p1.assignments["main"] == 0

    def test_unknown_device_ownership_preserves_domain(self):
        info = self._info(range(40), domains={0: frozenset(range(40))})
        p1 = plan(info, npu_id=0, rank=1, world_size=2)
        assert p1.reserved | p1.other_pool == frozenset(range(40))


class TestAssistRegion:
    """Mode-1 assist: the main thread binds inside this rank's device domain
    when the node runs one rank per device; otherwise the usable share.
    """

    def _info(self, usable, domains):
        return TopologyInfo(
            usable=frozenset(usable),
            freq=dict.fromkeys(usable, 0),
            numa_nodes={0: frozenset(usable)},
            npu_local_cores=domains,
        )

    def test_manual_node_level_domain_as_written(self):
        """The reported case: node-level ranges shared by four devices are
        used as written (official manual semantics — no split).
        """
        domains = {r: frozenset(range(288, 384)) if r < 4 else frozenset(range(96, 192)) for r in range(8)}
        info = self._info(range(384), domains)
        assert _assist_region(info, 0, 0, 8) == frozenset(range(288, 384))
        assert _assist_region(info, 5, 5, 8) == frozenset(range(96, 192))

    def test_domain_keyed_on_device_not_rank(self):
        domains = {r: frozenset(range(r * 12, r * 12 + 12)) for r in range(8)}
        info = self._info(range(96), domains)
        assert _assist_region(info, 3, 7, 8) == frozenset(range(36, 48))

    def test_isolation_keeps_device_locality(self):
        info = self._info(range(384), {0: frozenset(range(96, 120))})
        assert _assist_region(info, 0, 4, 8) == frozenset(range(96, 120))

    def test_missing_domain_or_identity_falls_back_to_share(self):
        info = self._info(range(16), {0: frozenset(range(4))})
        assert _assist_region(info, None, 1, 2) == frozenset(range(1, 16, 2))
        assert _assist_region(info, None, 0, 2) == frozenset(range(4))


class TestResolveNpuId:
    def test_current_device(self, monkeypatch):
        import sys
        import types

        fake = types.ModuleType("torch_npu")
        fake.npu = types.SimpleNamespace(current_device=lambda: 3)
        monkeypatch.setitem(sys.modules, "torch_npu", fake)
        assert _resolve_npu_id() == 3

    def test_local_rank_fallback(self, monkeypatch):
        import sys

        monkeypatch.setitem(sys.modules, "torch_npu", None)
        monkeypatch.setenv("LOCAL_RANK", "5")
        # single-visible-device environments (qrun 1-card reservations)
        # intentionally resolve to logical 0 — unpick the ambient value
        monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
        assert _resolve_npu_id() == 5

    def test_unresolvable(self, monkeypatch):
        import sys

        monkeypatch.setitem(sys.modules, "torch_npu", None)
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        assert _resolve_npu_id() is None


class TestBugHostRegression:
    """The reported bug: 4 NUMA × 96 cores, 8 NPUs, uniform frequency.

    Before the fix, only rank1's main landed inside its device slice (193);
    ranks 0/2-7 all collapsed onto NUMA0's lowest core ids (0, 2, 3, ... 7).
    """

    CORES = range(384)

    def _slices(self):
        return {
            0: frozenset(range(0, 24)),
            1: frozenset(range(192, 216)),
            2: frozenset(range(96, 120)),
            3: frozenset(range(120, 144)),
            4: frozenset(range(288, 312)),
            5: frozenset(range(312, 336)),
            6: frozenset(range(336, 360)),
            7: frozenset(range(360, 384)),
        }

    def _info(self, npu_local):
        return TopologyInfo(
            usable=frozenset(self.CORES),
            freq=dict.fromkeys(self.CORES, 3000000),
            numa_nodes={
                0: frozenset(range(0, 96)),
                1: frozenset(range(96, 192)),
                2: frozenset(range(192, 288)),
                3: frozenset(range(288, 384)),
            },
            npu_local_cores=npu_local,
        )

    def test_mains_land_in_their_device_slice(self):
        info = self._info(self._slices())
        mains = {}
        for rank in range(8):
            p = plan(info, npu_id=rank, rank=rank, world_size=8)
            mains[rank] = p.assignments["main"]
            assert p.assignments["main"] in info.npu_local_cores[rank]
            assert p.assignments["acl"] in info.npu_local_cores[rank]
            assert p.assignments["release"] in info.npu_local_cores[rank]
        # the reported symptom: mains clustered on 0-7 with rank1 stuck at 193
        assert sorted(mains.values()) != list(range(8))
        assert mains[2] != 2


class TestEarlyBind:
    """Two-phase mount: early domain bind at TrainerEx init head."""

    def test_gates_mirror_start(self, monkeypatch):
        monkeypatch.setenv("CPU_AFFINITY_CONF", "0")
        assert AffinityExtension.early_start() is None
        monkeypatch.setenv("CPU_AFFINITY_CONF", "2,turbo:off,lazy_bind:0")
        assert AffinityExtension.early_start() is None

    def test_early_binds_domain_and_mode1_finalize_keeps_it(self, monkeypatch):
        """Early phase binds the whole domain with native binding OFF; mode 1
        finalize leaves that bind as the final state.
        """
        bound = {}

        def fake_bind_main(region, *, official_reset=True):
            bound["region"] = frozenset(region)
            bound["official_reset"] = official_reset
            return BindResult(success=True, bound={"main": -1}, failures=[], tids={})

        monkeypatch.setenv("CPU_AFFINITY_CONF", "1,turbo:auto")
        monkeypatch.setattr("torchtitan_npu.extensions.affinity.bind_main", fake_bind_main)
        monkeypatch.setattr("torchtitan_npu.extensions.affinity._bind_all_current_threads", lambda r: 7)
        ext = AffinityExtension.early_start()
        assert ext is not None
        assert bound["region"]  # main bound to a non-empty domain
        assert bound["official_reset"] is False  # early never enables native binding
        monkeypatch.setattr(
            "torchtitan_npu.extensions.affinity.bind_all",
            lambda p: BindResult(success=True, bound={}, failures=[], tids={}),
        )
        out = ext.finalize()
        assert out is ext  # mode 1: finalize must not rebind or narrow

    def test_early_resolves_device_from_env_not_current_device(self, monkeypatch):
        """set_device runs inside super().__init__(), so current_device() is 0
        for every rank at the early mount; the device must come from env:
        the LOGICAL index (position in ASCEND_RT_VISIBLE_DEVICES — the view
        current_device() and the topology probe both use), never from
        torch_npu.
        """
        captured = {}

        def fake_region(info, npu_id, rank, world):
            captured["npu_id"] = npu_id
            return frozenset({10, 11})

        monkeypatch.setenv("CPU_AFFINITY_CONF", "1,turbo:auto")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4")  # isolation: logical 0
        monkeypatch.setattr("torchtitan_npu.extensions.affinity._assist_region", fake_region)
        monkeypatch.setattr(
            "torchtitan_npu.extensions.affinity.bind_main",
            lambda r, official_reset=True: BindResult(success=True, bound={}, failures=[], tids={}),
        )
        monkeypatch.setattr("torchtitan_npu.extensions.affinity._bind_all_current_threads", lambda r: 1)
        assert AffinityExtension.early_start() is not None
        assert captured["npu_id"] == 0  # one visible device → logical 0
        # multiple visible devices: rank convention maps rank → logical
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6,7")
        assert _early_npu_id(2) == 2
        # unset: every device visible, logical == physical == rank
        monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
        assert _early_npu_id(5) == 5

    def test_early_does_not_enable_native_binding(self, monkeypatch):
        """kStartMainThreadBind must stay OFF during the init window: with it
        on, CANN/HCCL/DeepEP threads born inside super().__init__() land on
        NUMA-blind native slices and first-touch on the wrong node.
        """
        resets, bound_tids = [], []
        monkeypatch.setenv("CPU_AFFINITY_CONF", "1,turbo:auto")
        monkeypatch.setenv("LOCAL_RANK", "3")
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
        monkeypatch.setattr("torchtitan_npu.extensions.affinity._assist_region", lambda *a: frozenset({10, 11}))
        monkeypatch.setattr(
            "torchtitan_npu.extensions.affinity.binder._official_reset",
            lambda: resets.append(1) or True,
        )
        monkeypatch.setattr(
            "torchtitan_npu.extensions.affinity.binder._bind_tid",
            lambda tid, cores, label: bound_tids.append(tid) or True,
        )
        monkeypatch.setattr("torchtitan_npu.extensions.affinity._bind_all_current_threads", lambda r: 2)
        assert AffinityExtension.early_start() is not None
        assert not resets  # native binding never enabled in the early phase
        # main thread still bound — by its native TID, which is what
        # bind_main records and binds in one and the same thread
        assert bound_tids == [threading.get_native_id()]

    def test_bind_all_current_threads_rehomes_every_task(self, monkeypatch):
        """taskset -a semantics: every /proc/self/task entry gets the region."""
        calls = []
        monkeypatch.setattr(
            "torchtitan_npu.extensions.affinity.Path",
            lambda *args: SimpleNamespace(iterdir=lambda: [SimpleNamespace(name="123"), SimpleNamespace(name="456")]),
        )
        monkeypatch.setattr(
            "torchtitan_npu.extensions.affinity.os.sched_setaffinity",
            lambda tid, region: calls.append((tid, frozenset(region))),
        )
        n = _bind_all_current_threads(frozenset({5, 6}))
        assert n >= 1  # at least this pytest thread
        assert all(r == frozenset({5, 6}) for _, r in calls)
        assert _bind_all_current_threads(frozenset()) == 0  # empty region: no-op

    def test_mode2_finalize_teaches_daemon_the_early_domain(self, monkeypatch):
        """Threads rehomed onto the whole domain by the early phase carry a
        mask the daemon does not classify; finalize must pass it as a victim
        signature so those threads move into the pool instead of wandering
        onto the reserved cores.
        """
        captured = {}

        class FakeDaemon:
            def __init__(self, info, plan, *, reserved_tids, victim_masks):
                captured["victim_masks"] = victim_masks

            def start(self):
                pass

        monkeypatch.setenv("CPU_AFFINITY_CONF", "2,turbo:auto")
        monkeypatch.setenv("LOCAL_RANK", "1")
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
        region = frozenset({20, 21})
        monkeypatch.setattr("torchtitan_npu.extensions.affinity._assist_region", lambda *a: region)
        monkeypatch.setattr(
            "torchtitan_npu.extensions.affinity.bind_main",
            lambda r, official_reset=True: BindResult(success=True, bound={}, failures=[], tids={}),
        )
        monkeypatch.setattr("torchtitan_npu.extensions.affinity._bind_all_current_threads", lambda r: 1)
        monkeypatch.setattr("torchtitan_npu.extensions.affinity._resolve_npu_id", lambda: 1)
        monkeypatch.setattr(
            "torchtitan_npu.extensions.affinity.bind_all",
            lambda p: BindResult(success=True, bound={"main": 20}, failures=[], tids={"main": 123}),
        )
        monkeypatch.setattr("torchtitan_npu.extensions.affinity.AffinityDaemon", FakeDaemon)
        ext = AffinityExtension.early_start()
        assert ext is not None
        out = ext.finalize()
        assert out is ext
        assert region in captured["victim_masks"]


class TestReviewBatch1:
    """Regression cases for the PR-1396 review round (mechanical batch)."""

    def test_assist_region_block_zero_shares_usable(self):
        """usable < world: an empty share would make sched_setaffinity raise
        EINVAL; the usable set is shared instead (review C1).
        """
        info = TopologyInfo(
            usable=frozenset({0, 1}),
            freq={0: 3000000, 1: 3000000},
            numa_nodes={0: frozenset({0, 1})},
            npu_local_cores=None,
        )
        assert _assist_region(info, None, 0, 4) == frozenset({0, 1})

    def test_manual_covers_all_then_npu_smi_never_runs(self, monkeypatch):
        """Short-circuit (review B1): once manual segments resolve every
        device, the npu-smi subprocess source is never even attempted.
        """
        import torchtitan_npu.extensions.affinity.topology as topo

        # npu1 must be in range for the manual ceiling — hermetic against
        # ambient single-visible-device reservations (qrun injects VD)
        monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
        smi_calls = []

        def fake_smi(dirs):
            smi_calls.append(1)
            return "NPU0 X 0-3\nNPU1 X 4-7"

        monkeypatch.setattr(topo, "_run_npu_smi_topo", fake_smi)
        out, source = topo._probe_npu_local(frozenset(range(8)), "2,npu0:0-3,npu1:4-7", 2)
        assert out == {0: frozenset(range(4)), 1: frozenset(range(4, 8))}
        assert not smi_calls  # short-circuited: npu-smi untouched
        assert source == "manual(2)"

    def test_run_npu_smi_topo_rejects_nonzero_exit(self, monkeypatch):
        """Review B4: usage/error text on stdout with rc!=0 is never returned."""
        import torchtitan_npu.extensions.affinity.topology as topo

        class P:
            stdout = "Usage: npu-smi ..."
            returncode = 1

        monkeypatch.setattr(topo.subprocess, "run", lambda argv, **kw: P())
        assert _run_npu_smi_topo([]) is None

    def test_run_npu_smi_topo_no_dirs_skips_duplicate_attempt(self, monkeypatch):
        """Review B4: with no driver dirs, the env-augmented attempt is
        identical to the first and must be skipped — only the direct
        call plus the distinct absolute-path candidates run.
        """
        import torchtitan_npu.extensions.affinity.topology as topo

        calls = []

        class P:
            stdout = ""
            returncode = 1

        def fake_run(argv, **kw):
            calls.append((argv, kw.get("env")))
            return P()

        monkeypatch.setattr(topo.subprocess, "run", fake_run)
        assert _run_npu_smi_topo([]) is None
        argvs = [tuple(argv) for argv, _ in calls]
        assert argvs[0] == ("npu-smi", "info", "-t", "topo")
        # direct + one call per absolute candidate, all distinct, all on
        # the base env (no augmented duplicate)
        assert argvs[1:] == [(p, "info", "-t", "topo") for p in _NPU_SMI_ABS]
        assert len(argvs) == len(set(argvs))
        assert all(env is calls[0][1] for _, env in calls)


class TestReviewBatch2:
    """Regression cases for the design round: logical device keys (A1/A2)
    and the npu-smi affinity-column guard (B3).
    """

    def test_visible_devices_remapped_to_logical_keys(self, monkeypatch):
        """A1: with ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 the probe's npu-smi
        results (physical 0..7) re-key onto LOGICAL 0..3 with the VISIBLE
        cards' domains — not physical 0..3's (the reviewer's scenario).
        """
        import torchtitan_npu.extensions.affinity.topology as topo

        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6,7")
        monkeypatch.setattr(
            topo, "_run_npu_smi_topo", lambda dirs: "\n".join(f"NPU{i} X {i * 100}-{i * 100 + 23}" for i in range(8))
        )
        out, source = topo._probe_npu_local(frozenset(range(800)), None, 4)
        # logical 0 = physical card 4's domain (400-423), NOT card 0's
        assert out == {
            0: frozenset(range(400, 424)),
            1: frozenset(range(500, 524)),
            2: frozenset(range(600, 624)),
            3: frozenset(range(700, 724)),
        }
        assert source == "npu-smi(4)"

    def test_manual_segments_remapped_to_logical_keys(self, monkeypatch):
        """A1: manual npuN: segments are physical card ids as printed by
        npu-smi; under a visible-devices restriction they re-key onto the
        logical indices the planner/assist both use.
        """
        import torchtitan_npu.extensions.affinity.topology as topo

        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6,7")
        monkeypatch.setattr(topo, "_run_npu_smi_topo", lambda dirs: None)
        out, source = topo._probe_npu_local(
            frozenset(range(800)),
            "2,turbo:auto,npu4:400-423,npu5:500-523",
            2,
        )
        assert out == {0: frozenset(range(400, 424)), 1: frozenset(range(500, 524))}
        assert source == "manual(2)"

    def test_visible_unset_is_identity(self, monkeypatch):
        """A1: with no ASCEND_RT_VISIBLE_DEVICES the re-key is identity —
        the measured full-visibility scenario is byte-for-byte unchanged.
        """
        import torchtitan_npu.extensions.affinity.topology as topo

        monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
        monkeypatch.setattr(topo, "_run_npu_smi_topo", lambda dirs: "NPU0 X 0-3\nNPU1 X 4-7")
        out, _ = topo._probe_npu_local(frozenset(range(8)), None, 2)
        assert out == {0: frozenset(range(4)), 1: frozenset(range(4, 8))}

    def test_planner_and_assist_share_the_domain_key(self):
        """A2: plan() and _assist_region() must agree for any (npu_id, rank)
        — the phase-1 first-touch domain equals the phase-2 plan's domain.
        """
        info = TopologyInfo(
            usable=frozenset(range(16)),
            freq=dict.fromkeys(range(16), 3000000),
            numa_nodes={0: frozenset(range(8)), 1: frozenset(range(8, 16))},
            npu_local_cores={0: frozenset(range(8)), 1: frozenset(range(8, 16))},
        )
        for npu_id, rank in ((0, 1), (1, 0), (1, 1), (None, 1)):
            early = _assist_region(info, npu_id, rank, 2)
            p = plan(info, npu_id=npu_id, rank=rank, world_size=2)
            planned = p.other_pool | set(p.assignments.values())
            assert early == planned, f"npu_id={npu_id} rank={rank}"

    def test_npu_smi_na_affinity_skips_not_grabs(self):
        """B3: with the header ending at the affinity column, an N/A cell
        skips the row instead of grabbing an unrelated numeric column.
        """
        header = "NPU0 NPU1 NPU2 NPU3 CPU Affinity\n"
        text = header + "NPU0 X X X N/A\nNPU1 X X X 4-7\n"
        out = _parse_npu_smi_topo(text, frozenset(range(8)))
        assert out == {1: frozenset(range(4, 8))}  # NPU0 skipped, NPU1 kept

    def test_npu_smi_numeric_trailing_column_not_grabbed(self):
        """B3: a format whose rows end in a bare NUMA/Socket ID after the
        affinity column: the guard requires a dash/comma mid-row, so a stray
        single number is never mistaken for a one-core affinity.
        """
        # header without a trailing Affinity column → legacy reversed scan
        text = "NPU\tHBM\tNUMA\tAffinity\n0\t64G\t3\tN/A\n1\t64G\t1\t4-7\n"
        out = _parse_npu_smi_topo(text, frozenset(range(8)))
        assert out == {1: frozenset(range(4, 8))}  # N/A row skipped

    def test_npu_smi_legacy_bare_trailing_number_still_works(self):
        """B3 compat: the trailing token stays acceptable in legacy mode
        (single-core affinities print as a bare number).
        """
        text = "NPU0 0-3\nNPU1 7\n"
        out = _parse_npu_smi_topo(text, frozenset(range(8)))
        assert out == {0: frozenset(range(4)), 1: frozenset({7})}


class TestRegionSafety:
    def test_global_split_precedes_visibility_filter(self, monkeypatch):
        """Shared physical ranges are split on the FULL physical map before
        the visibility re-key: with only card 4 visible, its 24-core slice
        of the shared 96-191 range (not the whole range) is logical 0.
        """
        import torchtitan_npu.extensions.affinity.topology as topo

        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4")
        text = "\n".join(f"NPU{i} X {'288-383' if i < 4 else '96-191'}" for i in range(8))
        monkeypatch.setattr(topo, "_run_npu_smi_topo", lambda dirs: text)
        domains, source = topo._probe_npu_local(frozenset(range(384)), "2,turbo:auto", 1)
        assert domains == {0: frozenset(range(96, 120))}
        assert source == "npu-smi(1)"

    def test_runtime_failure_resolves_isolated_logical_zero(self, monkeypatch):
        import sys

        monkeypatch.setitem(sys.modules, "torch_npu", None)
        monkeypatch.setenv("LOCAL_RANK", "4")
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4")
        assert _resolve_npu_id() == 0
        monkeypatch.setenv("LOCAL_RANK", "invalid")
        assert _resolve_npu_id() is None

    @pytest.mark.parametrize("visible", [None, "0", "4"], ids=["all-visible", "shared-card", "isolated-card"])
    def test_physical_split_precedes_visibility(self, monkeypatch, visible):
        import torchtitan_npu.extensions.affinity.topology as topo

        monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
        text = "\n".join(f"NPU{i} X {'288-383' if i < 4 else '96-191'}" for i in range(8))
        monkeypatch.setattr(topo, "_run_npu_smi_topo", lambda dirs: text)
        expected = [288, 312, 336, 360, 96, 120, 144, 168]
        seen = set()
        for rank in range(8):
            physical = rank if visible != "0" else 0
            if visible is not None:
                monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", str(physical))
            domains, source = topo._probe_npu_local(frozenset(range(384)), "2,turbo:auto", 8 if visible is None else 1)
            logical = rank if visible is None else 0
            info = TopologyInfo(frozenset(range(384)), {}, {}, domains, source)
            region = _assist_region(info, logical, rank, 8)
            assert region == frozenset(range(expected[physical], expected[physical] + 24))
            p = plan(info, npu_id=logical, rank=rank, world_size=8)
            assert p.reserved | p.other_pool == region
            if visible != "0":
                assert not seen & region
            seen.update(region)

    @pytest.mark.parametrize("device", [-1, 9], ids=["negative", "missing"])
    def test_invalid_device_uses_rank_share_not_another_device(self, device, caplog):
        info = TopologyInfo(frozenset(range(16)), {}, {}, {0: frozenset(range(8)), 1: frozenset(range(8, 16))})
        p = plan(info, npu_id=device, rank=1, world_size=2)
        assert p.reserved | p.other_pool == frozenset(range(1, 16, 2))
        assert not p.numa_aware
        assert "no usable domain" in caplog.text

    @pytest.mark.parametrize(
        "domains", [None, {0: frozenset({6}), 1: frozenset({6})}], ids=["no-domain", "tiny-shared"]
    )
    def test_tiny_regions_never_expand(self, domains):
        info = TopologyInfo(frozenset(range(8)), {7: 99}, {}, domains)
        for rank in range(12):
            early = _assist_region(info, 0, rank, 12)
            p = plan(info, npu_id=0, rank=rank, world_size=12)
            assert p.reserved | p.other_pool == early
            assert early == (frozenset({6}) if domains else info.usable)

    def test_saved_early_region_wins_over_changed_device(self, caplog):
        info = TopologyInfo(frozenset(range(16)), {}, {}, {0: frozenset(range(8)), 1: frozenset(range(8, 16))})
        p = plan(info, npu_id=1, rank=0, world_size=2, region=frozenset(range(8)))
        assert p.reserved | p.other_pool == frozenset(range(8))
        assert "retaining early" in caplog.text

    def test_manual_physical_shared_ranges_are_not_split(self, monkeypatch, caplog):
        import torchtitan_npu.extensions.affinity.topology as topo

        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5")
        domains, source = topo._probe_npu_local(frozenset(range(384)), "2,npu4:96-143,npu5:96-143", 2)
        info = TopologyInfo(frozenset(range(384)), {}, {}, domains, source)
        for rank in range(2):
            p = plan(info, npu_id=rank, rank=rank, world_size=2)
            assert p.reserved | p.other_pool == frozenset(range(96, 144))
        assert "exclusivity is unverified" in caplog.text


class TestLifecycleSafety:
    @pytest.fixture
    def mounted(self, monkeypatch):
        import torchtitan_npu.extensions.affinity as aff

        monkeypatch.setattr(aff, "sys", SimpleNamespace(platform="linux"))
        monkeypatch.setenv("CPU_AFFINITY_CONF", "2,turbo:auto")
        monkeypatch.setenv("LOCAL_RANK", "4")
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4")
        info = TopologyInfo(frozenset(range(384)), {}, {}, {0: frozenset(range(96, 120))})
        monkeypatch.setattr(AffinityExtension, "_probe", lambda *args: info)
        monkeypatch.setattr(aff, "bind_main", Mock(return_value=BindResult(True, {}, [])), raising=False)
        monkeypatch.setattr(aff, "bind_all", Mock(return_value=BindResult(True, {}, [])), raising=False)
        monkeypatch.setattr(aff, "make_plan", plan, raising=False)
        monkeypatch.setattr(aff, "AffinityDaemon", Mock(), raising=False)
        monkeypatch.setattr(aff, "_bind_all_current_threads", lambda region: 1)
        monkeypatch.setattr(aff, "_resolve_npu_id", lambda: 0)
        monkeypatch.setattr(aff, "_victim_signatures", lambda info: frozenset())
        return aff

    @pytest.mark.parametrize("entry", ["early_start", "start"])
    @pytest.mark.parametrize("failure", ["_probe", "_assist_region", "bind_main"])
    def test_early_failure_is_logged_and_returns_none(self, mounted, monkeypatch, caplog, entry, failure):
        target = AffinityExtension if failure == "_probe" else mounted
        monkeypatch.setattr(target, failure, Mock(side_effect=RuntimeError("injected")))
        assert getattr(AffinityExtension, entry)() is None
        assert "early bind disabled" in caplog.text

    @pytest.mark.parametrize("failure", ["make_plan", "bind_all", "daemon-start"])
    def test_finalize_failure_keeps_stoppable_extension(self, mounted, monkeypatch, caplog, failure):
        ext = AffinityExtension.early_start()
        if failure == "daemon-start":
            mounted.AffinityDaemon.return_value.start.side_effect = RuntimeError("injected")
        else:
            monkeypatch.setattr(mounted, failure, Mock(side_effect=RuntimeError("injected")))
        assert ext.finalize() is ext
        assert "finalize disabled" in caplog.text
        if failure == "daemon-start":
            mounted.AffinityDaemon.return_value._thread = None
            ext.stop()
            mounted.AffinityDaemon.return_value.stop.assert_called_once()
            assert ext._daemon is None

    def test_final_plan_stays_inside_early_and_mode1_has_no_daemon(self, mounted, monkeypatch):
        ext = AffinityExtension.early_start()
        ext.finalize()
        p = mounted.bind_all.call_args.args[0]
        assert p.reserved | p.other_pool == frozenset(range(96, 120))
        assert p.reserved | p.other_pool <= ext._early_region
        mounted.AffinityDaemon.reset_mock()
        monkeypatch.setenv("CPU_AFFINITY_CONF", "1,turbo:auto")
        AffinityExtension.start()
        mounted.AffinityDaemon.assert_not_called()

    @pytest.mark.parametrize("cores", [4, 8], ids=["empty-pool", "worker-pool"])
    @pytest.mark.parametrize("fail", [False, True], ids=["bound", "bind-failed"])
    def test_daemon_self_placement_and_stop(self, monkeypatch, caplog, cores, fail):
        import torchtitan_npu.extensions.affinity.daemon as mod

        info = TopologyInfo(frozenset(range(32)), {}, {}, {0: frozenset(range(8, 8 + cores))})
        p = plan(info, npu_id=0)
        setter = Mock(side_effect=OSError("injected") if fail else None)
        monkeypatch.setattr(mod.os, "sched_setaffinity", setter, raising=False)
        d = AffinityDaemon(info, p)
        monkeypatch.setattr(d, "_one_round", lambda: None)
        ext = AffinityExtension()
        ext._daemon = d
        d.start()
        thread = d._thread
        ext.stop()
        ext.stop()
        assert not thread.is_alive()
        assert ext._daemon is None
        setter.assert_called_once_with(
            thread.native_id, frozenset(range(12, 16)) if cores == 8 else frozenset(range(8, 12))
        )
        assert thread.native_id in d._rules.reserved_tids
        if fail:
            assert "self placement failed" in caplog.text

    def test_stop_timeout_retains_thread(self, caplog):
        info = TopologyInfo(frozenset(range(8)), {}, {}, None)
        d = AffinityDaemon(info, plan(info))
        thread = Mock()
        thread.is_alive.return_value = True
        d._thread = thread
        d.stop()
        assert d._thread is thread
        assert "timed out" in caplog.text
        thread.is_alive.return_value = False
        d.stop()
        assert d._thread is None


def test_trainer_affinity_wiring_order_and_cleanup():
    """Static wiring contract, not execution of Trainer or model allocation."""
    import ast

    path = Path(__file__).resolve().parents[4] / "torchtitan_npu/extensions/torchtitan/trainer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    trainer = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TrainerEx")
    init = next(n for n in trainer.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    calls = [(ast.unparse(n.func), n.lineno) for n in ast.walk(init) if isinstance(n, ast.Call)]
    early = next(line for name, line in calls if name == "AffinityExtension.early_start")
    allocations = [
        line
        for name, line in calls
        if name in ("self._initialize_trainer", "PinnedFlatPool", "apply_quantization_converter")
    ]
    final = next(line for name, line in calls if name == "self.affinity.finalize")
    assert allocations and early < min(allocations) <= max(allocations) < final
    # no single-phase retry: the tail must only finalize a live extension,
    # never re-run early_start() through AffinityExtension.start() (that
    # duplicated the disabled log on every default run and re-blocked
    # startup when the early probe had failed)
    assert not any(name == "AffinityExtension.start" for name, _ in calls)
    close = next(n for n in trainer.body if isinstance(n, ast.FunctionDef) and n.name == "close")
    text = ast.unparse(close)
    assert "getattr(affinity, 'stop', None)" in text
    loop = next(n for n in ast.walk(close) if isinstance(n, ast.For))
    assert any(isinstance(n, ast.Try) and n.handlers for n in ast.walk(loop))
