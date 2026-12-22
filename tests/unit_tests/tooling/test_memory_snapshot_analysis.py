# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Core regression tests for memory snapshot analysis skill."""

import csv
import json
import pickle
import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[3] / ".agents/skills/memory-snapshot-analysis/scripts/analyze_memory_snapshot.py"
)
pytestmark = pytest.mark.tooling


def _f(name, filename="model.py"):
    return [{"name": name, "filename": filename, "line": 1}]


def _ev(action, addr, size, frames=(), **extra):
    return {"action": action, "addr": addr, "size": size, "frames": list(frames), **extra}


def _blk(addr, size, state="active_allocated", frames=()):
    return {"address": addr, "size": size, "state": state, "frames": list(frames)}


def _seg(device, blocks):
    return {
        "device": device,
        "total_size": sum(b["size"] for b in blocks),
        "allocated_size": sum(b["size"] for b in blocks if b["state"] == "active_allocated"),
        "active_size": sum(b["size"] for b in blocks if b["state"] != "inactive"),
        "blocks": blocks,
    }


def _run(tmp_path, snapshot, *options, check=True, plot=False):
    path = tmp_path / "snapshot.pickle"
    path.write_bytes(pickle.dumps(snapshot))
    base = [sys.executable, str(SCRIPT), str(path), "--output-dir", str(tmp_path)]
    cmd = [*base, *([] if plot else ["--no-plot"]), *options]
    res = subprocess.run(cmd, capture_output=True, text=True, check=check)
    if not check:
        return res
    payload = json.loads((tmp_path / "snapshot_analysis.json").read_text(encoding="utf-8"))
    with (tmp_path / "snapshot_timeline.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return payload, rows, res.stderr


def _html(tmp_path):
    page = (tmp_path / "snapshot_analysis.html").read_text(encoding="utf-8")
    raw = re.search(r'<script id="memory-data" type="application/json">(.*?)</script>', page).group(1)
    return page, json.loads(raw)


def test_replay_lifecycle_reserved_and_downsampling(tmp_path):
    ckpt = "torch/utils/checkpoint.py"
    events = [
        _ev("segment_alloc", 10000, 1024),
        _ev("alloc", 1024, 512, _f("checkpoint", ckpt)),
        _ev("segment_map", 20000, 2048),
        _ev("free_requested", 1024, 512, _f("backward")),
        _ev("alloc", 2048, 256, _f("recompute_fn", ckpt)),
        _ev("free_completed", 1024, 512, _f("backward")),
        _ev("segment_free", 10000, 1024),
        _ev("alloc", 1024, 128),  # reuses addr 1024 without frames
        _ev("free_completed", 2048, 256, _f("backward")),
        _ev("segment_unmap", 21024, 1024),
    ]
    seg = _seg(0, [_blk(1024, 128, frames=_f("_fused_adam")), _blk(2048, 1408, "inactive")])
    payload, rows, _ = _run(tmp_path, {"device_traces": [events], "segments": [seg]}, "--max-points", "1")

    # 512B reserved before history; active peak (768) & reserved peak (3584) survive downsampling.
    assert (payload["dynamic_peak"]["bytes"], payload["dynamic_peak"]["event_index"]) == (768, 4)
    assert payload["dynamic_peak"]["by_category"] == {"activation_checkpoint": 512, "activation_recompute": 256}
    assert (payload["reserved_history"]["initial_bytes"], payload["reserved_history"]["final_bytes"]) == (512, 1536)
    assert payload["reserved_history"]["peak"] == {"bytes": 3584, "event_index": 2, "trace_event_index": 2}
    assert payload["final_active"]["by_category"] == {"optimizer_state": 128}
    assert any(int(r["event_index"]) == 4 and int(r["dynamic_total_bytes"]) == 768 for r in rows)
    assert any(int(r["event_index"]) == 2 and int(r["reserved_bytes"]) == 3584 for r in rows)
    cats = payload["timeline"]["category_order"]
    for row in rows:
        assert sum(int(row[c]) for c in cats) == int(row["dynamic_total_bytes"])
        assert float(row["dynamic_total_gib"]) == int(row["dynamic_total_bytes"]) / 1024**3
        assert float(row["reserved_gib"]) == int(row["reserved_bytes"]) / 1024**3
    dyn = payload["timeline"]["category_dynamics"]["activation_checkpoint"]
    assert (dyn["active_interval_count"], dyn["zero_return_count"], dyn["post_peak_min_bytes"]) == (1, 1, 0)


@pytest.mark.parametrize("state", ["active_awaiting_free", "active_pending_free"])
def test_pending_free_baseline_and_reconciliation(tmp_path, state):
    events = [
        _ev("alloc", 1024, 512, _f("backward")),
        _ev("free_requested", 1024, 512),
        _ev("alloc", 2048, 256),  # traced stackless -> workspace_unknown, dead in final segments
        _ev("alloc", 3072, 128, _f("_fused_adam")),
    ]
    blocks = [
        _blk(1024, 512, state, _f("backward")),
        _blk(2048, 256, "inactive"),
        _blk(3072, 128, frames=_f("_fused_adam")),
        _blk(4096, 64),  # untraced stackless -> inferred weight baseline
    ]
    snap = {"device_traces": [events], "segments": [_seg(0, blocks)]}
    payload, _, _ = _run(tmp_path, snap, "--weight-baseline-bytes", "4096")

    s = payload["snapshot"]
    assert (s["active_bytes"], s["allocated_bytes"], s["pending_free_bytes"], s["inactive_bytes"]) == (
        704,
        192,
        512,
        256,
    )
    assert payload["static"]["weight_baseline_overridden"] is True
    assert payload["static"]["inferred_weight_baseline_bytes"] == 64
    assert payload["dynamic_peak"]["estimated_absolute_active_bytes"] == 4992
    assert payload["diagnostics"]["replay_segment_gap_bytes"] == 256
    top_final = [(a["address"], a["size_bytes"], a["state"]) for a in payload["top_final_allocations"]]
    assert top_final == [(1024, 512, state), (3072, 128, "active_allocated"), (4096, 64, "active_allocated")]
    assert payload["top_replay_final_allocations"][0]["size_bytes"] == 512
    assert "workspace_unknown" not in payload["final_active"]["by_category"]


def test_oom_preserves_failure_state_and_reports(tmp_path):
    events = [
        {"action": "snapshot"},
        _ev("segment_alloc", 10000, 4096),
        _ev("alloc", 10, 100, _f("forward"), stream=1),
        _ev("alloc", 20, 200, _f("backward"), stream=2),
        _ev("free_requested", 10, 100),
        _ev("oom", 99999, 8192, _f("cross_entropy"), device_free=32, stream=3),
        _ev("free_completed", 10, 100),
        _ev("free_completed", 20, 200),
        _ev("alloc", 20, 50, _f("_fused_adam"), stream=3),
        _ev("oom", None, 2048),
        _ev("free_completed", 20, 50),
    ]
    snap = {"device_traces": [events], "segments": [_seg(0, [_blk(10000, 4096, "inactive")])]}
    payload, rows, _ = _run(tmp_path, snap, "--max-points", "1")

    ooms = payload["oom_events"]
    assert [item["requested_bytes"] for item in ooms] == [8192, 2048]
    assert [item["device_free_bytes"] for item in ooms] == [32, None]
    assert [(item["event_index"], item["trace_event_index"]) for item in ooms] == [(4, 5), (8, 9)]
    assert [item["state_before"]["dynamic_bytes"] for item in ooms] == [300, 50]
    assert [item["state_before"]["reserved_bytes"] for item in ooms] == [4096, 4096]
    assert [item["state_before"]["observed_pending_free_bytes"] for item in ooms] == [100, 0]
    assert (payload["replay"]["alloc_count"], payload["dynamic_peak"]["bytes"]) == (3, 300)
    assert [int(r["event_index"]) for r in rows if r["action"] == "oom"] == [4, 8]
    page, data = _html(tmp_path)
    assert [p["oom"] for p in data["points"] if p["action"] == "oom"] == ooms and "OOM 现场" in page
    report = (tmp_path / "snapshot_analysis.md").read_text(encoding="utf-8")
    assert "8.000 KiB" in report and "cross_entropy (model.py:1)" in report


def test_html_streams_and_escaped_source_review(tmp_path):
    events = [
        _ev("segment_alloc", 10, 1024),
        _ev("alloc", 10, 100, _f("forward"), stream=1),
        _ev("alloc", 20, 200, _f("backward"), stream=2),
        _ev("free_requested", 10, 100, stream=2),
        _ev("free_completed", 10, 100, stream=2),
        _ev("alloc", 30, 50),
    ]
    seg = _seg(0, [_blk(20, 200), _blk(30, 50), _blk(40, 774, "inactive")])
    review = tmp_path / "review.md"
    review.write_text("## 源码核验\n\n<script>alert(1)</script>", encoding="utf-8")
    opts = ("--weight-baseline-bytes", "400", "--source-review", str(review))
    payload, rows, _ = _run(tmp_path, {"device_traces": [events], "segments": [seg]}, *opts)

    page, data = _html(tmp_path)
    assert [s["label"] for s in data["streams"]] == ["流 1", "流 2", "未知分配流"]
    assert data["points"][3]["streams"] == {"stream:1": 100, "stream:2": 200}
    assert data["points"][4]["streams"] == {"stream:2": 200}
    assert data["points"][5]["streams"] == {"stream:2": 200, "unknown": 50}
    assert [sum(p["streams"].values()) for p in data["points"]] == [int(r["dynamic_total_bytes"]) for r in rows]
    assert data["baseline"] == 400 and Path(payload["source_review"]["path"]).resolve() == review.resolve()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page and "<script>alert(1)</script>" not in page


def test_default_classification_rules_cover_core_categories(tmp_path):
    ckpt = "torch/utils/checkpoint.py"
    samples = [
        (1, "fsdp_communication", _f("foreach_all_gather", "torch/distributed/fsdp/_fsdp_collectives.py")),
        (2, "forward_working_set", _f("forward", "models/moe/experts.py") + _f("forward_backward_step")),
        (3, "activation_checkpoint", _f("forward", "models/transformer.py") + _f("checkpoint", ckpt)),
        (4, "activation_recompute", _f("forward") + _f("recompute_fn", ckpt)),
        (5, "backward_intermediate", _f("custom_kernel_post_backward") + _f("backward")),
        (6, "gradient", _f("post_backward", "torch/distributed/fsdp/_fsdp_param_group.py")),
        (7, "optimizer_state", _f("_zeropower_via_newtonschulz", "torchtitan/distributed/flex_shard/dist_muon.py")),
        (8, "other", _f("save_checkpoint", "training/checkpoint.py")),
    ]
    events = [_ev("alloc", i * 1024, i * 64, frames) for i, _, frames in samples]
    payload, _, _ = _run(tmp_path, {"device_traces": [events], "segments": []})
    assert payload["dynamic_peak"]["by_category"] == {cat: i * 64 for i, cat, _ in samples}


def test_custom_rules_and_invalid_inputs_fail_cleanly(tmp_path):
    r1 = dict(name="vendor_op", plot_label="Vendor", color="#123456", exact_names="forward")
    r1.update(required_files="vendor/op.py", stop_names="CLOSURE")
    rules_path = tmp_path / "rules.json"
    rules_path.write_text(json.dumps({"rules": [r1, {"name": "generic_fwd", "names": ["forward"]}]}))
    events = [
        _ev("alloc", 1024, 128, _f("forward", "vendor/op.py")),
        _ev("alloc", 2048, 256, _f("closure", "train.py") + _f("forward", "vendor/op.py")),
    ]
    snap = {"device_traces": [events], "segments": [_seg(0, [_blk(1024, 128), _blk(2048, 256)])]}

    payload, _, _ = _run(tmp_path, snap, "--rules", str(rules_path))
    rules_path.write_text(json.dumps({"rules": payload["rules"]}))
    restored, _, _ = _run(tmp_path, snap, "--rules", str(rules_path))
    _, data = _html(tmp_path)
    expected = {"vendor_op": 128, "generic_fwd": 256}
    assert payload["dynamic_peak"]["by_category"] == restored["dynamic_peak"]["by_category"] == expected
    assert data["categories"][0] == {"key": "vendor_op", "label": "Vendor", "color": "#123456"}
    assert data["points"][0]["reserved"] is None

    miss = str(tmp_path / "missing.md")
    bad_cases = [
        ("no_seg", {"device_traces": [[_ev("alloc", 1, 64)]]}, (), "segments"),
        ("bad_seg", {"device_traces": [[]], "segments": [{"device": 0, "total_size": 1}]}, (), "allocated_size"),
        ("no_rev", {"device_traces": [], "segments": []}, ("--source-review", miss), "missing.md"),
    ]
    for name, bad_snap, opts, token in bad_cases:
        d = tmp_path / name
        d.mkdir()
        res = _run(d, bad_snap, *opts, check=False)
        assert res.returncode == 2 and token in res.stderr and not (d / "snapshot_analysis.json").exists()

    for name, rule in [("reserved", {"name": "active", "names": ["forward"]}), ("bad_type", {"name": "x", "names": 5})]:
        d = tmp_path / name
        d.mkdir()
        p = d / "rules.json"
        p.write_text(json.dumps({"rules": [rule]}))
        res = _run(d, {"device_traces": [], "segments": []}, "--rules", str(p), check=False)
        assert res.returncode == 2 and "Traceback" not in res.stderr and not (d / "snapshot_analysis.json").exists()


def test_trace_selection_empty_trace_and_missing_segments(tmp_path):
    d1, d2, d3 = tmp_path / "d1", tmp_path / "d2", tmp_path / "d3"
    for d in (d1, d2, d3):
        d.mkdir()

    # Multi-device dict traces select requested device and keep raw trace_event_index.
    t1 = [{"action": "snapshot"}, _ev("segment_map", 2048, 1024), _ev("alloc", 2048, 128, _f("forward"))]
    traces = {"0": [_ev("segment_alloc", 8192, 16384)], "1": t1}
    segs = [_seg(0, [_blk(8192, 16384, "inactive")]), _seg(1, [_blk(2048, 128), _blk(4096, 1920, "inactive")])]
    p1, _, _ = _run(d1, {"device_traces": traces, "segments": segs}, "--trace-index", "1")
    got = (p1["trace_index"], p1["reserved_history"]["final_bytes"], p1["dynamic_peak"]["trace_event_index"])
    assert got == (1, 2048, 2)

    # Empty device_traces falls back to static segments-only report.
    s2 = _seg(0, [_blk(1024, 512), _blk(2048, 128, frames=_f("_fused_adam"))])
    p2, rows2, err2 = _run(d2, {"device_traces": [], "segments": [s2]})
    page2, data2 = _html(d2)
    assert p2["trace_index"] is None and p2["diagnostics"]["peak_available"] is False and rows2 == []
    assert p2["snapshot"]["active_bytes"] == 640 and p2["final_active"]["by_category"] == {"optimizer_state": 128}
    assert data2["points"] == [] and "没有可回放的事件" in page2 and err2

    # Missing segments for selected device warns without fabricating static totals.
    s3 = {"device_traces": [[_ev("alloc", 1024, 10, _f("forward"))]], "segments": [_seg(1, [_blk(2048, 10)])]}
    p3, _, err3 = _run(d3, s3)
    assert p3["snapshot"]["no_matching_segments_for_selected_device"] is True and p3["snapshot"]["active_bytes"] == 0
    assert "没有与所选设备 0 匹配的 segment" in err3


def test_cli_generates_png_when_matplotlib_available(tmp_path):
    image = pytest.importorskip("matplotlib.image")
    mb = 1024**2
    ev = [_ev("segment_alloc", 8192, 8 * mb), _ev("alloc", 8192, 4 * mb, _f("forward")), _ev("alloc", 16384, 4096)]
    seg = _seg(0, [_blk(8192, 4 * mb, frames=_f("forward")), _blk(16384, 4 * mb, "inactive")])
    _run(tmp_path, {"device_traces": [ev], "segments": [seg]}, "--max-points", "1", plot=True)

    png = tmp_path / "snapshot_timeline.png"
    md = (tmp_path / "snapshot_analysis.md").read_text(encoding="utf-8")
    assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") and image.imread(png).shape[:2] == (1680, 2720)
    assert "![内存占用与类别曲线](snapshot_timeline.png)" in md
    assert 'src="data:image/png;base64,' in (tmp_path / "snapshot_analysis.html").read_text(encoding="utf-8")
