# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Allocator lifecycle fixtures with independently counted live bytes."""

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


def _frames(name, filename="model.py"):
    return [{"name": name, "filename": filename, "line": 1}]


def _event(action, addr, size, frames=()):
    return {"action": action, "addr": addr, "size": size, "frames": list(frames)}


def _block(addr, size, state="active_allocated", frames=()):
    return {"address": addr, "size": size, "state": state, "frames": list(frames)}


def _segment(device, blocks):
    return {
        "device": device,
        "total_size": sum(b["size"] for b in blocks),
        "allocated_size": sum(b["size"] for b in blocks if b["state"] == "active_allocated"),
        "active_size": sum(b["size"] for b in blocks if b["state"] != "inactive"),
        "blocks": blocks,
    }


def _run(tmp_path, snapshot, *options):
    path = tmp_path / "snapshot.pickle"
    path.write_bytes(pickle.dumps(snapshot))
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(path), "--output-dir", str(tmp_path), "--no-plot", *options],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads((tmp_path / "snapshot_analysis.json").read_text())
    with (tmp_path / "snapshot_timeline.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    return payload, rows, result.stderr


def test_html_contains_sampled_category_values_and_escaped_report(tmp_path):
    snapshot = {
        "device_traces": [
            [
                _event("segment_alloc", 1, 1024),
                _event("alloc", 1, 100, _frames("forward")),
                _event("alloc", 2, 200, _frames("backward")),
            ]
        ],
        "segments": [_segment(0, [_block(1, 100), _block(2, 200), _block(3, 724, "inactive")])],
    }
    review = tmp_path / "review.md"
    review.write_text("## 实现核验\n\n<script>alert(1)</script>", encoding="utf-8")
    _, rows, _ = _run(tmp_path, snapshot, "--max-points", "1", "--source-review", str(review))

    page = (tmp_path / "snapshot_analysis.html").read_text(encoding="utf-8")
    encoded = re.search(r'<script id="memory-data" type="application/json">(.*?)</script>', page).group(1)
    data = json.loads(encoded)
    peak = next(p for p in data["points"] if p["event"] == 2)

    assert peak["active"] == 300
    assert peak["reserved"] == 1024
    assert peak["categories"] == {"forward_working_set": 100, "backward_intermediate": 200}
    assert [p["event"] for p in data["points"]] == [int(row["event_index"]) for row in rows]
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<script>alert(1)</script>" not in page


def test_html_without_trace_explains_interactive_chart_is_unavailable(tmp_path):
    snapshot = {"device_traces": [], "segments": [_segment(0, [_block(1, 100)])]}

    _run(tmp_path, snapshot)

    page = (tmp_path / "snapshot_analysis.html").read_text(encoding="utf-8")
    encoded = re.search(r'<script id="memory-data" type="application/json">(.*?)</script>', page).group(1)
    assert json.loads(encoded)["points"] == []
    assert "没有可回放的事件" in page


def test_html_uses_custom_rule_and_does_not_invent_reserved_history(tmp_path):
    rules = tmp_path / "rules.json"
    rules.write_text(
        json.dumps(
            {
                "rules": [
                    {
                        "name": "custom",
                        "label": "自定义",
                        "plot_label": "Custom",
                        "color": "#123456",
                        "names": ["custom_op"],
                    }
                ]
            }
        )
    )
    snapshot = {
        "device_traces": [[_event("alloc", 1, 256, _frames("custom_op"))]],
        "segments": [_segment(0, [_block(1, 256)])],
    }

    _run(tmp_path, snapshot, "--rules", str(rules))

    page = (tmp_path / "snapshot_analysis.html").read_text(encoding="utf-8")
    encoded = re.search(r'<script id="memory-data" type="application/json">(.*?)</script>', page).group(1)
    data = json.loads(encoded)
    assert data["categories"] == [{"key": "custom", "label": "Custom", "color": "#123456"}]
    assert data["points"][0]["categories"] == {"custom": 256}
    assert data["points"][0]["reserved"] is None


def test_html_streams_follow_allocations_until_free_completed(tmp_path):
    events = [
        {**_event("alloc", 10, 100, _frames("forward")), "stream": 1},
        {**_event("alloc", 20, 200, _frames("backward")), "stream": 2},
        {**_event("free_requested", 10, 100), "stream": 2},
        {**_event("free_completed", 10, 100), "stream": 2},
        _event("alloc", 30, 50),
        {**_event("alloc", 20, 30), "stream": 1},
    ]
    snapshot = {"device_traces": [events], "segments": [_segment(0, [_block(20, 30), _block(30, 50), _block(40, 400)])]}

    _, rows, _ = _run(tmp_path, snapshot, "--weight-baseline-bytes", "400")

    page = (tmp_path / "snapshot_analysis.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r'<script id="memory-data" type="application/json">(.*?)</script>', page).group(1))
    assert [s["label"] for s in data["streams"]] == ["流 1", "流 2", "未知分配流"]
    assert data["points"][2]["streams"] == {"stream:1": 100, "stream:2": 200}
    assert data["points"][3]["streams"] == {"stream:2": 200}
    assert data["points"][5]["streams"] == {"stream:1": 30, "unknown": 50}
    assert all(
        sum(point["streams"].values()) == int(row["dynamic_total_bytes"])
        for point, row in zip(data["points"], rows, strict=False)
    )
    assert data["baseline"] == 400


def test_allocation_site_and_async_lifetime_survive_downsampling(tmp_path):
    events = [
        _event("alloc", 1024, 512, _frames("checkpoint", "torch/utils/checkpoint.py")),
        _event("free_requested", 1024, 512, _frames("backward")),
        _event("alloc", 2048, 256, _frames("recompute_fn", "torch/utils/checkpoint.py")),
        _event("free_completed", 1024, 512, _frames("backward")),
        _event("alloc", 1024, 128, _frames("forward")),
        _event("free_completed", 2048, 256, _frames("backward")),
    ]
    snapshot = {"device_traces": [events], "segments": [_segment(0, [_block(1024, 128)])]}

    payload, rows, _ = _run(tmp_path, snapshot, "--max-points", "1")

    assert payload["dynamic_peak"]["bytes"] == 768
    assert payload["dynamic_peak"]["event_index"] == 2
    assert payload["dynamic_peak"]["by_category"] == {"activation_checkpoint": 512, "activation_recompute": 256}
    assert payload["static"]["weight_baseline_bytes"] == 0
    assert payload["final_active"]["by_category"] == {"forward_working_set": 128}
    assert any(int(row["event_index"]) == 2 and int(row["dynamic_total_bytes"]) == 768 for row in rows)
    for row in rows:
        assert sum(int(row[c]) for c in payload["timeline"]["category_order"]) == int(row["dynamic_total_bytes"])
        assert float(row["dynamic_total_gib"]) == int(row["dynamic_total_bytes"]) / 1024**3


def test_segment_frames_do_not_leak_into_reused_address_history(tmp_path):
    events = [
        _event("alloc", 1024, 512),
        _event("free_completed", 1024, 512, _frames("backward")),
        _event("alloc", 1024, 128),
    ]
    snapshot = {
        "device_traces": [events],
        "segments": [_segment(0, [_block(1024, 128, frames=_frames("_fused_adam"))])],
    }

    payload, _, _ = _run(tmp_path, snapshot)

    assert payload["dynamic_peak"]["bytes"] == 512
    assert payload["dynamic_peak"]["by_category"] == {"workspace_unknown": 512}
    assert payload["final_active"]["by_category"] == {"optimizer_state": 128}


def test_traced_stackless_allocation_is_dynamic_not_weight_baseline(tmp_path):
    snapshot = {
        "device_traces": [[_event("alloc", 1024, 512)]],
        "segments": [_segment(0, [_block(1024, 512), _block(2048, 256)])],
    }

    payload, _, stderr = _run(tmp_path, snapshot)

    assert payload["static"]["weight_baseline_bytes"] == 256
    assert payload["dynamic_peak"]["estimated_absolute_active_bytes"] == 768
    assert payload["final_active"]["by_category"] == {"workspace_unknown": 512}
    assert payload["warnings"] and stderr


@pytest.mark.parametrize("state", ["active_awaiting_free", "active_pending_free"], ids=["official", "legacy_alias"])
@pytest.mark.parametrize("with_trace", [True, False], ids=["trace", "segments_only"])
def test_pending_free_remains_active_and_is_excluded_from_cache(tmp_path, state, with_trace):
    snapshot = {
        "device_traces": [
            [
                _event("alloc", 1024, 512, _frames("backward")),
                _event("free_requested", 1024, 512),
                _event("alloc", 2048, 256, _frames("_fused_adam")),
            ]
        ],
        "segments": [
            _segment(
                0,
                [
                    _block(1024, 512, state, _frames("backward")),
                    _block(2048, 256, frames=_frames("_fused_adam")),
                    _block(4096, 256, "inactive"),
                ],
            )
        ],
    }
    if not with_trace:
        snapshot["device_traces"] = []

    payload, _, _ = _run(tmp_path, snapshot)

    assert payload["snapshot"]["active_bytes"] == 768
    assert payload["snapshot"]["allocated_bytes"] == 256
    assert payload["snapshot"]["pending_free_bytes"] == 512
    assert payload["snapshot"]["inactive_bytes"] == 256
    assert payload["final_active"]["by_category"] == {"backward_intermediate": 512, "optimizer_state": 256}
    assert payload["final_active"]["estimated_active_bytes"] == 768
    assert payload["static"]["active_by_category"] == {"backward_intermediate": 512, "optimizer_state": 256}
    allocations = payload["top_final_allocations"]
    assert [(item["address"], item["size_bytes"], item["state"]) for item in allocations] == [
        (1024, 512, state),
        (2048, 256, "active_allocated"),
    ]


def test_oom_preserves_failure_state_through_cleanup_reuse_and_downsampling(tmp_path):
    events = [
        {"action": "snapshot"},
        _event("segment_alloc", 10000, 4096),
        {**_event("alloc", 10, 100, _frames("forward")), "stream": 1},
        {**_event("alloc", 20, 200, _frames("backward")), "stream": 2},
        _event("free_requested", 10, 100),
        {**_event("oom", 99999, 8192, _frames("cross_entropy")), "device_free": 32, "stream": 3},
        _event("free_completed", 10, 100),
        _event("oom", 16, 4096),
        _event("free_completed", 20, 200),
        _event("segment_free", 10000, 4096),
        _event("segment_alloc", 20000, 1024),
        {**_event("alloc", 20, 50, _frames("_fused_adam")), "stream": 3},
        _event("oom", None, 2048),
        _event("free_completed", 20, 50),
    ]
    snapshot = {"device_traces": [events], "segments": [_segment(0, [_block(20000, 1024, "inactive")])]}

    payload, rows, _ = _run(tmp_path, snapshot, "--max-points", "1")

    failures = payload["oom_events"]
    assert [item["requested_bytes"] for item in failures] == [8192, 4096, 2048]
    assert [item["device_free_bytes"] for item in failures] == [32, None, None]
    assert [(item["event_index"], item["trace_event_index"]) for item in failures] == [(4, 5), (6, 7), (11, 12)]
    assert failures[0]["frames"] == _frames("cross_entropy")
    assert failures[0]["stream"] == 3
    assert [item["state_before"]["dynamic_bytes"] for item in failures] == [300, 200, 50]
    assert [item["state_before"]["reserved_bytes"] for item in failures] == [4096, 4096, 1024]
    assert [item["state_before"]["observed_pending_free_bytes"] for item in failures] == [100, 0, 0]
    assert failures[0]["state_before"]["by_category"] == {"forward_working_set": 100, "backward_intermediate": 200}
    pending = next(item for item in failures[0]["state_before"]["top_allocations"] if item["address"] == 10)
    assert (pending["size_bytes"], pending["alloc_event_index"], pending["stream"], pending["pending_free"]) == (
        100,
        1,
        1,
        True,
    )
    reused = failures[2]["state_before"]["top_allocations"]
    assert len(reused) == 1
    assert (reused[0]["address"], reused[0]["size_bytes"], reused[0]["alloc_event_index"], reused[0]["category"]) == (
        20,
        50,
        10,
        "optimizer_state",
    )
    assert payload["replay"]["alloc_count"] == 3
    assert payload["replay"]["duplicate_alloc"] == payload["replay"]["unmatched_free_completed"] == 0
    assert payload["dynamic_peak"]["bytes"] == 300
    assert payload["dynamic_peak"]["event_index"] == 2
    assert payload["snapshot"]["active_bytes"] == payload["final_active"]["dynamic_bytes"] == 0
    oom_rows = [row for row in rows if row["action"] == "oom"]
    assert [int(row["event_index"]) for row in oom_rows] == [4, 6, 11]
    assert all(row["addr"] == "" for row in oom_rows)
    assert [int(row["dynamic_total_bytes"]) for row in oom_rows] == [300, 200, 50]
    page = (tmp_path / "snapshot_analysis.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r'<script id="memory-data" type="application/json">(.*?)</script>', page).group(1))
    points = [point for point in data["points"] if point["action"] == "oom"]
    assert [point["oom"] for point in points] == failures
    assert points[0]["streams"] == {"stream:1": 100, "stream:2": 200}
    assert points[-1]["streams"] == {"stream:3": 50}
    assert "OOM 现场" in page
    report = (tmp_path / "snapshot_analysis.md").read_text(encoding="utf-8")
    assert "8.000 KiB" in report and "cross_entropy (model.py:1)" in report
    assert "不能代替 OOM 现场" in report


@pytest.mark.parametrize(
    "segment_events", [[], [_event("segment_alloc", 8192, 2048)]], ids=["missing_history", "negative_initial"]
)
def test_oom_without_prior_allocations_keeps_unknown_history_and_static_pending_block(tmp_path, segment_events):
    snapshot = {
        "device_traces": [[*segment_events, _event("oom", 64, 4096)]],
        "segments": [_segment(0, [_block(1024, 512, "active_awaiting_free")])],
    }

    payload, rows, stderr = _run(tmp_path, snapshot)

    failure = payload["oom_events"][0]
    assert failure["requested_bytes"] == 4096
    assert failure["device_free_bytes"] is None
    assert failure["state_before"]["reserved_bytes"] is None
    assert failure["state_before"]["dynamic_bytes"] == 0
    assert failure["state_before"]["observed_pending_free_bytes"] == 0
    assert failure["state_before"]["top_allocations"] == []
    assert payload["diagnostics"]["peak_available"] is False
    assert payload["replay"]["alloc_count"] == 0
    assert payload["static"]["weight_baseline_bytes"] == 0
    assert payload["snapshot"]["pending_free_bytes"] == 512
    assert payload["final_active"]["by_category"] == {"workspace_unknown": 512}
    assert payload["top_final_allocations"][0]["state"] == "active_awaiting_free"
    assert all(row["reserved_bytes"] == "" for row in rows)
    assert "没有分配或释放事件" in stderr


def test_selected_nonempty_trace_uses_only_its_device_segments(tmp_path):
    snapshot = {
        "device_traces": [[], [_event("alloc", 2048, 512)]],
        "segments": [_segment(0, [_block(1024, 1024)]), _segment(1, [_block(2048, 512)])],
    }

    payload, _, _ = _run(tmp_path, snapshot, "--trace-index", "0")

    assert payload["trace_index"] == 1
    assert payload["snapshot"]["reserved_bytes"] == 512
    assert payload["static"]["segment_count"] == 1
    assert payload["static"]["weight_baseline_bytes"] == 0
    assert payload["snapshot"]["no_matching_segments_for_selected_device"] is False


@pytest.mark.parametrize("released", [False, True], ids=["live_replay", "released_before_snapshot"])
def test_missing_selected_device_segments_reports_zero_with_warning(tmp_path, released):
    events = [_event("alloc", 1024, 10, _frames("forward"))]
    if released:
        events.append(_event("free_completed", 1024, 10))
    snapshot = {"device_traces": [events], "segments": [_segment(1, [_block(2048, 10)])]}

    payload, _, stderr = _run(tmp_path, snapshot)

    assert payload["trace_index"] == 0
    assert payload["static"]["segment_count"] == 0
    assert payload["snapshot"]["no_matching_segments_for_selected_device"] is True
    assert {key: payload["snapshot"][key] for key in ("reserved_bytes", "allocated_bytes", "active_bytes")} == {
        "reserved_bytes": 0,
        "allocated_bytes": 0,
        "active_bytes": 0,
    }
    assert payload["dynamic_peak"]["bytes"] == 10
    assert "没有与所选设备 0 匹配的 segment" in stderr
    assert "不能仅凭零值判断快照结束时的占用" in (tmp_path / "snapshot_analysis.md").read_text()


@pytest.mark.parametrize(
    ("frames", "category"),
    [
        (_frames("foreach_all_gather", "torch/distributed/fsdp/_fsdp_collectives.py"), "fsdp_communication"),
        (_frames("forward", "models/moe/experts.py") + _frames("forward_backward_step"), "forward_working_set"),
        (_frames("cross_entropy") + _frames("forward_backward_step"), "forward_working_set"),
        (_frames("apply", "torch/autograd/function.py") + _frames("forward_backward_step"), "other"),
        (
            _frames("forward")
            + _frames("recompute_fn", "torch/utils/checkpoint.py")
            + _frames("custom_kernel_post_backward"),
            "activation_recompute",
        ),
        (_frames("custom_kernel_post_backward") + _frames("backward"), "backward_intermediate"),
        (_frames("post_backward", "torch/distributed/fsdp/_fsdp_param_group.py"), "gradient"),
        (_frames("_zeropower_via_newtonschulz", "torchtitan/distributed/flex_shard/dist_muon.py"), "optimizer_state"),
        (_frames("append_bucket", "torchtitan_npu/override/common/optimizer.py"), "optimizer_state"),
        (
            _frames("wait_for_unshard", "torch/distributed/fsdp/_fsdp_param_group.py")
            + _frames("checkpoint", "torch/utils/checkpoint.py"),
            "fsdp_communication",
        ),
        (
            _frames("all_gather_into_tensor", "torch/distributed/distributed_c10d.py")
            + _frames("forward", "models/transformer.py"),
            "forward_working_set",
        ),
        (_frames("prefetch", "input_pipeline.py"), "other"),
        (_frames("post_backward", "custom_autograd.py") + _frames("backward"), "backward_intermediate"),
        (_frames("save_checkpoint", "training/checkpoint.py"), "other"),
        (_frames("replay", "torch/cuda/graphs.py"), "other"),
        (
            _frames("save_for_backward", "torch/autograd/function.py") + _frames("forward", "models/convolution.py"),
            "forward_working_set",
        ),
        (
            _frames("forward", "models/convolution.py")
            + _frames("closure", "train.py")
            + _frames("step", "torch/optim/lbfgs.py"),
            "forward_working_set",
        ),
        (
            _frames("_engine_run_backward", "torch/autograd/graph.py")
            + _frames("closure", "train.py")
            + _frames("step", "torch/optim/lbfgs.py"),
            "backward_intermediate",
        ),
        (_frames("_single_tensor_sgd", "torch/optim/sgd.py"), "optimizer_state"),
        (_frames("_init_group", "torch/optim/adamw.py"), "optimizer_state"),
        (_frames("_add_grad", "torch/optim/lbfgs.py") + _frames("step", "torch/optim/lbfgs.py"), "optimizer_state"),
        (
            _frames("forward", "models/convolution.py")
            + _frames("backward", "torch/utils/checkpoint.py")
            + _frames("_engine_run_backward", "torch/autograd/graph.py"),
            "activation_recompute",
        ),
        (
            _frames("_engine_run_backward", "torch/autograd/graph.py")
            + _frames("backward", "torch/utils/checkpoint.py"),
            "backward_intermediate",
        ),
        (
            _frames("forward", "models/transformer.py") + _frames("checkpoint", "torch/utils/checkpoint.py"),
            "activation_checkpoint",
        ),
        (
            _frames("prefetch", "input_pipeline.py") + _frames("_call_impl", "torch/distributed/fsdp/_fully_shard.py"),
            "other",
        ),
    ],
    ids=[
        "fsdp_all_gather",
        "moe_expert_forward",
        "loss_forward",
        "autograd_forward_apply",
        "checkpoint_recompute_nested_in_backward",
        "custom_backward_is_not_fsdp_reduce",
        "fsdp_post_backward",
        "muon_workspace",
        "optimizer_state_bucket",
        "fsdp_inside_checkpoint",
        "non_fsdp_collective",
        "input_prefetch",
        "custom_post_backward",
        "disk_checkpoint",
        "cuda_graph_replay",
        "regular_autograd_saved_tensor",
        "optimizer_closure_forward",
        "optimizer_closure_backward",
        "sgd_state",
        "adamw_state",
        "lbfgs_update",
        "reentrant_checkpoint_recompute",
        "reentrant_checkpoint_backward",
        "checkpoint_forward",
        "prefetch_requires_same_frame_framework_evidence",
    ],
)
def test_default_rules_require_specific_communication_or_backward_evidence(tmp_path, frames, category):
    payload, _, _ = _run(tmp_path, {"device_traces": [[_event("alloc", 1024, 512, frames)]], "segments": []})

    assert payload["dynamic_peak"]["by_category"] == {category: 512}


def test_custom_rule_context_and_callback_boundary_survive_json_round_trip(tmp_path):
    rules_path = tmp_path / "rules.json"
    rules_path.write_text(
        json.dumps(
            {
                "rules": [
                    {
                        "name": "vendor_operation",
                        "exact_names": "forward",
                        "required_files": "vendor/custom.py",
                        "stop_names": "CLOSURE",
                    },
                    {"name": "generic_forward", "names": ["forward"]},
                    {"name": "optimizer_state", "label": "应用缓存", "exact_names": "allocate_cache"},
                ]
            }
        )
    )
    snapshot = {
        "device_traces": [
            [
                _event("alloc", 1024, 128, _frames("forward", "vendor/custom.py")),
                _event("alloc", 2048, 256, _frames("forward", "network.py")),
                _event("alloc", 4096, 512, _frames("closure", "train.py") + _frames("forward", "vendor/custom.py")),
                _event("alloc", 8192, 64, _frames("allocate_cache", "application/cache.py")),
            ]
        ],
        "segments": [],
    }

    payload, _, _ = _run(tmp_path, snapshot, "--rules", str(rules_path))
    rules_path.write_text(json.dumps({"rules": payload["rules"]}))
    restored, _, _ = _run(tmp_path, snapshot, "--rules", str(rules_path))

    expected = {"vendor_operation": 128, "generic_forward": 768, "optimizer_state": 64}
    assert payload["dynamic_peak"]["by_category"] == expected
    assert restored["dynamic_peak"]["by_category"] == expected
    curves = {item["category"]: item for item in restored["curve_analysis"]}
    assert curves["optimizer_state"]["label"] == "应用缓存"
    assert "自定义" in curves["optimizer_state"]["meaning"]
    assert "优化器" not in curves["optimizer_state"]["meaning"]
    check = next(item for item in restored["diagnostics"]["checks"] if item["category"] == "optimizer_state")
    assert "应用缓存" in check["evidence"]
    assert "自定义" in check["action"]
    assert "优化器" not in " ".join((check["evidence"], check["action"], check["validation"]))


def test_empty_trace_reports_static_state_with_warning(tmp_path):
    snapshot = {
        "device_traces": [],
        "segments": [
            _segment(
                0,
                [
                    _block(1024, 512),
                    _block(2048, 128, frames=_frames("_fused_adam")),
                ],
            )
        ],
    }

    payload, rows, stderr = _run(tmp_path, snapshot)

    assert payload["snapshot"]["active_bytes"] == 640
    assert payload["dynamic_peak"]["event_index"] == -1
    assert payload["dynamic_peak"]["bytes"] == 0
    assert payload["diagnostics"]["peak_available"] is False
    assert payload["diagnostics"]["peak_classified_percent"] is None
    dynamics = payload["timeline"]["category_dynamics"]["forward_working_set"]
    assert dynamics["initial_bytes"] == dynamics["final_replay_bytes"] == 0
    assert dynamics["first_nonzero_event"] is dynamics["last_change_event"] is None
    assert dynamics["increase_count"] == dynamics["decrease_count"] == 0
    assert dynamics["active_interval_count"] == dynamics["zero_return_count"] == 0
    assert dynamics["post_peak_min_bytes"] is dynamics["post_peak_min_event"] is None
    assert payload["final_active"]["by_category"] == {"optimizer_state": 128}
    curves = {item["category"]: item for item in payload["curve_analysis"]}
    assert {"weight_baseline", "reserved", "optimizer_state"} <= curves.keys()
    assert rows == []
    assert payload["warnings"] and stderr


def test_missing_segments_fails_without_fabricating_static_totals(tmp_path):
    path = tmp_path / "snapshot.pickle"
    path.write_bytes(pickle.dumps({"device_traces": [[_event("alloc", 1024, 512)]]}))

    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(path), "--output-dir", str(tmp_path), "--no-plot"],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "segments" in result.stderr
    assert not (tmp_path / "snapshot_analysis.json").exists()


@pytest.mark.parametrize("missing", ["total_size", "allocated_size", "active_size", "blocks"])
def test_missing_selected_segment_field_fails_instead_of_reporting_zero(tmp_path, missing):
    segment = _segment(0, [_block(1024, 512)])
    del segment[missing]
    path = tmp_path / "snapshot.pickle"
    path.write_bytes(pickle.dumps({"device_traces": [[_event("alloc", 1024, 512)]], "segments": [segment]}))

    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(path), "--output-dir", str(tmp_path), "--no-plot"],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert missing in result.stderr
    assert not (tmp_path / "snapshot_analysis.json").exists()


def test_invalid_segment_fails_instead_of_reporting_zero(tmp_path):
    path = tmp_path / "snapshot.pickle"
    path.write_bytes(pickle.dumps({"device_traces": [[_event("alloc", 1024, 512)]], "segments": [None]}))

    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(path), "--output-dir", str(tmp_path), "--no-plot"],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "segment 0" in result.stderr
    assert not (tmp_path / "snapshot_analysis.json").exists()


def test_category_highwater_survives_envelope_away_from_total_peak(tmp_path):
    events = [
        _event("alloc", 1024, 128, _frames("load_batch")),
        _event("alloc", 2048, 1024, _frames("forward")),
        _event("free_completed", 2048, 1024),
        _event("alloc", 4096, 512, _frames("_single_tensor_sgd", "torch/optim/sgd.py")),
        _event("free_completed", 4096, 512),
        _event("alloc", 8192, 256, _frames("backward")),
    ]
    snapshot = {
        "device_traces": [events],
        "segments": [
            _segment(
                0,
                [
                    _block(1024, 128),
                    _block(2048, 1024, "inactive"),
                    _block(4096, 512, "inactive"),
                    _block(8192, 256),
                ],
            )
        ],
    }

    payload, rows, _ = _run(tmp_path, snapshot, "--max-points", "1")

    assert payload["dynamic_peak"]["bytes"] == 1152
    assert payload["dynamic_peak"]["by_category"] == {"other": 128, "forward_working_set": 1024}
    assert payload["timeline"]["category_peaks"]["optimizer_state"] == {
        "bytes": 512,
        "event_index": 3,
        "trace_event_index": 3,
    }
    assert any(int(row["event_index"]) == 3 and int(row["optimizer_state"]) == 512 for row in rows)
    assert payload["final_active"]["by_category"] == {"other": 128, "backward_intermediate": 256}
    assert any(check["category"] == "optimizer_state" for check in payload["diagnostics"]["checks"])
    report = (tmp_path / "snapshot_analysis.md").read_text()
    assert "512 B（事件 3）" in report


def test_cli_generates_png_with_downsampled_large_and_small_categories(tmp_path):
    image = pytest.importorskip("matplotlib.image")
    forward = _frames("forward")
    backward = _frames("backward")
    snapshot = {
        "device_traces": [
            [
                _event("segment_alloc", 8192, 8 * 1024**2),
                _event("alloc", 8192, 4 * 1024**2, forward),
                _event("alloc", 16384, 4096, backward),
                _event("free_completed", 16384, 4096),
            ]
        ],
        "segments": [
            _segment(
                0,
                [
                    _block(8192, 4 * 1024**2, frames=forward),
                    _block(16384, 4 * 1024**2, "inactive"),
                ],
            )
        ],
    }
    path = tmp_path / "snapshot.pickle"
    path.write_bytes(pickle.dumps(snapshot))

    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(path), "--output-dir", str(tmp_path), "--max-points", "1"],
        capture_output=True,
        text=True,
        check=True,
    )

    payload = json.loads((tmp_path / "snapshot_analysis.json").read_text())
    assert payload["timeline"]["category_peaks"]["forward_working_set"]["bytes"] == 4 * 1024**2
    assert payload["timeline"]["category_peaks"]["backward_intermediate"]["bytes"] == 4096
    png = tmp_path / "snapshot_timeline.png"
    assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert image.imread(png).shape[:2] == (1680, 2720)
    assert "![内存占用与类别曲线](snapshot_timeline.png)" in (tmp_path / "snapshot_analysis.md").read_text()
    assert 'src="data:image/png;base64,' in (tmp_path / "snapshot_analysis.html").read_text()
    assert "PNG 未生成" not in result.stderr
    assert "Glyph" not in result.stderr


def test_final_allocation_evidence_excludes_workspace_only_live_in_replay(tmp_path):
    snapshot = {
        "device_traces": [[_event("alloc", 1024, 512), _event("alloc", 2048, 128, _frames("_fused_adam"))]],
        "segments": [_segment(0, [_block(1024, 512, "inactive"), _block(2048, 128)])],
    }

    payload, _, _ = _run(tmp_path, snapshot)

    assert [(item["address"], item["size_bytes"]) for item in payload["top_final_allocations"]] == [(2048, 128)]
    assert payload["top_replay_final_allocations"][0]["size_bytes"] == 512
    assert payload["snapshot"]["inactive_cache_percent"] == 80
    assert payload["diagnostics"]["replay_segment_gap_bytes"] == 512
    assert payload["diagnostics"]["peak_unclassified_bytes"] == 512
    assert payload["diagnostics"]["peak_classified_percent"] == 20
    assert payload["final_active"]["dynamic_bytes"] == 128
    assert payload["final_active"]["replay_dynamic_bytes_before_segment_reconciliation"] == 640
    dynamics = payload["timeline"]["category_dynamics"]["workspace_unknown"]
    assert dynamics["initial_bytes"] == dynamics["final_replay_bytes"] == 512
    assert dynamics["post_peak_min_bytes"] == 512
    assert dynamics["post_peak_min_event"] == 0
    assert "workspace_unknown" not in payload["final_active"]["by_category"]
    assert payload["source_review"] is None
    report = (tmp_path / "snapshot_analysis.md").read_text()
    assert "未核验" in report
    assert "泄漏证据不足" in report


def test_report_explains_negative_replay_difference_and_estimated_peak(tmp_path):
    snapshot = {
        "device_traces": [[_event("alloc", 1024, 128, _frames("forward"))]],
        "segments": [_segment(0, [_block(1024, 512)])],
    }

    payload, _, _ = _run(tmp_path, snapshot)

    assert payload["diagnostics"]["replay_segment_gap_bytes"] == -384
    report = (tmp_path / "snapshot_analysis.md").read_text()
    assert "记录期间的激活内存峰值（估计） | **128 B**" in report
    assert "总峰值时的主要激活内存 | 前向计算内存 128 B" in report
    assert "分类激活内存不包含单列的权重基线" in report
    assert "回放结束时的分类激活内存比快照中少 **384 B**" in report


def test_external_baseline_preserves_measured_final_active(tmp_path):
    snapshot = {
        "device_traces": [[_event("alloc", 2048, 256, _frames("forward"))]],
        "segments": [_segment(0, [_block(1024, 128), _block(2048, 256)])],
    }

    payload, _, _ = _run(tmp_path, snapshot, "--weight-baseline-bytes", "4096")

    assert payload["static"]["weight_baseline_overridden"] is True
    assert payload["static"]["inferred_weight_baseline_bytes"] == 128
    assert payload["dynamic_peak"]["estimated_absolute_active_bytes"] == 4352
    assert payload["snapshot"]["active_bytes"] == 384
    assert sum(payload["static"]["active_by_category"].values()) == 384
    report = (tmp_path / "snapshot_analysis.md").read_text()
    assert "4.000 KiB（外部提供）" in report
    assert "无调用栈的持久分配 128 B" in report


@pytest.mark.parametrize("baseline", [None, 8192], ids=["inferred_baseline", "external_baseline"])
def test_reserved_tracks_segment_lifecycle_independently_of_tensor_frees(tmp_path, baseline):
    events = [
        _event("segment_alloc", 10000, 1024),
        _event("alloc", 10000, 128, _frames("forward")),
        _event("segment_map", 20000, 2048),
        _event("free_requested", 10000, 128),
        _event("free_completed", 10000, 128),
        _event("segment_free", 10000, 1024),
        _event("segment_unmap", 21024, 1024),
        _event("alloc", 20000, 64, _frames("forward")),
    ]
    snapshot = {
        "device_traces": [events],
        "segments": [
            _segment(
                0,
                [
                    _block(20000, 64),
                    _block(20064, 1472, "inactive"),
                ],
            )
        ],
    }
    options = [] if baseline is None else ["--weight-baseline-bytes", str(baseline)]

    payload, rows, _ = _run(tmp_path, snapshot, *options)

    # 512 bytes were already reserved before history began. Tensor frees only
    # reduce active bytes; segment releases return reserved memory to the device.
    assert [int(row["reserved_bytes"]) for row in rows] == [1536, 1536, 3584, 3584, 3584, 2560, 1536, 1536]
    assert [int(row["dynamic_total_bytes"]) for row in rows] == [0, 128, 128, 128, 0, 0, 0, 64]
    assert payload["reserved_history"]["initial_bytes"] == 512
    assert payload["reserved_history"]["final_bytes"] == 1536
    assert payload["reserved_history"]["peak"] == {"bytes": 3584, "event_index": 2, "trace_event_index": 2}
    assert payload["dynamic_peak"]["event_index"] == 1
    assert all(float(row["reserved_gib"]) == int(row["reserved_bytes"]) / 1024**3 for row in rows)


def test_reserved_peak_between_tensor_events_survives_downsampling(tmp_path):
    snapshot = {
        "device_traces": [
            [
                _event("alloc", 1024, 64, _frames("forward")),
                _event("segment_alloc", 8192, 4096),
                _event("segment_free", 8192, 4096),
                _event("alloc", 2048, 128, _frames("forward")),
            ]
        ],
        "segments": [
            _segment(
                0,
                [
                    _block(1024, 64),
                    _block(2048, 128),
                    _block(4096, 832, "inactive"),
                ],
            )
        ],
    }

    payload, rows, _ = _run(tmp_path, snapshot, "--max-points", "1")

    assert payload["reserved_history"]["peak"] == {"bytes": 5120, "event_index": 1, "trace_event_index": 1}
    assert any(int(row["event_index"]) == 1 and int(row["reserved_bytes"]) == 5120 for row in rows)
    assert int(rows[-1]["reserved_bytes"]) == 1024
    assert payload["dynamic_peak"]["event_index"] == 3


def test_reserved_uses_selected_device_and_preserves_raw_trace_indices(tmp_path):
    snapshot = {
        "device_traces": {
            "0": [
                _event("segment_alloc", 8192, 16384),
            ],
            "1": [
                {"action": "snapshot"},
                _event("segment_map", 2048, 1024),
                _event("alloc", 2048, 128, _frames("forward")),
            ],
        },
        "segments": [
            _segment(0, [_block(8192, 16384, "inactive")]),
            _segment(1, [_block(2048, 128), _block(4096, 1920, "inactive")]),
        ],
    }

    payload, rows, _ = _run(tmp_path, snapshot, "--trace-index", "1")

    assert payload["reserved_history"]["initial_bytes"] == 1024
    assert payload["reserved_history"]["final_bytes"] == 2048
    assert [int(row["reserved_bytes"]) for row in rows] == [2048, 2048]
    assert payload["reserved_history"]["peak"] == {"bytes": 2048, "event_index": 0, "trace_event_index": 1}
    assert payload["dynamic_peak"]["event_index"] == 1
    assert payload["dynamic_peak"]["trace_event_index"] == 2


@pytest.mark.parametrize(
    "segment_events",
    [
        [],
        [_event("segment_alloc", 8192, 2048)],
        [_event("segment_free", 8192, 2048), _event("segment_alloc", 8192, 2048)],
        [_event("segment_map", 8192, 0)],
    ],
    ids=["missing_history", "negative_initial", "negative_intermediate", "invalid_size"],
)
def test_unavailable_reserved_history_keeps_final_value_without_fabricating_curve(tmp_path, segment_events):
    snapshot = {
        "device_traces": [[*segment_events, _event("alloc", 1024, 128, _frames("forward"))]],
        "segments": [_segment(0, [_block(1024, 128), _block(2048, 896, "inactive")])],
    }

    payload, rows, stderr = _run(tmp_path, snapshot)

    assert payload["reserved_history"]["available"] is False
    assert payload["reserved_history"]["initial_bytes"] is None
    assert payload["reserved_history"]["peak"] is None
    assert payload["reserved_history"]["final_bytes"] == 1024
    assert all(row["reserved_bytes"] == row["reserved_gib"] == "" for row in rows)
    assert "仅标出快照结束时的值" in stderr


def test_category_dynamics_keep_async_release_and_peak_recovery_without_sampling(tmp_path):
    forward = _frames("forward")
    events = [
        _event("segment_alloc", 10000, 4096),
        _event("alloc", 1024, 100, forward),
        _event("free_requested", 1024, 100),
        _event("alloc", 2048, 50, forward),
        _event("free_completed", 1024, 100),
        _event("free_completed", 2048, 50),
        _event("alloc", 4096, 80, forward),
        _event("free_completed", 4096, 80),
        _event("alloc", 8192, 200, forward),
        _event("alloc", 16384, 40, forward),
        _event("free_requested", 8192, 200),
        _event("free_completed", 8192, 200),
        _event("alloc", 32768, 20, forward),
        _event("free_completed", 16384, 40),
    ]
    snapshot = {
        "device_traces": [events],
        "segments": [
            _segment(
                0,
                [
                    _block(32768, 20, frames=forward),
                    _block(65536, 4076, "inactive"),
                ],
            )
        ],
    }

    payload, rows, _ = _run(tmp_path, snapshot, "--max-points", "1")

    # Exact live-byte sequence: 0, 100, 100, 150, 50, 0, 80, 0,
    # 200, 240, 240, 40, 60, 20. The earlier zero is before the last peak.
    expected = {
        "initial_bytes": 0,
        "final_replay_bytes": 20,
        "first_nonzero_event": 1,
        "last_change_event": 13,
        "increase_count": 6,
        "decrease_count": 5,
        "active_interval_count": 3,
        "zero_return_count": 2,
        "post_peak_min_bytes": 20,
        "post_peak_min_event": 13,
    }
    dynamics = payload["timeline"]["category_dynamics"]["forward_working_set"]
    assert {key: dynamics[key] for key in expected} == expected
    assert payload["timeline"]["category_peaks"]["forward_working_set"] == {
        "bytes": 240,
        "event_index": 9,
        "trace_event_index": 9,
    }
    assert len(rows) < len(events)
    assert payload["final_active"]["by_category"] == {"forward_working_set": 20}


def test_source_review_preserves_verified_markdown_in_report(tmp_path):
    review_path = tmp_path / "source_review.md"
    review = "## 调用栈核验\n\n`engine.py:27` 分配缓存，引用在迭代末释放。\n"
    review_path.write_text(review, encoding="utf-8")
    snapshot = {
        "device_traces": [[_event("alloc", 1024, 128, _frames("forward"))]],
        "segments": [_segment(0, [_block(1024, 128)])],
    }

    payload, _, _ = _run(tmp_path, snapshot, "--source-review", str(review_path))

    assert Path(payload["source_review"]["path"]).resolve() == review_path.resolve()
    assert payload["source_review"]["markdown"] == review.strip()
    assert review.strip() in (tmp_path / "snapshot_analysis.md").read_text()
    assert payload["dynamic_peak"]["by_category"] == {"forward_working_set": 128}


def test_missing_source_review_fails_instead_of_claiming_source_verification(tmp_path):
    snapshot_path = tmp_path / "snapshot.pickle"
    snapshot_path.write_bytes(pickle.dumps({"device_traces": [], "segments": []}))
    review_path = tmp_path / "missing_review.md"

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(snapshot_path),
            "--output-dir",
            str(tmp_path),
            "--no-plot",
            "--source-review",
            str(review_path),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert review_path.name in result.stderr
    assert not (tmp_path / "snapshot_analysis.json").exists()
