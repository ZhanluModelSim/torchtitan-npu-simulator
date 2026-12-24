# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Create an offline interactive report from the analyzer's sampled timeline."""

from __future__ import annotations

import base64
import html
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


def _inline(value: str) -> str:
    """Render the small Markdown subset emitted by the report, escaping HTML."""
    pattern = re.compile(r"(!?\[[^\]]*\]\([^)]*\)|`[^`]+`|\*\*[^*]+\*\*)")
    parts = []
    for item in pattern.split(value):
        if item.startswith("!["):
            continue  # The PNG is embedded separately below the interactive chart.
        if item.startswith("[") and "](" in item:
            label, target = item[1:-1].split("](", 1)
            if urlsplit(target).scheme.lower() in ("", "http", "https"):
                parts.append(f'<a href="{html.escape(target, quote=True)}">{html.escape(label)}</a>')
            else:
                parts.append(html.escape(label))
        elif item.startswith("`") and item.endswith("`"):
            parts.append(f"<code>{html.escape(item[1:-1])}</code>")
        elif item.startswith("**") and item.endswith("**"):
            parts.append(f"<strong>{html.escape(item[2:-2])}</strong>")
        else:
            parts.append(html.escape(item))
    return "".join(parts)


def _markdown(markdown: str) -> str:
    lines = markdown.splitlines()
    out: list[str] = []
    in_list = False
    in_code = False
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if line.startswith("```"):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append("</code></pre>" if in_code else "<pre><code>")
            in_code = not in_code
        elif in_code:
            out.append(html.escape(lines[index]) + "\n")
        elif line.startswith("|") and index + 1 < len(lines) and re.fullmatch(r"[| :\-]+", lines[index + 1].strip()):
            headers = line.strip("|").split("|")
            out.append(
                '<div class="table-scroll"><table><thead><tr>'
                + "".join(f"<th>{_inline(c.strip())}</th>" for c in headers)
                + "</tr></thead><tbody>"
            )
            index += 2
            while index < len(lines) and lines[index].strip().startswith("|"):
                cells = lines[index].strip().strip("|").split("|")
                out.append("<tr>" + "".join(f"<td>{_inline(c.strip())}</td>" for c in cells) + "</tr>")
                index += 1
            out.append("</tbody></table></div>")
            continue
        elif line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(line[2:])}</li>")
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            if not line:
                pass
            elif re.match(r"^#{1,6} ", line):
                level = len(line) - len(line.lstrip("#"))
                out.append(f"<h{level}>{_inline(line[level:].strip())}</h{level}>")
            elif line in ("<details>", "</details>"):
                out.append(line)
            elif line.startswith("<summary>") and line.endswith("</summary>"):
                out.append(f"<summary>{_inline(line[9:-10])}</summary>")
            elif line.startswith("![内存占用与类别曲线]("):
                pass
            elif line.startswith("> "):
                out.append(f"<blockquote>{_inline(line[2:])}</blockquote>")
            else:
                out.append(f"<p>{_inline(line)}</p>")
        index += 1
    if in_list:
        out.append("</ul>")
    if in_code:
        out.append("</code></pre>")
    return "\n".join(out)


def _stream_points(
    events: list[dict[str, Any]], timeline: list[dict[str, Any]], baseline_addresses: set[Any]
) -> list[dict[str, int]]:
    """Attribute each live allocation to its allocation stream at sampled events."""
    wanted = {point["event_index"] for point in timeline}
    active: dict[Any, tuple[str, int]] = {}
    live: Counter[str] = Counter()
    result = []
    for index, event in enumerate(events):
        action, addr = event.get("action"), event.get("addr")
        if action in ("alloc", "free_completed"):
            previous = active.pop(addr, None)
            if previous is not None:
                stream, size = previous
                live[stream] -= size
                if not live[stream]:
                    del live[stream]
        if action == "alloc" and addr not in baseline_addresses:
            raw_stream = event.get("stream")
            stream = "unknown" if raw_stream is None else f"stream:{raw_stream}"
            size = max(0, int(event.get("size", 0) or 0))
            active[addr] = (stream, size)
            live[stream] += size
        if index in wanted:
            result.append({key: value for key, value in live.items() if value})
    return result


def write_html(
    path: Path,
    markdown: str,
    timeline: list[dict[str, Any]],
    rules: Any,
    baseline_bytes: int,
    plot_path: Path | None,
    events: list[dict[str, Any]],
    baseline_addresses: set[Any],
    oom_events: list[dict[str, Any]],
) -> None:
    categories = [{"key": r.name, "label": r.plot_label or r.label, "color": r.color} for r in rules]
    categories += [
        {"key": "workspace_unknown", "label": "No allocation stack", "color": "#B19A38"},
        {"key": "other", "label": "Other (unclassified)", "color": "#A85838"},
    ]
    categories = [c for c in categories if any(p.get("categories", {}).get(c["key"], 0) for p in timeline)]
    stream_points = _stream_points(events, timeline, baseline_addresses)
    stream_ids = sorted({key for point in stream_points for key in point}, key=lambda key: (key == "unknown", key))
    palette = ["#167C80", "#C5701A", "#7143AC", "#C24568", "#2571B6", "#7A8521", "#B14B2C", "#286E50"]
    streams = [
        {
            "key": key,
            "label": "未知分配流" if key == "unknown" else f"流 {key[7:]}",
            "color": palette[index % len(palette)],
        }
        for index, key in enumerate(stream_ids)
    ]
    oom_by_event = {oom["event_index"]: oom for oom in oom_events}
    data = {
        "points": [
            {
                "event": p["event_index"],
                "trace": p.get("trace_event_index", p["event_index"]),
                "action": p.get("action", ""),
                "categories": p.get("categories", {}),
                "active": p["estimated_total_bytes"],
                "reserved": p.get("reserved_bytes"),
                "streams": streams_at_point,
                "oom": oom_by_event.get(p["event_index"]),
            }
            for p, streams_at_point in zip(timeline, stream_points, strict=True)
        ],
        "categories": categories,
        "streams": streams,
        "baseline": baseline_bytes,
        "eventCount": len(events),
    }
    encoded = (
        json.dumps(data, ensure_ascii=True, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    image = '<p class="hint">本次未生成静态图片。</p>'
    if plot_path and plot_path.is_file():
        image_data = base64.b64encode(plot_path.read_bytes()).decode("ascii")
        image = f'<img alt="原始内存曲线" src="data:image/png;base64,{image_data}">'
    template = Path(__file__).with_name("interactive_report.html").read_text(encoding="utf-8")
    path.write_text(
        template.replace("<!--DATA-->", encoded)
        .replace("<!--REPORT-->", _markdown(markdown))
        .replace("<!--IMAGE-->", image),
        encoding="utf-8",
    )
