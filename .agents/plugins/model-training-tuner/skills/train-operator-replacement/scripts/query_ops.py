#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Query operator docs and package sources statically; never import torch_npu."""

import argparse
import ast
import fnmatch
import hashlib
import importlib.metadata
import json
import os
import re
import stat
import sys
import warnings
from itertools import chain
from pathlib import Path
from typing import TypedDict

_TEXT_SUFFIXES = {
    ".py",
    ".pyi",
    ".h",
    ".hpp",
    ".c",
    ".cc",
    ".cpp",
    ".yaml",
    ".yml",
    ".json",
    ".ini",
    ".cfg",
    ".md",
    ".txt",
    ".info",
}
_SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules"}
_MAX_BYTES = 8 * 1024 * 1024


def _position(line: str, keyword: str) -> int:
    direct = line.casefold().find(keyword.casefold())
    if direct >= 0:
        return direct
    compact = re.sub(r"[^a-z0-9]", "", keyword.casefold())
    if compact:
        for token in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", line):
            if compact in token.group().replace("_", "").casefold():
                return token.start()
    return -1


def scan_sources(*, keyword: str, roots: list[Path], globs: list[str], limit: int, max_files: int) -> dict:
    if not keyword.strip() or not 1 <= limit <= 1000 or not 1 <= max_files <= 100000:
        raise ValueError("Use a nonempty keyword, limit 1..1000 and max-files 1..100000")
    resolved = list(dict.fromkeys(root.expanduser().resolve() for root in roots))
    if not resolved or any(not (root.is_dir() or root.is_file()) for root in resolved):
        raise ValueError("All scan roots must be existing files or directories; discover target package paths first")
    if any(str(root) == root.anchor for root in resolved):
        raise ValueError("Select operator package directories, not a filesystem root")
    matches, skipped, errors = [], [], []
    seen: set[Path] = set()
    scanned = 0
    truncated = False

    def paths(root: Path):
        if root.is_file():
            yield root
            return
        for directory, dirs, files in os.walk(root, followlinks=False, onerror=lambda error: errors.append(str(error))):
            dirs[:] = sorted(name for name in dirs if name not in _SKIP_DIRS)
            for name in sorted(files):
                path = Path(directory) / name
                if path.suffix.lower() in _TEXT_SUFFIXES:
                    yield path

    for root in resolved:
        for path in paths(root):
            relative = str(path.relative_to(root)) if root.is_dir() else path.name
            if globs and not any(fnmatch.fnmatch(relative, pattern) for pattern in globs):
                continue
            actual = path.resolve()
            if actual in seen:
                continue
            seen.add(actual)
            if scanned >= max_files:
                truncated = True
                break
            scanned += 1
            try:
                file_stat = path.stat()
                if not stat.S_ISREG(file_stat.st_mode):
                    skipped.append({"path": str(path), "reason": "not_regular_file"})
                    continue
                if file_stat.st_size > _MAX_BYTES:
                    skipped.append({"path": str(path), "reason": "file_size_limit"})
                    continue
                with path.open("rb") as stream:
                    raw = stream.read(_MAX_BYTES + 1)
                if len(raw) > _MAX_BYTES:
                    skipped.append({"path": str(path), "reason": "file_size_limit"})
                    continue
                if b"\0" in raw:
                    skipped.append({"path": str(path), "reason": "binary_file"})
                    continue
                body = raw.decode("utf-8-sig")
            except (OSError, UnicodeError) as error:
                errors.append(f"{path}: {error}")
                continue
            digest: str | None = None
            for number, line in enumerate(body.splitlines(), start=1):
                position = _position(line, keyword)
                if position < 0:
                    continue
                if len(matches) == limit:
                    truncated = True
                    break
                if digest is None:
                    digest = hashlib.sha256(raw).hexdigest()
                begin = max(0, position - 100)
                end = position + 500
                matches.append(
                    {
                        "root": str(root),
                        "path": str(path),
                        "resolved_path": str(actual),
                        "line": number,
                        "snippet": line[begin:end],
                        "sha256": digest,
                    }
                )
            if truncated:
                break
        if truncated:
            break
    return {
        "status": "source_scan_only",
        "runtime_verified": False,
        "keyword": keyword,
        "roots": [str(root) for root in resolved],
        "globs": globs,
        "text_suffixes": sorted(_TEXT_SUFFIXES),
        "matches": matches,
        "scanned_files": scanned,
        "limit": limit,
        "max_files": max_files,
        "max_file_bytes": _MAX_BYTES,
        "truncated": truncated,
        "incomplete": truncated or bool(skipped) or bool(errors),
        "skipped_files": skipped,
        "errors": errors,
        "follow_directory_symlinks": False,
        "excluded_directories": sorted(_SKIP_DIRS),
        "note": (
            "Text matches are candidate evidence, not proof of registration, installed kernels, SoC support or backward"
        ),
    }


class DocumentationVariant(TypedDict):
    documentation: str
    source_lines: list[int]


def load_docs(explicit: Path | None) -> tuple[dict[str, list[DocumentationVariant]], dict]:
    version = None
    if explicit is None:
        try:
            distribution = importlib.metadata.distribution("torch-npu")
        except importlib.metadata.PackageNotFoundError as error:
            raise ValueError("torch-npu distribution unavailable; provide target wheel --docs-path") from error
        explicit = Path(str(distribution.locate_file("torch_npu/_op_plugin_docs.py")))
        version = distribution.version
    path = explicit.expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Documentation path must be a regular file: {path}")
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Operator documentation exceeds the 8 MiB query limit")
    raw = path.read_bytes()
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("Operator documentation exceeds the 8 MiB query limit")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(raw.decode("utf-8-sig"), filename=str(path))
    entries: dict[str, list[DocumentationVariant]] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_add_torch_npu_docstr"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            name, doc = node.args[0].value, node.args[1].value
            variants = entries.setdefault(name, [])
            existing = next((variant for variant in variants if variant["documentation"] == doc), None)
            if existing is None:
                variants.append({"documentation": doc, "source_lines": [node.lineno]})
            else:
                existing["source_lines"].append(node.lineno)
    if not entries:
        raise ValueError("No supported literal operator docs found; inspect target documentation format")
    return entries, {
        "status": "documentation_only",
        "runtime_verified": False,
        "docs_path": str(path),
        "docs_sha256": hashlib.sha256(raw).hexdigest(),
        "distribution_version": version,
        "note": "Static wheel documentation is not proof of loaded module version, SoC support or training backward",
        "documented_operator_count": len(entries),
        "ambiguous_operators": sorted(name for name, variants in entries.items() if len(variants) > 1),
    }


def main() -> int:
    docs_options = argparse.ArgumentParser(add_help=False)
    docs_options.add_argument(
        "--docs-path", type=Path, default=argparse.SUPPRESS, help="Path to the target wheel documentation"
    )
    parser = argparse.ArgumentParser(description=__doc__, parents=[docs_options])
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("show", parents=[docs_options], help="Show one documented API")
    sub.add_argument("name")
    sub = commands.add_parser("search", parents=[docs_options], help="Search operator names and documentation")
    sub.add_argument("keyword")
    sub = commands.add_parser("list", parents=[docs_options], help="List documented API names")
    sub.add_argument("--prefix", default="")
    sub = commands.add_parser("scan", help="Search target torch_npu, op-plugin or CANN package text without imports")
    sub.add_argument("keyword")
    sub.add_argument(
        "--root", action="append", type=Path, required=True, help="Existing package directory or source file"
    )
    sub.add_argument("--glob", action="append", default=[], help="Optional source path filter; repeatable")
    sub.add_argument("--limit", type=int, default=50)
    sub.add_argument("--max-files", type=int, default=10000)
    args = parser.parse_args()
    docs_path = getattr(args, "docs_path", None)
    try:
        if args.command == "scan":
            if docs_path is not None:
                raise ValueError("scan uses --root, not --docs-path")
            result = scan_sources(
                keyword=args.keyword, roots=args.root, globs=args.glob, limit=args.limit, max_files=args.max_files
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        entries, result = load_docs(docs_path)
        if args.command == "show":
            name = args.name
            if name not in entries:
                matches = [key for key in entries if key.casefold() == name.casefold()]
                if not matches:
                    raise ValueError(f"Operator is not documented in this source: {name}")
                if len(matches) > 1:
                    raise ValueError(f"Use the exact documented spelling: {', '.join(sorted(matches))}")
                name = matches[0]
            variants = entries[name]
            result.update(name=name, ambiguous=len(variants) > 1, documentation_variants=variants)
            if len(variants) == 1:
                result["documentation"] = variants[0]["documentation"]
        elif args.command == "search":
            keyword = args.keyword.casefold()
            if not keyword.strip():
                raise ValueError("Search keyword must be nonempty")
            result["matches"] = [
                {
                    "name": name,
                    "summary": "\n\n".join(variant["documentation"].strip()[:240] for variant in variants),
                    "variant_count": len(variants),
                    "source_lines": list(chain.from_iterable(variant["source_lines"] for variant in variants)),
                }
                for name, variants in sorted(entries.items())
                if keyword in name.casefold()
                or any(keyword in variant["documentation"].casefold() for variant in variants)
            ]
        else:
            result["names"] = sorted(name for name in entries if name.casefold().startswith(args.prefix.casefold()))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, SyntaxError) as error:
        print(json.dumps({"status": "unavailable", "runtime_verified": False, "reason": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
