# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Combine feature matches and explicit NPU targets for the changed files."""

from argparse import ArgumentTypeError
from pathlib import Path, PurePosixPath

from tests.pr_test_mappings import CASES, CPU_INPUTS, FILE_SUITES, NPU_SUITES, NPU_TARGETS, SOURCE_FEATURES

REPO = Path(__file__).resolve().parents[1]
REGISTERED_INPUTS = SOURCE_FEATURES.keys() | NPU_TARGETS.keys() | set.union(*CPU_INPUTS.values())


def parse_filelist(filelist: str | Path) -> set[str]:
    """Read one repository-relative path per line."""
    try:
        lines = Path(filelist).read_text(encoding="utf-8-sig").splitlines()
    except (OSError, ValueError) as exc:
        raise ArgumentTypeError(str(exc)) from exc
    paths = {PurePosixPath(line.strip()) for line in lines if line.strip()}
    for path in paths:
        if path.is_absolute() or ".." in path.parts or not path.parts or "\x00" in str(path):
            raise ArgumentTypeError(f"{filelist} contains an invalid repository path: {path}")
    return {path.as_posix() for path in paths}


def lookup(name: str, rules: dict[str, set[str]]) -> str | None:
    """Return the exact file/case key or nearest enclosing folder key."""
    if name in rules:
        return name
    parents = (folder.as_posix() + "/" for folder in Path(name).parents)
    return next((key for key in parents if key in rules), None)


def is_test(path: Path) -> bool:
    return path.match("test_*.py") or path.match("*_test.py")


def source_features(name: str) -> set[str]:
    """Allow folder rules for Python sources and GitHub workflows only."""
    workflow = name.startswith(".github/workflows/") and name.endswith((".yml", ".yaml"))
    rule = lookup(name, SOURCE_FEATURES) if workflow or name.endswith(".py") else name
    return SOURCE_FEATURES.get(rule, set()) if rule else set()


def select_for_changes(suite: str, available: set[str], paths: set[str]) -> tuple[str, set[str]]:
    """Keep only edited tests, explicit targets and tests sharing a changed feature."""
    if not available:
        return "UNAVAILABLE", set()
    if not paths:
        return "FULL", available

    rules = CASES[suite]
    root = FILE_SUITES.get(suite)
    selected = set()
    features = set()
    targets = set()
    for name in paths:
        path = Path(name)
        # Check the inventory on the PR that changes tests or removes a registered input.
        if suite == "unit" and (
            (name.endswith(".py") and name.startswith(("tests/", "experiments/torchao-npu/tests/")))
            or ((name in REGISTERED_INPUTS or source_features(name)) and not (REPO / name).exists())
        ):
            features.add("pr_selection")
        if root and path.is_relative_to(root) and is_test(path):
            edited = path.relative_to(root).as_posix()
            if edited in available:
                selected.add(edited)
        elif name in CPU_INPUTS.get(suite, ()):
            targets.update(rules)
        elif suite in NPU_SUITES and name in NPU_TARGETS:
            targets.update(NPU_TARGETS[name])
        elif root and path.name == "conftest.py" and path.is_relative_to(root):
            folder = path.parent.relative_to(root)
            selected.update(t for t in available if Path(t).is_relative_to(folder) and lookup(t, rules))
        else:
            features.update(source_features(name))

    for name in available:
        rule = lookup(name, rules)
        if rule is not None and (rule in targets or features & rules[rule]):
            selected.add(name)

    if not selected:
        return "SKIP", set()
    return ("FULL" if selected == available else "SELECTED"), selected
