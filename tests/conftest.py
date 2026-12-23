# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Shared pytest options, the PR file list collection hook, and fixtures for smoke tests."""

import pytest
import torch

from tests.pr_test_mappings import FILE_SUITES
from tests.pr_test_selection import REPO, parse_filelist, select_for_changes

_DELIBERATE_SKIP = pytest.StashKey[bool]()


def pytest_addoption(parser):
    parser.addoption(
        "--run-deferred-smoke",
        action="store_true",
        help="Run smoke cases awaiting fixture/API repairs tracked in issue #238.",
    )
    parser.addoption(
        "--run-unsupported-triton",
        action="store_true",
        default=False,
        help="Run Triton smoke cases despite the known Torch >= 2.14 C++17/C++20 launcher incompatibility.",
    )
    parser.addoption("--pr-filelist", type=parse_filelist, help="Select tests for a PR change list.")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Filter real pytest items after collect_ignore, import skips and CLI filters."""
    paths = config.getoption("--pr-filelist")
    if not paths:
        return
    deselected = []
    for name, root in FILE_SUITES.items():
        suite = REPO / root
        collected = [item for item in items if item.path.is_relative_to(suite)]
        if not collected:
            continue
        files = {item.path.relative_to(suite).as_posix() for item in collected}
        decision, selected = select_for_changes(name, files, paths)
        print(f"PR file list {name}: {decision}, retained {len(selected)}/{len(files)} files")
        deselected.extend(item for item in collected if item.path.relative_to(suite).as_posix() not in selected)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        removed = set(deselected)
        items[:] = [item for item in items if item not in removed]
        config.stash[_DELIBERATE_SKIP] = not items


def pytest_sessionfinish(session, exitstatus):
    # Only an intentional SKIP of a nonempty collection is a successful empty run.
    if exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED and session.config.stash.get(_DELIBERATE_SKIP, False):
        session.exitstatus = pytest.ExitCode.OK


@pytest.fixture(scope="session")
def npu_available():
    """Return whether a real NPU runtime is available."""
    return hasattr(torch, "npu") and torch.npu.is_available()


@pytest.fixture(scope="session")
def npu_device(npu_available):
    """Provide a shared NPU device fixture for smoke tests."""
    if not npu_available:
        pytest.skip("NPU not available")
    return torch.device("npu:0")


def stable_randn(*shape, device, dtype=torch.float32, scale=0.01, requires_grad=False):
    """Generate small-amplitude random tensors to avoid unstable smoke inputs."""
    tensor = torch.randn(*shape, dtype=torch.float32, device=device) * scale
    tensor = tensor.to(dtype)
    if requires_grad:
        tensor.requires_grad_()
    return tensor


def assert_tensor_finite(value, message="Tensor should be finite"):
    """Check finiteness on CPU to avoid NPU-side isfinite inconsistencies."""
    if not torch.isfinite(value.detach().float().cpu()).all().item():
        raise AssertionError(message)
