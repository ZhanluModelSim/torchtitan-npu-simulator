# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helpers for running isolated CPU-only Python probes in unit tests."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def run_isolated_python(
    code: str,
    *,
    repo_root: Path,
    timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    """Run ``code`` in a fresh CPU-only Python subprocess with ``repo_root`` on ``PYTHONPATH``."""
    env = os.environ.copy()
    pythonpath_entries = [str(repo_root)]
    torchtitan_dir = os.environ.get("TORCHTITAN_DIR", os.path.expanduser("~/workspace/torchtitan"))
    if os.path.isdir(torchtitan_dir):
        pythonpath_entries.append(torchtitan_dir)
    if env.get("PYTHONPATH"):
        pythonpath_entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["ASCEND_RT_VISIBLE_DEVICES"] = ""
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
