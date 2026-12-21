# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU contracts for the A5 ``aten::baddbmm`` dispatch wrapper."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.check_architecture_boundaries import collect_edges
from tests.unit_tests.subprocess_probe import run_isolated_python

_REPO_ROOT = Path(__file__).resolve().parents[4]
_MODULE_REL = "torchtitan_npu/ops/ascendc/fused_matmul.py"
_MODULE_PATH = _REPO_ROOT / _MODULE_REL


def _load_fused_matmul(monkeypatch, *, is_a5_value: bool):
    """Load fused_matmul.py in isolation without mutating global torch.library registrations."""
    registrations: list[tuple[str, str]] = []
    fused_calls: list[tuple[torch.Tensor, torch.Tensor, dict]] = []

    def fake_fused_matmul(batch1, batch2, *, x3, alpha=1, beta=1, fused_op_type=None):
        fused_calls.append((batch1, batch2, {"x3": x3, "alpha": alpha, "beta": beta, "fused_op_type": fused_op_type}))
        return torch.baddbmm(x3, batch1, batch2, beta=beta, alpha=alpha)

    def fake_impl(op_name: str, dispatch_key: str):
        registrations.append((op_name, dispatch_key))
        return lambda fn: fn

    monkeypatch.setattr("torchtitan_npu.patches.torch_npu.device.is_a5", lambda: is_a5_value)
    monkeypatch.setitem(sys.modules, "cann_ops_nn", SimpleNamespace(fused_matmul=fake_fused_matmul))
    monkeypatch.setattr(torch.library, "impl", fake_impl)

    spec = importlib.util.spec_from_file_location("fused_matmul_under_test", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, registrations, fused_calls


def test_fused_matmul_does_not_import_override():
    violations = [edge for edge in collect_edges(_REPO_ROOT) if edge.source == _MODULE_REL]
    assert not violations, f"unexpected forbidden import in {violations}"


def test_importing_fused_matmul_does_not_load_override():
    """Importing ``torchtitan_npu.ops.ascendc.fused_matmul`` in a fresh process must not load ``override``."""
    code = (
        "import sys; "
        "import torchtitan_npu.ops.ascendc.fused_matmul; "
        "assert 'torchtitan_npu.patches.torch_npu.device' in sys.modules; "
        "assert 'torchtitan_npu.override' not in sys.modules, "
        "[m for m in sys.modules if m.startswith('torchtitan_npu.override')]"
    )
    result = run_isolated_python(code, repo_root=_REPO_ROOT)
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_fused_matmul_skips_registration_on_non_a5(monkeypatch):
    module, registrations, _ = _load_fused_matmul(monkeypatch, is_a5_value=False)

    assert module._IS_A5 is False
    assert module.cann_ops_nn is None
    assert registrations == []


@pytest.mark.parametrize("non_contiguous", [False, True], ids=["contiguous", "non_contiguous"])
def test_fused_matmul_3d_self_dispatches_to_cann_ops_nn_on_a5(monkeypatch, non_contiguous):
    module, registrations, fused_calls = _load_fused_matmul(monkeypatch, is_a5_value=True)

    assert module._IS_A5 is True
    assert registrations == [("aten::baddbmm", "PrivateUse1")]

    generator = torch.Generator().manual_seed(0)
    x3 = torch.randn((2, 3, 5), generator=generator, dtype=torch.float64)
    batch1 = (
        torch.randn((2, 4, 3), generator=generator, dtype=torch.float64).transpose(1, 2)
        if non_contiguous
        else torch.randn((2, 3, 4), generator=generator, dtype=torch.float64)
    )
    batch2 = (
        torch.randn((2, 5, 4), generator=generator, dtype=torch.float64).transpose(1, 2)
        if non_contiguous
        else torch.randn((2, 4, 5), generator=generator, dtype=torch.float64)
    )

    actual = module._npu_baddbmm(x3, batch1, batch2, beta=0.5, alpha=1.5)
    expected = torch.baddbmm(x3, batch1, batch2, beta=0.5, alpha=1.5)

    assert len(fused_calls) == 1
    got_b1, got_b2, kwargs = fused_calls[0]
    assert got_b1.is_contiguous() and got_b2.is_contiguous()
    if not non_contiguous:
        assert got_b1 is batch1 and got_b2 is batch2
    assert kwargs["x3"] is x3
    assert kwargs["alpha"] == 1.5
    assert kwargs["beta"] == 0.5
    assert kwargs["fused_op_type"] == "add"
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("self_shape", [(5,), (3, 5)], ids=["1d_bias", "2d_bias"])
@pytest.mark.parametrize("beta", [0, 0.25, 1], ids=["beta_0", "beta_0.25", "beta_1"])
def test_fused_matmul_non_3d_self_uses_bmm_fallback(monkeypatch, self_shape, beta):
    module, _, fused_calls = _load_fused_matmul(monkeypatch, is_a5_value=True)

    generator = torch.Generator().manual_seed(0)
    bias = torch.randn(self_shape, generator=generator, dtype=torch.float64)
    batch1 = torch.randn((2, 3, 4), generator=generator, dtype=torch.float64)
    batch2 = torch.randn((2, 4, 5), generator=generator, dtype=torch.float64)

    actual = module._npu_baddbmm(bias, batch1, batch2, beta=beta, alpha=2.0)
    expected = torch.baddbmm(bias, batch1, batch2, beta=beta, alpha=2.0)

    assert fused_calls == []
    torch.testing.assert_close(actual, expected)
