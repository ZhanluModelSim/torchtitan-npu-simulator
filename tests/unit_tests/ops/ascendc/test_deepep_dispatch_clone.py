# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Regression coverage for DeepEP dispatch receive-count ownership."""

import torch

import torchtitan_npu.ops.ascendc.deepep as deepep


def _require_init_fn(op):
    init_fn = getattr(op, "_init_fn", None)
    assert init_fn is not None, (
        "CustomOpDef._init_fn is required for this CPU regression test; "
        "update the test when the pinned torch version changes"
    )
    return init_fn


def test_deepep_dispatch_returns_handle_counts_copy():
    class _HandleValue:
        pass

    counts = torch.tensor([2, 2], dtype=torch.int64)
    handle_value = _HandleValue()
    handle_value.num_recv_tokens_per_expert = counts

    class _BufferValue:
        @staticmethod
        def dispatch(payload, **kwargs):
            del kwargs
            return payload, None, torch.tensor([0.2, 0.3, 0.4, 0.5]), handle_value

    dispatch_impl = _require_init_fn(deepep._dispatch_op_impl)
    buffer = deepep.ElasticBufferHandle(value=_BufferValue())
    x = torch.ones((2, 3))
    topk_idx = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.2, 0.8], [0.3, 0.7]])
    _, _, returned_counts, returned_handle = dispatch_impl(x, topk_idx, topk_weights, 2, 2, buffer)

    assert returned_handle.value is handle_value
    assert returned_counts.data_ptr() != counts.data_ptr()
    assert returned_counts.dtype == counts.dtype
    torch.testing.assert_close(returned_counts, counts)
    returned_counts.fill_(9)
    torch.testing.assert_close(counts, torch.tensor([2, 2]))


def test_deepep_dispatch_quantized_returns_handle_counts_copy():
    class _HandleValue:
        pass

    counts = torch.tensor([3, 3], dtype=torch.int64)
    handle_value = _HandleValue()
    handle_value.num_recv_tokens_per_expert = counts

    class _BufferValue:
        @staticmethod
        def dispatch(payload, **kwargs):
            del kwargs
            qdata, scale = payload
            return (qdata, scale), None, torch.tensor([0.2, 0.3, 0.4, 0.5]), handle_value

    dispatch_impl = _require_init_fn(deepep._dispatch_quantized_op_impl)
    buffer = deepep.ElasticBufferHandle(value=_BufferValue())
    qdata = torch.ones((2, 4), dtype=torch.uint8)
    scale = torch.ones((2, 1), dtype=torch.uint8)
    topk_idx = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.2, 0.8], [0.3, 0.7]])
    _, _, _, returned_counts, returned_handle = dispatch_impl(
        qdata, scale, topk_idx, topk_weights, 2, 2, buffer
    )

    assert returned_handle.value is handle_value
    assert returned_counts.data_ptr() != counts.data_ptr()
    assert returned_counts.dtype == counts.dtype
    torch.testing.assert_close(returned_counts, counts)
    returned_counts.fill_(9)
    torch.testing.assert_close(counts, torch.tensor([3, 3]))


def test_deepep_and_moonep_handles_register_as_symbolic_without_deprecation_warnings():
    from pathlib import Path

    from tests.unit_tests.subprocess_probe import run_isolated_python

    repo_root = Path(__file__).resolve().parents[4]
    code = """
import logging
import sys
import types

from tests.unit_tests.conftest import install as install_cann_stub

install_cann_stub()

cann = sys.modules["cann_ops_transformer"]
if not hasattr(cann, "ElasticBuffer"):
    cann.ElasticBuffer = type("ElasticBuffer", (), {})
if not hasattr(cann, "EPHandle"):
    cann.EPHandle = type("EPHandle", (), {})
ops_mod = sys.modules["cann_ops_transformer.ops"]
mc2 = getattr(ops_mod, "mc2", None) or sys.modules.get("cann_ops_transformer.ops.mc2")
if mc2 is None:
    mc2 = types.ModuleType("cann_ops_transformer.ops.mc2")
    mc2.__path__ = []
    ops_mod.mc2 = mc2
    sys.modules["cann_ops_transformer.ops.mc2"] = mc2
if not hasattr(mc2, "moonep"):
    mp = types.ModuleType("cann_ops_transformer.ops.mc2.moonep")
    mp.Buffer = type("Buffer", (), {})
    mp.MoonepPlan = type("MoonepPlan", (), {})
    mc2.moonep = mp
    sys.modules["cann_ops_transformer.ops.mc2.moonep"] = mp

warnings_seen = []


class _Capture(logging.Handler):
    def emit(self, record):
        warnings_seen.append(record.getMessage())


logger = logging.getLogger("torch._library.opaque_object")
logger.setLevel(logging.WARNING)
logger.addHandler(_Capture())

import torchtitan_npu.ops.ascendc.deepep as deepep_mod
import torchtitan_npu.ops.ascendc.moonep as moonep_mod
from torch._library.opaque_object import is_opaque_symbolic_type

assert warnings_seen == [], f"Unexpected opaque_object deprecation warnings: {warnings_seen}"
for cls in (
    deepep_mod.ElasticBufferHandle,
    deepep_mod.DispatchHandle,
    moonep_mod.MoonEPBufferHandle,
    moonep_mod.MoonEPDispatchHandle,
    moonep_mod.MoonEPPlanHandle,
):
    assert is_opaque_symbolic_type(cls), f"{cls} is not registered as symbolic"
"""
    result = run_isolated_python(code, repo_root=repo_root)
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_deepep_combine_backward_accepts_none_grad(monkeypatch):
    def unexpected(*_args, **_kwargs):
        raise AssertionError("deepep::combine_backward must not run when grad_combined is None")

    monkeypatch.setattr(torch.ops.deepep, "combine_backward", unexpected)
    assert deepep._combine_backward(object(), None) == (None, None, None, None, None)
