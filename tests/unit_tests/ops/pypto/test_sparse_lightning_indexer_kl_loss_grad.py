# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for PyPTO SLIKG ``_MAXKV_CACHE`` invalidation and short ``cu_seqlens`` guards."""

import gc
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

_SLIKG_PATH = (
    Path(__file__).resolve().parents[4]
    / "torchtitan_npu/ops/pypto/sparse_lightning_indexer_kl_loss_grad/sparse_lightning_indexer_kl_loss_grad.py"
)


@pytest.fixture(scope="module")
def slikg():
    injected: list[str] = []
    try:
        if "pypto" not in sys.modules and importlib.util.find_spec("pypto") is None:
            stub = types.ModuleType("pypto")
            stub.DYNAMIC, stub.STATIC = -1, 0
            stub.DT_BF16, stub.DT_FP32, stub.DT_INT32 = "bf16", "fp32", "int32"
            stub.Tensor = lambda shape, dtype: (shape, dtype)
            stub.RunMode = types.SimpleNamespace(NPU="NPU")
            stub.frontend = types.ModuleType("pypto.frontend")
            stub.frontend.jit = lambda *a, **kw: (lambda fn: fn)
            sys.modules["pypto"], sys.modules["pypto.frontend"] = stub, stub.frontend
            injected.extend(["pypto", "pypto.frontend"])
        if "torch_npu" not in sys.modules and importlib.util.find_spec("torch_npu") is None:
            sys.modules["torch_npu"] = types.ModuleType("torch_npu")
            injected.append("torch_npu")

        spec = importlib.util.spec_from_file_location("pypto_slikg_under_test", _SLIKG_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name in injected:
            sys.modules.pop(name, None)


def _inputs(t1: int, t2: int, topk: int = 512):
    return (
        torch.zeros((t1, 64, 128), dtype=torch.bfloat16),
        torch.zeros((t2, 1, 128), dtype=torch.bfloat16),
        torch.zeros((t1, 64), dtype=torch.float32),
        torch.full((t1, 1, topk), -1, dtype=torch.int32),
        torch.zeros((t1, 1, topk), dtype=torch.float32),
    )


def _record_keff(slikg, monkeypatch) -> list[int]:
    seen: list[int] = []

    def _spy(
        _qi, _kki, _w, _p, _si, _cu_q, _cu_kv, _cmp_res, _blk_tbl,
        _dq, _dw, _dki, _gidx, _sm, k_eff, _cmp_ratio, _topk, _mask_mode, _blk,
    ):
        seen.append(k_eff)

    monkeypatch.setattr(slikg, "sparse_li_klgrad_kernel", _spy)
    return seen


def test_maxkv_cache_hit_invalidation_and_gc(slikg, monkeypatch):
    slikg._MAXKV_CACHE.clear()
    seen_keff = _record_keff(slikg, monkeypatch)
    finalize_calls = [0]
    orig_finalize = slikg.weakref.finalize

    def _spy_finalize(*args, **kwargs):
        finalize_calls[0] += 1
        return orig_finalize(*args, **kwargs)

    monkeypatch.setattr(slikg.weakref, "finalize", _spy_finalize)

    # Unchanged cu_k hits cache; copy_() grow/shrink and .data= invalidate in O(1).
    q, k, w, si, p = _inputs(8, 512)
    cu_q = torch.tensor([0, 8], dtype=torch.int32)
    cu_k = torch.tensor([0, 64], dtype=torch.int32)
    assert slikg._get_max_kv_len(cu_k, cu_k) == 64
    assert slikg._get_max_kv_len(cu_k, torch.tensor([0, 999], dtype=torch.int32)) == 64

    slikg.sparse_lightning_indexer_kl_loss_grad(q, k, w, si, p, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, mask_mode=3)
    cu_k.copy_(torch.tensor([0, 300], dtype=torch.int32))
    slikg.sparse_lightning_indexer_kl_loss_grad(q, k, w, si, p, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, mask_mode=3)
    cu_k.copy_(torch.tensor([0, 32], dtype=torch.int32))
    slikg.sparse_lightning_indexer_kl_loss_grad(q, k, w, si, p, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, mask_mode=3)
    cu_k.data = torch.tensor([0, 400], dtype=torch.int32)
    slikg.sparse_lightning_indexer_kl_loss_grad(q, k, w, si, p, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, mask_mode=3)

    assert seen_keff == [128, 320, 128, 448]
    assert len(slikg._MAXKV_CACHE) == 1 and finalize_calls[0] == 1

    del cu_k
    gc.collect()
    assert len(slikg._MAXKV_CACHE) == 0

    # Inference tensors do not track _version and still permit in-place copy_().
    with torch.inference_mode():
        cu_inf = torch.tensor([0, 64], dtype=torch.int32)
        assert slikg._get_max_kv_len(cu_inf, cu_inf) == 64
        cu_inf.copy_(torch.tensor([0, 250], dtype=torch.int32))
        assert slikg._get_max_kv_len(cu_inf, cu_inf) == 250
    assert len(slikg._MAXKV_CACHE) == 0


def test_empty_batch_and_short_cu_seqlens(slikg, monkeypatch):
    slikg._MAXKV_CACHE.clear()
    seen_keff = _record_keff(slikg, monkeypatch)
    q, k, w, si, p = _inputs(8, 16)

    for cu_arr in ([0], []):
        cu = torch.tensor(cu_arr, dtype=torch.int32)
        assert slikg._get_max_kv_len(cu, cu) == 0
        dq, dk, dw, sm = slikg.sparse_lightning_indexer_kl_loss_grad(
            q, k, w, si, p, cu_seqlens_q=cu, cu_seqlens_k=cu
        )
        assert (dq.shape, dk.shape, dw.shape, sm.shape) == (q.shape, k.shape, w.shape, p.shape)
        assert all(x.abs().sum().item() == 0 for x in (dq, dk, dw, sm))

    assert seen_keff == [] and len(slikg._MAXKV_CACHE) == 0

    with pytest.raises(AssertionError, match="length mismatch"):
        slikg.sparse_lightning_indexer_kl_loss_grad(
            q, k, w, si, p,
            cu_seqlens_q=torch.tensor([0, 8], dtype=torch.int32),
            cu_seqlens_k=torch.tensor([0], dtype=torch.int32),
        )
