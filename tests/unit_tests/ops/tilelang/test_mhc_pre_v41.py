# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU contracts for the V4.1 mHC pre TileKernels boundary.

The TileKernels entry points are replaced by recorders, so these cases pin what
the adapter hands to the kernels (shapes, keyword arguments, dtype) and how it
restores the model shape, plus the preconditions it rejects.  Kernel arithmetic
and NPU execution are covered by the TileKernels own suites on hardware; the
``tile_kernels`` package is an optional dependency and is never imported here.
"""

import sys
import types

import pytest
import torch

from torchtitan_npu.ops.tilelang import mhc_pre_v41

_SPLIT_KERNEL = "tile_kernels.mhc.pre_split_mixes_kernel"
_APPLY_KERNEL = "tile_kernels.mhc.pre_apply_mix_kernel"


@pytest.fixture
def kernel_calls(monkeypatch):
    """Install ``tile_kernels`` stand-ins and record the adapter calls."""

    calls = {"split": [], "apply": []}

    def mhc_pre_split_mixes_fwd(**kwargs):
        calls["split"].append(kwargs)

    def mhc_pre_apply_mix_fwd(x, mix, **kwargs):
        # The adapter passes the destination buffer as the keyword ``o``; keep the
        # signature keyword-only here so no single-letter local is needed.
        out = kwargs["o"]
        calls["apply"].append({"x": x, "mix": mix, "out": out})
        # Reference collapse: out[t, d] = sum_c mix[t, c] * x[t, c, d].
        out.copy_(torch.sum(mix.unsqueeze(-1) * x, dim=1).to(out.dtype))

    package = types.ModuleType("tile_kernels")
    package.__path__ = []
    mhc = types.ModuleType("tile_kernels.mhc")
    mhc.__path__ = []
    split_module = types.ModuleType(_SPLIT_KERNEL)
    split_module.mhc_pre_split_mixes_fwd = mhc_pre_split_mixes_fwd
    apply_module = types.ModuleType(_APPLY_KERNEL)
    apply_module.mhc_pre_apply_mix_fwd = mhc_pre_apply_mix_fwd
    package.mhc = mhc
    mhc.pre_split_mixes_kernel = split_module
    mhc.pre_apply_mix_kernel = apply_module
    for name, module in (
        ("tile_kernels", package),
        ("tile_kernels.mhc", mhc),
        (_SPLIT_KERNEL, split_module),
        (_APPLY_KERNEL, apply_module),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    mhc_pre_v41._load_split_v41.cache_clear()
    mhc_pre_v41._load_apply_v41.cache_clear()
    yield calls

    mhc_pre_v41._load_split_v41.cache_clear()
    mhc_pre_v41._load_apply_v41.cache_clear()


def _mixes(batch, seq, mhc_mult=4, dtype=torch.float32):
    return torch.randn(batch, seq, (2 + mhc_mult) * mhc_mult, dtype=dtype)


@pytest.mark.cpu
class TestSplitAdapter:
    def test_feeds_kernel_documented_operands(self, kernel_calls):
        split = mhc_pre_v41._load_split_v41()
        mixes = _mixes(1, 64)
        scale = torch.ones(3)
        base = torch.zeros((2 + 4) * 4)

        pre, post, comb = split(mixes, scale, base, 4, 2.0, 1e-6)

        assert len(kernel_calls["split"]) == 1
        call = kernel_calls["split"][0]
        assert call["input_mixes"].shape == (64, 24)
        assert call["input_mixes"].dtype == torch.float32
        assert call["input_mixes"].is_contiguous()
        assert call["mhc_scale"].shape == (3,)
        assert call["mhc_base"].shape == (24,)
        assert call["pre_layer_mix"].shape == (64, 4)
        assert call["post_layer_mix"].shape == (64, 4)
        assert call["comb_res_mix"].shape == (64, 16)
        # Both scalars travel as floats under keyword names, so an upstream
        # reorder cannot silently swap post_mult and eps.
        assert call["mhc_post_mult_value"] == pytest.approx(2.0)
        assert call["mhc_pre_eps"] == pytest.approx(1e-6)

        assert pre.shape == (1, 64, 4, 1)
        assert post.shape == (1, 64, 4, 1)
        assert comb.shape == (1, 64, 4, 4)

    def test_restores_leading_dims(self, kernel_calls):
        split = mhc_pre_v41._load_split_v41()
        scale = torch.ones(3)
        base = torch.zeros(24)

        for shape in ((64, 24), (1, 64, 24), (2, 64, 24)):
            pre, post, comb = split(torch.randn(*shape), scale, base, 4, 2.0, 1e-6)
            assert pre.shape == (*shape[:-1], 4, 1)
            assert post.shape == (*shape[:-1], 4, 1)
            assert comb.shape == (*shape[:-1], 4, 4)

    def test_buffers_start_zeroed(self, kernel_calls):
        """The kernel is not documented to overwrite every element."""
        split = mhc_pre_v41._load_split_v41()
        pre, post, comb = split(_mixes(1, 64), torch.ones(3), torch.zeros(24), 4, 2.0, 1e-6)

        assert torch.count_nonzero(pre) == 0
        assert torch.count_nonzero(post) == 0
        assert torch.count_nonzero(comb) == 0

    def test_rejects_non_mhc4(self, kernel_calls):
        split = mhc_pre_v41._load_split_v41()
        with pytest.raises(ValueError, match="mhc_mult=4"):
            split(_mixes(1, 64, mhc_mult=2), torch.ones(3), torch.zeros(12), 2, 2.0, 1e-6)

    def test_rejects_wrong_logit_width(self, kernel_calls):
        split = mhc_pre_v41._load_split_v41()
        with pytest.raises(RuntimeError, match="mixing logits per token"):
            split(torch.randn(64, 20), torch.ones(3), torch.zeros(24), 4, 2.0, 1e-6)

    def test_rejects_token_misalignment(self, kernel_calls):
        split = mhc_pre_v41._load_split_v41()
        with pytest.raises(ValueError, match="multiple of 64"):
            split(_mixes(1, 63), torch.ones(3), torch.zeros(24), 4, 2.0, 1e-6)


@pytest.mark.cpu
class TestApplyAdapter:
    @pytest.mark.parametrize("leading", [(), (1,), (2,)])
    def test_collapses_branches_and_restores_shape(self, kernel_calls, leading):
        apply = mhc_pre_v41._load_apply_v41()
        seq, hidden = 64, 128
        tokens = seq * (leading[0] if leading else 1)
        x = torch.randn(*leading, seq, 4, hidden, dtype=torch.bfloat16)
        mix = torch.rand(*leading, seq, 4, dtype=torch.float32)

        out = apply(x, mix)

        assert out.shape == (*leading, seq, hidden)
        assert out.dtype == torch.bfloat16
        call = kernel_calls["apply"][0]
        assert call["x"].shape == (tokens, 4, hidden)
        assert call["mix"].shape == (tokens, 4)
        assert call["mix"].dtype == torch.float32
        expected = torch.sum(mix.reshape(tokens, 4).unsqueeze(-1) * x.reshape(tokens, 4, hidden), dim=1)
        torch.testing.assert_close(out.reshape(tokens, hidden), expected.bfloat16())

    def test_rejects_non_bf16(self, kernel_calls):
        apply = mhc_pre_v41._load_apply_v41()
        with pytest.raises(ValueError, match="bf16"):
            apply(
                torch.randn(64, 4, 128, dtype=torch.float32),
                torch.rand(64, 4, dtype=torch.float32),
            )

    def test_rejects_wrong_branch_count(self, kernel_calls):
        apply = mhc_pre_v41._load_apply_v41()
        with pytest.raises(ValueError, match="mhc_mult=4"):
            apply(
                torch.randn(64, 2, 128, dtype=torch.bfloat16),
                torch.rand(64, 2, dtype=torch.float32),
            )

    def test_rejects_unaligned_hidden(self, kernel_calls):
        apply = mhc_pre_v41._load_apply_v41()
        with pytest.raises(ValueError, match="multiple of 64"):
            apply(
                torch.randn(64, 4, 48, dtype=torch.bfloat16),
                torch.rand(64, 4, dtype=torch.float32),
            )


@pytest.mark.cpu
class TestFakeForward:
    """``torch.compile`` shape propagation must reject what the op rejects."""

    @staticmethod
    def _fake(x, pre_mix, hc_mult=4):
        return mhc_pre_v41._tilelang_mhc_pre_v41_fwd_fake(
            x,
            pre_mix,
            torch.empty(24, hc_mult * x.shape[-1]),
            torch.empty(3),
            torch.empty(24),
            hc_mult,
            20,
            1e-6,
            1e-6,
        )

    def test_reports_model_visible_shapes(self):
        x = torch.empty(1, 64, 4, 128, dtype=torch.bfloat16)
        pre_mix = torch.empty(1, 64, 4, dtype=torch.float32)

        outputs = self._fake(x, pre_mix)

        assert len(outputs) == 11
        shapes = [tuple(t.shape) for t in outputs]
        assert shapes[:4] == [
            (1, 64, 128),
            (1, 64, 4),
            (1, 64, 4),
            (1, 64, 4, 4),
        ]
        assert outputs[0].dtype == torch.bfloat16
        assert outputs[1].dtype == torch.float32

    def test_rejects_wrong_rank(self):
        with pytest.raises(ValueError, match=r"\[B,S,N,D\]"):
            self._fake(torch.empty(64, 4, 128, dtype=torch.bfloat16), torch.empty(64, 4))

    def test_rejects_wrong_branch_axis(self):
        with pytest.raises(ValueError, match="N=4"):
            self._fake(torch.empty(1, 64, 2, 128, dtype=torch.bfloat16), torch.empty(1, 64, 2))

    def test_rejects_unaligned_hidden(self):
        with pytest.raises(ValueError, match="divisible by 64"):
            self._fake(torch.empty(1, 64, 4, 48, dtype=torch.bfloat16), torch.empty(1, 64, 4))

    def test_rejects_token_misalignment(self):
        with pytest.raises(ValueError, match="multiple of 64"):
            self._fake(torch.empty(1, 63, 4, 128, dtype=torch.bfloat16), torch.empty(1, 63, 4))
