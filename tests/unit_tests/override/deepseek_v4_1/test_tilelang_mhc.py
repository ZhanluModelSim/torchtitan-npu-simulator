# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Contracts for the V4.1 TileLang mHC overrides.

The factory cases run the real override machinery against a debug model, so the
config replacement and field preservation are checked end to end.  The forward
cases run on CPU: the kernel symbols are replaced by recorders and the operands
report the NPU device through a thin ``Tensor`` subclass, so the token-major
folding and the shape guards in front of the kernel are exercised for real.
Kernel execution on NPU is covered by the smoke suites.
"""

import pytest
import torch
from torchtitan.config import OverrideConfig
from torchtitan.config.override import apply_overrides

from torchtitan_npu.models.deepseek_v4_1 import build_model_config
from torchtitan_npu.override.deepseek_v4_1 import tilelang as override_module
from torchtitan_npu.override.deepseek_v4_1.tilelang import TilelangV41HcPost, TilelangV41HcPre

HC_PRE_OVERRIDE = "torchtitan_npu.override.deepseek_v4_1.tilelang.tilelang_hc_pre"
HC_POST_OVERRIDE = "torchtitan_npu.override.deepseek_v4_1.tilelang.tilelang_hc_post"


class _NpuTensor(torch.Tensor):
    """CPU storage that reports the NPU device, so the pre-kernel guards run."""

    @property
    def device(self):
        return torch.device("npu")


def _npu(tensor):
    return tensor.as_subclass(_NpuTensor)


@pytest.mark.cpu
class TestOverrideFactories:
    def test_replaces_mhc_configs_and_keeps_fields(self):
        config = build_model_config("deepseek_v4_1_debugmodel")
        reference = build_model_config("deepseek_v4_1_debugmodel")

        apply_overrides(OverrideConfig(imports=[HC_PRE_OVERRIDE, HC_POST_OVERRIDE]), config)

        for layer, ref_layer in zip(config.layers[:4], reference.layers[:4], strict=True):
            assert isinstance(layer.hc_attn_pre, TilelangV41HcPre.Config)
            assert isinstance(layer.hc_ffn_pre, TilelangV41HcPre.Config)
            assert isinstance(layer.hc_post, TilelangV41HcPost.Config)
            for field in ("hc_mult", "dim", "sinkhorn_iters", "hc_eps", "norm_eps"):
                assert getattr(layer.hc_attn_pre, field) == getattr(ref_layer.hc_attn_pre, field)


@pytest.mark.cpu
class TestHcPostRankGuard:
    """``y``/``residual``/``post``/``comb`` must agree on the rank convention."""

    @staticmethod
    def _module():
        return TilelangV41HcPost.Config().build()

    def test_accepts_token_major_operands_up_to_the_device_check(self):
        module = self._module()
        tokens, hidden, streams = 8, 128, 4
        y = torch.randn(tokens, hidden, dtype=torch.bfloat16)
        residual = torch.randn(tokens, streams, hidden, dtype=torch.bfloat16)
        post = torch.rand(tokens, streams, dtype=torch.float32)
        comb = torch.rand(tokens, streams, streams, dtype=torch.float32)

        with pytest.raises(ValueError, match="requires NPU inputs"):
            module(y, residual, post, comb)

    def test_rejects_mixed_rank_convention(self):
        module = self._module()
        tokens, hidden, streams = 8, 128, 4
        y = torch.randn(tokens, hidden, dtype=torch.bfloat16)
        # residual already batch-first while the other operands stay token-major.
        residual = torch.randn(1, tokens, streams, hidden, dtype=torch.bfloat16)
        post = torch.rand(tokens, streams, dtype=torch.float32)
        comb = torch.rand(tokens, streams, streams, dtype=torch.float32)

        with pytest.raises(ValueError, match="token-major"):
            module(y, residual, post, comb)

    def test_rejects_mixed_post_rank(self):
        module = self._module()
        tokens, hidden, streams = 8, 128, 4
        y = torch.randn(tokens, hidden, dtype=torch.bfloat16)
        residual = torch.randn(tokens, streams, hidden, dtype=torch.bfloat16)
        post = torch.rand(1, tokens, streams, dtype=torch.float32)
        comb = torch.rand(tokens, streams, streams, dtype=torch.float32)

        with pytest.raises(ValueError, match="token-major"):
            module(y, residual, post, comb)


@pytest.mark.cpu
class TestHcPreGuards:
    def test_rejects_non_npu_input(self):
        module = TilelangV41HcPre.Config(dim=128, hc_mult=4).build()
        x = torch.randn(64, 4, 128, dtype=torch.bfloat16)
        pre_mix = torch.zeros(64, 4, dtype=torch.float32)

        with pytest.raises(ValueError, match="requires NPU input"):
            module(x, pre_mix)


@pytest.mark.cpu
class TestHcPreTokenMajorFolding:
    """3-D ``[T,N,D]`` callers must reach the kernel as 4-D ``[1,T,N,D]``."""

    @staticmethod
    def _record(monkeypatch, tokens, hidden, streams):
        calls = []

        def fake(x, pre_mix, hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps, norm_eps):
            calls.append(
                {
                    "x": x,
                    "pre_mix": pre_mix,
                    "hc_fn": hc_fn,
                    "hc_scale": hc_scale,
                    "hc_base": hc_base,
                    "hc_mult": hc_mult,
                    "sinkhorn_iters": sinkhorn_iters,
                    "eps": eps,
                    "norm_eps": norm_eps,
                }
            )
            return (
                torch.zeros(1, tokens, hidden, dtype=torch.bfloat16),
                torch.zeros(1, tokens, streams, dtype=torch.float32),
                torch.zeros(1, tokens, streams, dtype=torch.float32),
                torch.zeros(1, tokens, streams, streams, dtype=torch.float32),
            )

        monkeypatch.setattr(override_module, "tilelang_mhc_pre_v41", fake)
        return calls

    def test_folds_token_axis_and_restores_caller_shape(self, monkeypatch):
        module = TilelangV41HcPre.Config(dim=128, hc_mult=4).build()
        calls = self._record(monkeypatch, 64, 128, 4)
        x = _npu(torch.randn(64, 4, 128, dtype=torch.bfloat16))
        pre_mix = _npu(torch.zeros(64, 4, dtype=torch.float32))

        y, pre, post, comb = module(x, pre_mix)

        assert calls[0]["x"].shape == (1, 64, 4, 128)
        assert calls[0]["pre_mix"].shape == (1, 64, 4)
        assert calls[0]["hc_mult"] == 4
        assert calls[0]["hc_fn"].dtype == torch.float32
        # The caller keeps its token-major view: no stray leading batch axis.
        assert y.shape == (64, 128)
        assert pre.shape == (64, 4)
        assert post.shape == (64, 4)
        assert comb.shape == (64, 4, 4)

    def test_keeps_batch_first_callers_untouched(self, monkeypatch):
        module = TilelangV41HcPre.Config(dim=128, hc_mult=4).build()
        calls = self._record(monkeypatch, 64, 128, 4)
        x = _npu(torch.randn(1, 64, 4, 128, dtype=torch.bfloat16))
        pre_mix = _npu(torch.zeros(1, 64, 4, dtype=torch.float32))

        y, pre, post, comb = module(x, pre_mix)

        assert calls[0]["x"].shape == (1, 64, 4, 128)
        assert y.shape == (1, 64, 128)
        assert pre.shape == (1, 64, 4)
        assert post.shape == (1, 64, 4)
        assert comb.shape == (1, 64, 4, 4)


@pytest.mark.cpu
class TestHcPostTokenMajorFolding:
    """2-D/3-D callers must reach the kernel as 3-D/4-D operands."""

    @staticmethod
    def _record(monkeypatch, tokens, hidden, streams):
        calls = []

        def fake(y, residual, post, comb):
            calls.append({"y": y, "residual": residual, "post": post, "comb": comb})
            return torch.zeros(1, tokens, hidden, dtype=torch.bfloat16)

        monkeypatch.setattr(override_module, "tilelang_mhc_post", fake)
        return calls

    def test_folds_token_axis_and_restores_caller_shape(self, monkeypatch):
        module = TilelangV41HcPost.Config().build()
        calls = self._record(monkeypatch, 64, 128, 4)
        y = _npu(torch.randn(64, 128, dtype=torch.bfloat16))
        residual = _npu(torch.randn(64, 4, 128, dtype=torch.bfloat16))
        post = _npu(torch.rand(64, 4, dtype=torch.float32))
        comb = _npu(torch.rand(64, 4, 4, dtype=torch.float32))

        out = module(y, residual, post, comb)

        assert calls[0]["y"].shape == (1, 64, 128)
        assert calls[0]["residual"].shape == (1, 64, 4, 128)
        # The kernel takes ``post`` with a trailing singleton stream axis.
        assert calls[0]["post"].shape == (1, 64, 4, 1)
        assert calls[0]["comb"].shape == (1, 64, 4, 4)
        assert out.shape == (64, 128)
        assert out.dtype == torch.bfloat16

    def test_keeps_batch_first_callers_untouched(self, monkeypatch):
        module = TilelangV41HcPost.Config().build()
        calls = self._record(monkeypatch, 64, 128, 4)
        y = _npu(torch.randn(1, 64, 128, dtype=torch.bfloat16))
        residual = _npu(torch.randn(1, 64, 4, 128, dtype=torch.bfloat16))
        post = _npu(torch.rand(1, 64, 4, dtype=torch.float32))
        comb = _npu(torch.rand(1, 64, 4, 4, dtype=torch.float32))

        out = module(y, residual, post, comb)

        assert calls[0]["y"].shape == (1, 64, 128)
        assert out.shape == (1, 64, 128)


@pytest.mark.cpu
class TestHcPreValidationBoundaries:
    """Guards that sit behind the device check but in front of the kernel."""

    @staticmethod
    def _operands(tokens=64, hidden=128, streams=4, dtype=torch.bfloat16, mix_dtype=torch.float32):
        x = _npu(torch.randn(1, tokens, streams, hidden, dtype=dtype))
        pre_mix = _npu(torch.zeros(1, tokens, streams, dtype=mix_dtype))
        return x, pre_mix

    def test_rejects_non_mhc4_config(self):
        module = TilelangV41HcPre.Config(dim=128, hc_mult=2).build()
        x, pre_mix = self._operands(streams=2)

        with pytest.raises(ValueError, match="hc_mult=4"):
            module(x, pre_mix)

    def test_rejects_unaligned_hidden(self):
        module = TilelangV41HcPre.Config(dim=48, hc_mult=4).build()
        x, pre_mix = self._operands(hidden=48)

        with pytest.raises(ValueError, match="divisible by 64"):
            module(x, pre_mix)

    def test_rejects_wrong_dtype(self):
        module = TilelangV41HcPre.Config(dim=128, hc_mult=4).build()
        x, pre_mix = self._operands(dtype=torch.float32)

        with pytest.raises(ValueError, match=r"torch\.bfloat16"):
            module(x, pre_mix)

    def test_rejects_token_misalignment(self):
        module = TilelangV41HcPre.Config(dim=128, hc_mult=4).build()
        x, pre_mix = self._operands(tokens=63)

        with pytest.raises(ValueError, match="multiple of 64"):
            module(x, pre_mix)

    def test_rejects_mismatched_pre_mix(self):
        module = TilelangV41HcPre.Config(dim=128, hc_mult=4).build()
        x, _ = self._operands()
        bad_mix = _npu(torch.zeros(1, 63, 4, dtype=torch.float32))

        with pytest.raises(ValueError, match="pre_mix"):
            module(x, bad_mix)


@pytest.mark.cpu
class TestHcPostValidationBoundaries:
    @staticmethod
    def _module():
        return TilelangV41HcPost.Config().build()

    @staticmethod
    def _operands(tokens=64, hidden=128, streams=4):
        return (
            _npu(torch.randn(1, tokens, hidden, dtype=torch.bfloat16)),
            _npu(torch.randn(1, tokens, streams, hidden, dtype=torch.bfloat16)),
            _npu(torch.rand(1, tokens, streams, dtype=torch.float32)),
            _npu(torch.rand(1, tokens, streams, streams, dtype=torch.float32)),
        )

    def test_rejects_residual_that_does_not_match_y(self):
        module = self._module()
        y, _, post, comb = self._operands()
        bad_residual = _npu(torch.randn(1, 64, 4, 64, dtype=torch.bfloat16))

        with pytest.raises(ValueError, match="to match y"):
            module(y, bad_residual, post, comb)

    def test_rejects_mismatched_post(self):
        module = self._module()
        y, residual, _, comb = self._operands()
        bad_post = _npu(torch.rand(1, 64, 5, dtype=torch.float32))

        with pytest.raises(ValueError, match="post shape"):
            module(y, residual, bad_post, comb)

    def test_rejects_mismatched_comb(self):
        module = self._module()
        y, residual, post, _ = self._operands()
        bad_comb = _npu(torch.rand(1, 64, 4, 5, dtype=torch.float32))

        with pytest.raises(ValueError, match="comb shape"):
            module(y, residual, post, bad_comb)

    def test_rejects_wrong_dtype(self):
        module = self._module()
        _, residual, post, comb = self._operands()
        bad_y = _npu(torch.randn(1, 64, 128, dtype=torch.float32))

        with pytest.raises(ValueError, match=r"torch\.bfloat16"):
            module(bad_y, residual, post, comb)
