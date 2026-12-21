# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in pointwise fusion for the Qwen text performance recipe."""

from dataclasses import dataclass

import spmd_types as spmd
from torchtitan.models.qwen3_5.rope import MRoPE

from torchtitan_npu.override.common.rope import _npu_rotary_mul_shared_axis


class AscQwenMRoPE(MRoPE):
    @dataclass(kw_only=True, slots=True)
    class Config(MRoPE.Config):
        pass

    @staticmethod
    def apply_rotary_emb(query, key, rope_cache, *, inverse=False):
        if query.device.type != "npu" or inverse:
            return MRoPE.apply_rotary_emb(query, key, rope_cache, inverse=inverse)
        width = query.shape[-1]
        # The native Qwen policy multiplies FP32 activations and FP32 cache
        # values, then rounds the final result back to the projection dtype.
        cos, sin = rope_cache[..., :width].float(), rope_cache[..., width:].float()
        with spmd.no_typecheck():
            q = _npu_rotary_mul_shared_axis(query, cos, sin, "half").type_as(query)
            k = None if key is None else _npu_rotary_mul_shared_axis(key, cos, sin, "half").type_as(key)
        if spmd.is_type_checking():
            spmd.assert_type_like(q, query)
            if k is not None:
                spmd.assert_type_like(k, key)
        return q if k is None else (q, k)
