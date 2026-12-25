# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Keep Model A's trainable indexer and KL objective outside the sparse core."""

from .kimi import chunk_kda
from .kimi_dsa import dsa_attention


def install_model_a_fusions(scope) -> dict[str, str]:
    from torchtitan_npu.models.a8 import model_a

    def delta(module, q, k, v, g, beta):
        # Model A uses an unclamped channel decay with Q/K normalization in the core.
        a_log, dt_bias = module._decay_parameters()
        return chunk_kda(q, k, v, g, beta, a_log, dt_bias, None)

    def selected(q, k, v, indices, scale):
        output, _ = dsa_attention(q, k, v, indices, scale)
        return output

    scope.replace(model_a.KDA, "_chunk_kda", delta)
    scope.replace(model_a, "selected_key_attention", selected)
    return {
        "a8_kda": "virtual chunk_kda with channel decay and per-head beta",
        "a8_dsa": "virtual selected attention over global top-k and local window, native indexer and KL",
    }
