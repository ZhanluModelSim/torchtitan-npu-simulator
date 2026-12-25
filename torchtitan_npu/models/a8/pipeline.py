# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model-owned PP4 execution order for a single captured A8 microbatch."""

from .etd import ETDGeometry
from .model_a import ModelAGeometry


def pipeline_stages(geometry: ModelAGeometry | ETDGeometry) -> tuple[tuple[str, ...], ...]:
    layers = tuple(f"layers.{i}" for i in range(geometry.n_layers))
    if isinstance(geometry, ETDGeometry):
        start = geometry.encoder_layers
        end = start + geometry.think_layers
        # Crossing the PP boundary between Think passes would introduce a
        # backward edge in the forward schedule. One stage owns both visits.
        think = ("mod_norm", "mod_scorer", *layers[start:end]) * geometry.think_loops
        middle = end + geometry.decoder_layers // 2
        blocks = (layers[:start], think, layers[end:middle], layers[middle:])
    else:
        if len(layers) % 4:
            raise ValueError("Model A PP4 needs four equal decoder blocks")
        width = len(layers) // 4
        blocks = tuple(layers[i : i + width] for i in range(0, len(layers), width))
    return (("tok_embeddings", *blocks[0]), blocks[1], blocks[2], (*blocks[3], "final_norm", "logits_loss"))
