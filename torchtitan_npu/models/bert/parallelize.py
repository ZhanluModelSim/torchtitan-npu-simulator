# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Apply FSDP2 to the BERT embeddings, encoder layers, and task head."""

from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torchtitan.config import TORCH_DTYPE_MAP
from torchtitan.distributed.fsdp import disable_fsdp_gradient_division, get_fsdp_reshard_after_forward_policy


def apply_bert_fsdp(model, mesh, training, parallelism):
    fsdp_config = {
        "mesh": mesh,
        "mp_policy": MixedPrecisionPolicy(
            param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],  # pyrefly: ignore [bad-argument-type]
            reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],  # pyrefly: ignore [bad-argument-type]
            cast_forward_inputs=False,
        ),
    }
    reshard = get_fsdp_reshard_after_forward_policy(parallelism.fsdp_reshard_after_forward, pp_enabled=False)
    fully_shard(model.bert.embeddings, **fsdp_config, reshard_after_forward=reshard)
    for layer in model.bert.encoder.layer:
        fully_shard(layer, **fsdp_config, reshard_after_forward=reshard)
    fully_shard(model, **fsdp_config)
    # Trainer already divides summed CE by the global valid-example count.
    disable_fsdp_gradient_division(model)
    return model
