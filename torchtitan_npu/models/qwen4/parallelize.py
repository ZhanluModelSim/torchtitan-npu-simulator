# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import TYPE_CHECKING, cast

from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import Shard
from torchtitan.config import TORCH_DTYPE_MAP
from torchtitan.distributed.fsdp import (
    disable_fsdp_gradient_division,
    enable_fsdp_symm_mem,
    get_fsdp_reshard_after_forward_policy,
)

from .ple_embedding import RowShardedPLEEmbedding

if TYPE_CHECKING:
    from torch import nn


def _shard_qwen4(model, mesh, training, parallelism):
    """Shard packed HF experts along channels when ranks outnumber experts."""
    param_dtype = TORCH_DTYPE_MAP[training.mixed_precision_param]
    policy = MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
        cast_forward_inputs=False,
    )
    reshard = get_fsdp_reshard_after_forward_policy(parallelism.fsdp_reshard_after_forward, pp_enabled=False)
    reshard_tail = parallelism.fsdp_reshard_after_forward == "always"
    shard_degree = mesh.size(-1)
    if model.enable_weight_tying:
        fully_shard(
            [model.tok_embeddings, model.norm, model.lm_head],
            mesh=mesh,
            mp_policy=policy,
            reshard_after_forward=reshard_tail,
        )
    else:
        fully_shard(model.tok_embeddings, mesh=mesh, mp_policy=policy, reshard_after_forward=reshard)
        fully_shard([model.norm, model.lm_head], mesh=mesh, mp_policy=policy, reshard_after_forward=reshard_tail)

    ple_weights: set[nn.Parameter] = set()
    for layer in model.layers:
        ignored: set[nn.Parameter] = set()
        if layer.ple is not None and shard_degree > 1:
            ngram = layer.ple.ple_embedding
            ngram.ngram_embedding = RowShardedPLEEmbedding(ngram.ngram_embedding, mesh, param_dtype)
            ignored.add(cast("nn.Parameter", ngram.ngram_embedding.weight))
            ple_weights.update(ignored)
        placements: dict[nn.Parameter, Shard] = {}
        if model.model.config.num_experts:
            experts = layer.mlp.experts
            for weight in (experts.gate_up_proj, experts.down_proj):
                if weight.shape[0] < shard_degree:
                    # FSDP permits uneven sharding only on the leading dimension.
                    for dim in (1, 2):
                        if weight.shape[dim] % shard_degree == 0:
                            placements[weight] = Shard(dim)
                            break
        fully_shard(
            layer,
            mesh=mesh,
            mp_policy=policy,
            reshard_after_forward=reshard,
            shard_placement_fn=placements.get,
            ignored_params=ignored,
        )
    fully_shard(model, mesh=mesh, mp_policy=policy, ignored_params=ple_weights)
    disable_fsdp_gradient_division(model)
    # An unscaled sum is sufficient for globally normalized token losses.
    # Explicit SUM avoids PyTorch selecting the NCCL-specific PREMUL_SUM(1).
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.set_force_sum_reduction_for_comms(True)
    if parallelism.enable_fsdp_symm_mem:
        enable_fsdp_symm_mem(model)


def parallelize_qwen4(model, *, parallel_dims, training, parallelism, compile_config, ac_config, dump_folder):
    if any(getattr(parallel_dims, key) != 1 for key in ("tp", "pp", "ep")):
        raise ValueError("Qwen4 supports DP replication, FSDP2 and contiguous context parallelism")
    if parallelism.spmd_backend != "partial_dtensor" or training.enable_cpu_offload:
        raise ValueError("Qwen4 requires partial_dtensor with device-resident parameters")
    if compile_config.enable and "model" in compile_config.components:
        raise ValueError("Packed Qwen4 training requires eager execution")
    if parallel_dims.cp_enabled:
        if parallelism.context_parallel_load_balancer is not None:
            raise ValueError("Qwen4 requires contiguous CP shards (no load balancer)")
        cp = parallel_dims.cp
        if training.seq_len % cp:
            raise ValueError("Qwen4 sequence length must be divisible by CP degree")
        for layer in model.layers:
            if layer.layer_type == "linear_attention":
                gdn = layer.linear_attn
                if gdn.num_k_heads % cp or gdn.num_v_heads % cp:
                    raise ValueError("Qwen4 GDN key and value head counts must be divisible by CP degree")
        model.context_parallel_mesh = parallel_dims.get_mesh("cp")
    if ac_config is not None:
        ac_config.build(dump_folder=dump_folder).apply(model)
    if parallel_dims.fsdp_enabled or parallel_dims.dp_replicate_enabled:
        # TorchTitan folds CP and DP sharding into the FSDP device mesh.
        names = ["dp_replicate", "fsdp"] if parallel_dims.dp_replicate_enabled else ["fsdp"]
        _shard_qwen4(model, parallel_dims.get_mesh(names), training, parallelism)
    return model
