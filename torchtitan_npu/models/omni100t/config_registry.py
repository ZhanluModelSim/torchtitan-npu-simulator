# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchTitan configuration for the Omni100T v3 Tiny text workload."""

from dataclasses import dataclass
from itertools import pairwise

import torch
import torch.distributed as dist
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.nn import functional as F
from torchtitan.components.loss import IGNORE_INDEX, BaseLoss
from torchtitan.components.optimizer import default_adamw
from torchtitan.config import TORCH_DTYPE_MAP, ParallelismConfig, TrainingConfig
from torchtitan.distributed.fsdp import (
    disable_fsdp_gradient_division,
    get_fsdp_reshard_after_forward_policy,
)
from torchtitan.distributed.utils import dist_sum_tensor
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from .layers import MoE, Omni20TTinyGeometry, Omni100TDsaGeometry, TinyGeometry
from .model import Omni100TTrainingModel


class Omni100TLoss(BaseLoss):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseLoss.Config):
        mtp_weight: float
        closed_document: bool = False

    def __init__(self, config: Config, *, compile_config=None) -> None:
        self.mtp_weight = config.mtp_weight
        self.closed_document = config.closed_document

    def __call__(
        self,
        pred: tuple[torch.Tensor, ...],
        labels: torch.Tensor,
        global_valid_tokens: torch.Tensor | float | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        main, *auxiliary = pred
        # TorchTitan supplies next-token labels. Each MTP head predicts
        # further ahead and therefore has its own number of valid targets.
        targets = [labels[:, offset : offset + logits.shape[1]] for offset, logits in enumerate(auxiliary, start=1)]
        if self.closed_document:
            # The 2030 reference supervises T-1 positions. The runner has
            # already excluded the terminal label from global_valid_tokens.
            main, labels = main[:, :-1], labels[:, :-1]
        reduction = "mean" if global_valid_tokens is None else "sum"
        loss = F.cross_entropy(main.flatten(0, 1).float(), labels.flatten(), reduction=reduction)
        if global_valid_tokens is not None:
            loss = loss / global_valid_tokens

        if not auxiliary:
            return loss, {}
        if global_valid_tokens is None:
            counts = (1,) * len(auxiliary)
        else:
            counts_tensor = torch.stack([(target != IGNORE_INDEX).sum() for target in targets])
            # EP partitions the DP ranks and does not replicate input batches. WORLD
            # is the data-parallel group. Combine all MTP counts in one sum.
            if dist.is_initialized() and dist.get_world_size() > 1:
                if labels.numel() * dist.get_world_size() <= torch.iinfo(torch.int32).max:
                    counts_tensor = counts_tensor.int()
                counts_tensor = dist_sum_tensor(counts_tensor, extra_pg=dist.group.WORLD)
            counts = counts_tensor.clamp_min(1).unbind()
        for logits, target, count in zip(auxiliary, targets, counts, strict=True):
            head_loss = F.cross_entropy(logits.flatten(0, 1).float(), target.flatten(), reduction=reduction)
            loss = loss + self.mtp_weight * (head_loss / count)
        return loss, {}


def _shard_moe_layer(layer, dims, options):
    from torch.distributed.fsdp._fully_shard._fsdp_common import ShardPlacementResult
    from torch.distributed.fsdp._fully_shard._fsdp_init import _get_mesh_info
    from torch.distributed.tensor import Shard

    layer.ffn.shard_experts(dims.get_mesh("ep"))
    experts = {layer.ffn.w_gate, layer.ffn.w_up, layer.ffn.w_down}
    expert_mesh = _get_mesh_info(dims.get_mesh("efsdp"), None)
    dense_mesh = _get_mesh_info(options["mesh"], None)

    def placement(param):
        return ShardPlacementResult(placement=Shard(0), mesh_info=expert_mesh if param in experts else dense_mesh)

    fully_shard(layer, **options, shard_placement_fn=placement)


def _parallelize_omni(
    model,
    *,
    parallel_dims,
    training,
    parallelism,
    compile_config,
    ac_config,
    dump_folder,
):
    if ac_config is not None or compile_config.enable:
        raise ValueError("Omni supports eager execution without activation checkpointing")
    if training.global_batch_size not in {-1, training.local_batch_size * parallel_dims.world_size}:
        raise ValueError("Omni Tiny currently supports one microbatch per step")
    if parallel_dims.world_size == 1:
        return model
    is_dsa = isinstance(model.config.geometry, Omni100TDsaGeometry)
    if is_dsa and not model.tok_embeddings.weight.is_meta:
        raise ValueError("Omni100T distributed capture requires Meta parameters")
    if is_dsa and not parallel_dims.ep_enabled:
        raise ValueError("Omni100T distributed capture requires EP")
    if not is_dsa and (not isinstance(model.config.geometry, Omni20TTinyGeometry) or parallel_dims.ep_enabled):
        raise ValueError("Omni20T Tiny multi-rank supports only pure FSDP")
    if parallel_dims.dp_shard != parallel_dims.world_size or any(
        degree != 1 for degree in (parallel_dims.tp, parallel_dims.cp, parallel_dims.pp)
    ):
        raise ValueError("Omni distributed capture requires fully sharded DP without TP/CP/PP")

    if parallel_dims.spmd_backend != "partial_dtensor":
        raise ValueError("Omni FSDP requires partial_dtensor")
    mesh = parallel_dims.get_mesh("fsdp")
    # Every rank must enter the same core-layer collectives, even when all
    # its local tokens have halted. The existing token mask preserves outputs.
    model.model.run_all_core_loops = True
    if training.mixed_precision_param != "float32":
        raise ValueError("Omni FSDP requires FP32 model compute")
    policy = MixedPrecisionPolicy(
        reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
        cast_forward_inputs=False,
    )
    reshard = get_fsdp_reshard_after_forward_policy(parallelism.fsdp_reshard_after_forward, False)
    options = dict(mesh=mesh, mp_policy=policy, reshard_after_forward=reshard)
    if is_dsa and model.config.geometry.host_engram:
        from .host_engram import OmniHostTable

        tables = [module for module in model.modules() if isinstance(module, OmniHostTable)]
        for table in tables:
            table.shard_meta_rows(parallel_dims)
        options["ignored_params"] = {table.weight for table in tables}
    # Independent units keep the reused embedding, head and core layers from
    # gathering all of the model's weights in a single operation.
    for module in (model.tok_embeddings, *model.layers, *model.mtp_layers, model.lm_head):
        if is_dsa and isinstance(getattr(module, "ffn", None), MoE):
            _shard_moe_layer(module, parallel_dims, options)
        else:
            fully_shard(module, **options)
    if is_dsa:
        # The per-layer embedding is read only once. Leaving its 96 GiB
        # reference weight in the root keeps it gathered across all layers.
        fully_shard(model.model.ple, **options)
    fully_shard(model, **options)
    if is_dsa:
        # Static DSA visits each decoder once. As in DeepSeek V4, prefetch
        # the next unit's dense and expert groups on the FSDP stream.
        # Embeddings and lm_head are reused by MTP and must not repeatedly
        # trigger the decoder. Other backprop edges retain native ordering.
        model.set_modules_to_forward_prefetch([model.tok_embeddings, model.model.ple])
        model.model.ple.set_modules_to_forward_prefetch([model.layers[0]])
        for current, following in pairwise(model.layers):
            current.set_modules_to_forward_prefetch([following])
            following.set_modules_to_backward_prefetch([current])
        model.layers[-1].set_modules_to_forward_prefetch([model.lm_head])
    disable_fsdp_gradient_division(model)
    return model


def omni100t_v3_tiny(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _tiny_trainer(TinyGeometry(), flavor="v3_tiny", num_mtp_layers=num_mtp_layers)


def omni20t_tiny(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _tiny_trainer(Omni20TTinyGeometry(), flavor="20t_tiny", num_mtp_layers=num_mtp_layers)


def omni100t_dsa_tiny(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _tiny_trainer(Omni100TDsaGeometry(), flavor="dsa_tiny", num_mtp_layers=num_mtp_layers)


def omni100t_dsa(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _tiny_trainer(Omni100TDsaGeometry.reference(), flavor="dsa", num_mtp_layers=num_mtp_layers)


def _tiny_trainer(geometry: TinyGeometry, *, flavor: str, num_mtp_layers: int) -> Trainer.Config:
    if num_mtp_layers not in (0, 2):
        raise ValueError("Omni Tiny includes the reference model's two MTP heads")
    model = Omni100TTrainingModel.Config(geometry=geometry)
    return Trainer.Config(
        model_spec=ModelSpec(
            name="omni100t",
            flavor=flavor,
            model=model,
            parallelize_fn=_parallelize_omni,
            pipelining_fn=None,
            post_optimizer_build_fn=None,
            state_dict_adapter=None,
        ),
        loss=Omni100TLoss.Config(
            mtp_weight=model.geometry.mtp_loss_weight, closed_document=isinstance(geometry, Omni100TDsaGeometry)
        ),
        optimizer=default_adamw(lr=8e-4),
        parallelism=ParallelismConfig(context_parallel_load_balancer=None, spmd_backend="partial_dtensor"),
        training=TrainingConfig(
            local_batch_size=1,
            seq_len=32,
            steps=1,
            dtype="float32",
            mixed_precision_param="float32",
            mixed_precision_reduce="float32",
        ),
    )
