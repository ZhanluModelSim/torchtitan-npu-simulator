# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A8 trainers and shared FSDP/EP placement for text capture."""

from dataclasses import replace
from typing import Any, cast

import torch
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import Replicate, Shard, distribute_tensor
from torchtitan.components.optimizer import default_adamw
from torchtitan.config import TORCH_DTYPE_MAP, ParallelismConfig, TrainingConfig
from torchtitan.distributed.fsdp import disable_fsdp_gradient_division, get_fsdp_reshard_after_forward_policy
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from torchtitan_npu.models.omni100t.config_registry import _dp_mesh, _pack_uneven_linears, _shard_moe_layer
from torchtitan_npu.models.omni100t.host_engram import OmniHostTable
from torchtitan_npu.models.omni100t.layers import Linear

from . import etd, model_a
from .etd import ETDGeometry
from .model import A8Loss, A8TrainingModel
from .model_a import DSA, ModelAGeometry


def _sequence_mesh(dims):
    # TP ranks own distinct tokens outside attention. Shard the replicated
    # projections across the entire sequence group, including their gradients.
    if not dims.tp_enabled:
        return _dp_mesh(dims, "fsdp")
    if not dims.dp_replicate_enabled:
        return dims.world_mesh
    return dims.world_mesh._unflatten(
        0, (dims.dp_replicate, dims.world_size // dims.dp_replicate), ("dp_replicate", "fsdp")
    )


def _shard_tp_layer(layer, dims, options, head_names):
    from torch.distributed.fsdp._fully_shard._fsdp_common import FSDPMeshInfo, ShardPlacementResult
    from torch.distributed.fsdp._fully_shard._fsdp_init import _get_mesh_info

    # Each parameter has exactly one owner per DP replica. Head partitions
    # use FSDP only across peers with the same TP coordinate. Routed experts
    # already span TP through the independent EP x EFSDP layout.
    dense = cast("FSDPMeshInfo", _get_mesh_info(options["mesh"], None))
    heads = cast("FSDPMeshInfo", _get_mesh_info(_dp_mesh(dims, "fsdp"), None))
    meshes = {layer.get_parameter(name): heads for name in head_names}
    if layer.ffn is not None:
        layer.ffn.shard_experts(dims.get_mesh("ep"))
        experts = cast("FSDPMeshInfo", _get_mesh_info(_dp_mesh(dims, "efsdp"), None))
        for weight in (layer.ffn.w_gate, layer.ffn.w_up, layer.ffn.w_down):
            meshes[weight] = experts

    def placement(param):
        return ShardPlacementResult(placement=Shard(0), mesh_info=meshes.get(param, dense))

    fully_shard(layer, **options, shard_placement_fn=placement)


def parallelize_a8(model, *, parallel_dims, training, parallelism, compile_config, ac_config, dump_folder):
    if compile_config.enable:
        raise ValueError("A8 capture requires eager execution")
    bf16 = training.mixed_precision_param == "bfloat16"
    if bf16:
        for module in model.modules():
            if isinstance(module, Linear):
                module.mm_dtype = torch.bfloat16
    model.tp_mesh = parallel_dims.get_optional_mesh("tp")
    model.cp_mesh = parallel_dims.get_optional_mesh("cp")
    model.lm_head.sequence_degree = parallel_dims.tp * parallel_dims.cp
    if model.lm_head.sequence_degree > 1:
        if not model.tok_embeddings.weight.is_meta or not model.config.fsdp_capture_layout:
            raise ValueError("Distributed A8 is available only for sharded Meta capture")
        for layer in model.layers:
            if layer.ffn is not None:
                layer.ffn.routing.sequence_meshes = tuple(m for m in (model.tp_mesh, model.cp_mesh) if m is not None)
            if hasattr(layer, "attn"):
                model_a.configure_attention(layer.attn, parallel_dims)
            else:
                etd.configure_attention(layer.attention, parallel_dims)
    if model.config.mxfp8:
        from .quantization import enable_mxfp8

        model.quantized_parameters = enable_mxfp8(model)
    if ac_config is not None:
        ac_config.build(dump_folder=dump_folder).apply(model)
    if parallel_dims.world_size == 1:
        return model
    if not model.tok_embeddings.weight.is_meta or not model.config.fsdp_capture_layout:
        raise ValueError("Distributed A8 is available only for sharded Meta capture")
    if not parallel_dims.ep_enabled or parallel_dims.spmd_backend != "partial_dtensor":
        raise ValueError("Distributed A8 requires EP > 1 and partial_dtensor")

    mesh = _sequence_mesh(parallel_dims)
    model.sequence_mesh = mesh["fsdp"] if mesh.ndim == 2 else mesh
    policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16 if bf16 else None,
        reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
        cast_forward_inputs=False,
    )
    # A single vocabulary parameter receives both lookup and loss gradients.
    placements = [Replicate(), Shard(0)] if parallel_dims.dp_replicate_enabled else [Shard(0)]
    vocab = torch.nn.Parameter(distribute_tensor(model.tok_embeddings.weight.detach(), mesh, placements))
    model.tok_embeddings.weight = model.lm_head.weight = vocab
    model.tok_embeddings.vocab_reduce_dtype = model.lm_head.vocab_reduce_dtype = policy.reduce_dtype
    model.tok_embeddings.routing_meshes = tuple(
        m for m in (parallel_dims.get_mesh("ep"), parallel_dims.get_mesh("efsdp")) if m.size() > 1
    )
    ignored = {vocab}
    for table in model.modules():
        if isinstance(table, OmniHostTable):
            table.shard_meta_rows(parallel_dims)
            ignored.add(table.weight)
    options: dict[str, Any] = dict(
        mesh=mesh,
        mp_policy=policy,
        reshard_after_forward=get_fsdp_reshard_after_forward_policy(parallelism.fsdp_reshard_after_forward, False),
        ignored_params=ignored,
    )
    for layer in model.layers:
        head_names = {name for name, p in layer.named_parameters() if getattr(p, "_a8_tp_sharded", False)}
        _pack_uneven_linears(layer, model.sequence_mesh.size())
        if isinstance(getattr(layer, "attn", None), DSA):
            layer.attn.pack_fsdp()
        if parallel_dims.tp_enabled:
            _shard_tp_layer(layer, parallel_dims, options, head_names)
        elif layer.ffn is None:
            fully_shard(layer, **options)
        else:
            _shard_moe_layer(layer, parallel_dims, options)
    fully_shard(model, **options)
    disable_fsdp_gradient_division(model)
    return model


def _trainer(geometry: ModelAGeometry | ETDGeometry, *, flavor: str, num_mtp_layers: int) -> Trainer.Config:
    if num_mtp_layers:
        raise ValueError("A8 has no MTP modules")
    # The simulator selects host-sharded tables together with the sparse optimizer.
    model = A8TrainingModel.Config(geometry=replace(geometry, host_engram=False))
    return Trainer.Config(
        model_spec=ModelSpec(
            name="a8",
            flavor=flavor,
            model=model,
            parallelize_fn=parallelize_a8,
            pipelining_fn=None,
            post_optimizer_build_fn=None,
            state_dict_adapter=None,
        ),
        loss=A8Loss.Config(),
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


def a8_100t_model_a(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _trainer(ModelAGeometry(), flavor="100t_model_a", num_mtp_layers=num_mtp_layers)


def a8_100t_model_a_tiny(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _trainer(ModelAGeometry.tiny(), flavor="100t_model_a_tiny", num_mtp_layers=num_mtp_layers)


def a8_20t_etd(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _trainer(ETDGeometry(), flavor="20t_etd", num_mtp_layers=num_mtp_layers)


def a8_20t_etd_tiny(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _trainer(ETDGeometry.tiny(), flavor="20t_etd_tiny", num_mtp_layers=num_mtp_layers)
