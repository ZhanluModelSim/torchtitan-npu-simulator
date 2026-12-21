# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence
from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed._functional_collectives import all_to_all_single_autograd, wait_tensor
from torch.distributed.fsdp import FSDPModule
from torchtitan.config import TORCH_DTYPE_MAP
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.fsdp import (
    apply_fsdp_to_decoder,
    apply_fsdp_to_multimodal_encoder,
    resolve_fsdp_mesh,
    resolve_sparse_fsdp_mesh,
)
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.models.common.decoder_sharding import attention_activation_placement, dense_activation_placement


@dataclass(kw_only=True, slots=True)
class QwenParallelismConfig(ParallelismConfig):
    """Reduction policy for Qwen text recipes."""

    force_sum_reduction_for_comms: bool = False


def apply_qwen3_5_npu_fsdp(model, *, parallelism_context, training, parallelism):
    """Wrap vision independently of the decoder's pipeline stages."""
    dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallelism_context)
    edp_mesh, edp_mesh_dims = resolve_sparse_fsdp_mesh(parallelism_context)
    param_dtype = TORCH_DTYPE_MAP[training.mixed_precision_param]
    reduce_dtype = TORCH_DTYPE_MAP[training.mixed_precision_reduce]
    if model.vision_encoder is not None:
        apply_fsdp_to_multimodal_encoder(
            model.vision_encoder,
            dp_mesh,
            param_dtype=param_dtype,
            reduce_dtype=reduce_dtype,
            reshard_after_forward_policy=parallelism.fsdp_reshard_after_forward,
            pp_enabled=False,
            cpu_offload=training.enable_cpu_offload,
            dp_mesh_dims=dp_mesh_dims,
        )
    apply_fsdp_to_decoder(
        model,
        dp_mesh,
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        pp_enabled=parallelism_context.pp_enabled,
        cpu_offload=training.enable_cpu_offload,
        reshard_after_forward_policy=parallelism.fsdp_reshard_after_forward,
        ep_degree=parallelism_context.ep,
        edp_mesh=edp_mesh,
        dp_mesh_dims=dp_mesh_dims,
        edp_mesh_dims=edp_mesh_dims,
        symm_mem_scope=parallelism.fsdp_symm_mem_scope,
    )
    if isinstance(parallelism, QwenParallelismConfig) and parallelism.force_sum_reduction_for_comms:
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.set_force_sum_reduction_for_comms(True)


def exchange_sequence_heads(tensors: Sequence[torch.Tensor], group: dist.ProcessGroup) -> tuple[torch.Tensor, ...]:
    """Combine CP exchanges while preserving each projection's head order."""
    degree = group.size()
    if any(tensor.shape[1] % degree for tensor in tensors):
        raise ValueError("Each projection's channel count must be divisible by CP.")
    shards = [tensor.chunk(degree, 1) for tensor in tensors]
    packed = torch.cat([parts[rank] for rank in range(degree) for parts in shards], 1)
    packed = spmd.redistribute(packed, group, src=spmd.S(0), dst=spmd.S(1))
    return packed.split([parts[0].shape[1] for parts in shards], 1)


def start_sequence_heads_exchange(tensors: Sequence[torch.Tensor], group: dist.ProcessGroup):
    """Launch one peer-major autograd all-to-all for unequal Qwen projection widths."""
    degree = group.size()
    rows = tensors[0].shape[0]
    if any(
        tensor.ndim != 2 or tensor.shape[0] != rows or tensor.shape[1] % degree or tensor.dtype != tensors[0].dtype
        for tensor in tensors
    ):
        raise ValueError("CP exchange requires equal token rows, dtype and CP-divisible projection widths.")
    if spmd.is_type_checking():
        spmd.assert_type(tuple(tensors), dense_activation_placement(tp=spmd.S(1), cp=spmd.S(0)))
    widths = tuple(tensor.shape[1] // degree for tensor in tensors)
    # The temporary peer-major payload has a manual layout. Assert the logical
    # projection types at the two boundaries, rather than type the payload as
    # a model activation.
    with spmd.no_typecheck():
        peer_fields = [
            tensor.reshape(rows, degree, width).transpose(0, 1).reshape(degree, rows * width)
            for tensor, width in zip(tensors, widths, strict=True)
        ]
        packed = torch.cat(peer_fields, dim=1)
        pending = all_to_all_single_autograd(packed, None, None, group)
    return pending, rows, widths


def head_sharded_projection_placement() -> spmd.SpmdType:
    """Describe a full CP sequence with its projection channels sharded over CP."""
    dp, cp, tp = MeshAxisName.DP, MeshAxisName.CP, MeshAxisName.TP
    return spmd.SpmdType(
        {dp: spmd.V, cp: spmd.V, tp: spmd.V},
        partition_spec=spmd.PartitionSpec(dp, (tp, cp)),
    )


def finish_sequence_heads_exchange(pending: torch.Tensor, rows: int, widths: tuple[int, ...]):
    """Wait at consumption and restore per-field global token order."""
    with spmd.no_typecheck():
        exchanged = wait_tensor(pending)
        fields = tuple(
            field.reshape(-1, width).contiguous()
            for field, width in zip(
                exchanged.split([rows * width for width in widths], dim=1),
                widths,
                strict=True,
            )
        )
    if spmd.is_type_checking():
        spmd.assert_type(fields, head_sharded_projection_placement())
    return fields


def packed_attention_qkv_exchange(tensors: Sequence[torch.Tensor], group: dist.ProcessGroup):
    """Share one peer-major sequence-to-head collective across Q, K and V."""
    degree = group.size()
    if any(tensor.ndim != 3 or tensor.shape[1] % degree for tensor in tensors):
        raise ValueError("Packed attention requires three-dimensional, CP-divisible heads.")
    if spmd.is_type_checking():
        spmd.assert_type(tuple(tensors), attention_activation_placement())
    with spmd.no_typecheck():
        flattened = tuple(tensor.flatten(1) for tensor in tensors)
    if spmd.is_type_checking():
        spmd.assert_type(flattened, dense_activation_placement(tp=spmd.S(1), cp=spmd.S(0)))
    pending, rows, widths = start_sequence_heads_exchange(flattened, group)
    exchanged = finish_sequence_heads_exchange(pending, rows, widths)
    with spmd.no_typecheck():
        outputs = tuple(
            field.reshape(-1, tensor.shape[1] // degree, tensor.shape[-1])
            for field, tensor in zip(exchanged, tensors, strict=True)
        )
    if spmd.is_type_checking():
        dp, cp, tp = MeshAxisName.DP, MeshAxisName.CP, MeshAxisName.TP
        spmd.assert_type(
            outputs,
            spmd.SpmdType(
                {dp: spmd.V, cp: spmd.V, tp: spmd.V},
                partition_spec=spmd.PartitionSpec(dp, (tp, cp), None),
            ),
        )
    return outputs


def fixed_scalar_projection(projection, hidden: torch.Tensor, *, full_rows: int, cp_rank: int):
    """Preserve original narrow Cube projection row indices after trimming a pack."""
    rows = hidden.shape[0]
    if not full_rows or rows == full_rows:
        return projection(hidden)
    if hidden.ndim != 2 or rows > full_rows:
        raise ValueError("Unexpected Qwen scalar projection row geometry.")
    offset = cp_rank * rows % full_rows
    end = offset + rows
    first_rows = min(rows, full_rows - offset)
    with spmd.no_typecheck():
        if end <= full_rows:
            padded = F.pad(hidden, (0, 0, offset, full_rows - end))
        else:
            gap = hidden.new_zeros((full_rows - rows, hidden.shape[-1]))
            padded = torch.cat((hidden[first_rows:], gap, hidden[:first_rows]), dim=0)
    if spmd.is_type_checking():
        spmd.assert_type_like(padded, hidden)
    output = projection(padded)
    with spmd.no_typecheck():
        if end <= full_rows:
            selected = output[offset:end].contiguous()
        else:
            selected = torch.cat((output[offset:], output[: rows - first_rows]), dim=0)
    if spmd.is_type_checking():
        spmd.assert_type_like(selected, output)
    return selected


def head_to_sequence_shard(tensor: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    return spmd.redistribute(tensor, group, src=spmd.S(1), dst=spmd.S(0))


def shard_local_heads(tensor: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    return spmd.redistribute(tensor, group, src=spmd.R, dst=spmd.S(0))


@dataclass(frozen=True, slots=True)
class QwenCPMetadata:
    cu_seqlens: torch.Tensor
    cu_seqlens_cpu: torch.Tensor
    actual_seq_qlen: torch.Tensor


def build_sequence_metadata(varlen):
    cu = varlen.cu_seq_q
    cu = cu.to(torch.int64)
    cu_cpu = cu.cpu()
    return QwenCPMetadata(cu, cu_cpu, cu_cpu[1:])


def _to_qwen_cp_metadata(mask):
    if mask is None or isinstance(mask, QwenCPMetadata) or not hasattr(mask, "cu_seq_q"):
        return mask
    return build_sequence_metadata(mask)


def prepare_sequence_metadata(module, args, kwargs):
    masks = kwargs.get("attention_masks")
    if masks is None:
        return args, kwargs
    if isinstance(masks, dict):
        # Qwen3.5 hybrid attention passes one mask dict per consumer key;
        # convert each varlen entry to QwenCPMetadata in place.
        kwargs["attention_masks"] = {key: _to_qwen_cp_metadata(value) for key, value in masks.items()}
    elif not isinstance(masks, QwenCPMetadata):
        kwargs["attention_masks"] = build_sequence_metadata(masks)
    return args, kwargs
