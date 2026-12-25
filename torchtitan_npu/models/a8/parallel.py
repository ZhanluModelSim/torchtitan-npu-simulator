# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sequence-parallel transitions and local attention parameter partitions for A8."""

from typing import Any

import torch
from torch import nn
from torch.distributed import _functional_collectives as funcol
from torch.distributed.device_mesh import DeviceMesh


def gather(x: torch.Tensor, mesh: DeviceMesh | None, dim: int = 1) -> torch.Tensor:
    """Sequence shards to a shared input, with reduce-scatter in backward."""
    if mesh is None or mesh.size() == 1:
        return x
    return funcol.all_gather_single(x.contiguous(), dim % x.ndim, mesh)


def reduce_scatter(x: torch.Tensor, mesh: DeviceMesh | None, dim: int = 1) -> torch.Tensor:
    """Sum partial outputs and return the local sequence interval."""
    if mesh is None or mesh.size() == 1:
        return x
    return funcol.reduce_scatter_single(x.contiguous(), "sum", dim % x.ndim, mesh)


class _ReduceSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mesh):
        return funcol.all_reduce(x.contiguous(), "sum", mesh)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        return grad_outputs[0], None


class _CopyToGroup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mesh):
        ctx.mesh = mesh
        return x

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        return funcol.all_reduce(grad_outputs[0].contiguous(), "sum", ctx.mesh), None


def reduce_sum(x: torch.Tensor, mesh: DeviceMesh | None) -> torch.Tensor:
    """Sum partial results, passing a single downstream gradient to each rank."""
    return x if mesh is None or mesh.size() == 1 else _ReduceSum.apply(x, mesh)


def copy_to_group(x: torch.Tensor, mesh: DeviceMesh | None) -> torch.Tensor:
    """An already replicated value receives contributions from all its consumers."""
    return x if mesh is None or mesh.size() == 1 else _CopyToGroup.apply(x, mesh)


def mark_sharded(param: nn.Parameter) -> nn.Parameter:
    # FSDP must reduce these parameters only across ranks owning the same heads.
    param._a8_tp_sharded = True  # type: ignore[attr-defined]
    return param


def shard_parameter(param: nn.Parameter, mesh: DeviceMesh | None, dim: int = 0) -> nn.Parameter:
    if mesh is None or mesh.size() == 1:
        return param
    if param.size(dim) % mesh.size():
        raise ValueError(f"A8 cannot split shape {tuple(param.shape)} on dim {dim} across TP={mesh.size()}")
    shard = param.detach().chunk(mesh.size(), dim)[mesh.get_local_rank()]
    return mark_sharded(
        nn.Parameter(shard.clone(memory_format=torch.contiguous_format), requires_grad=param.requires_grad)
    )


def shard_linear(module: nn.Linear, mesh: DeviceMesh | None, dim: int = 0) -> None:
    """Partition a column (dim 0) or row (dim 1) parallel projection in place."""
    if mesh is None or mesh.size() == 1:
        return
    if dim not in (0, 1) or (dim == 1 and module.bias is not None):
        raise ValueError("A8 row-parallel projections require bias-free local partial outputs")
    assert isinstance(module.weight, nn.Parameter)
    module.weight = shard_parameter(module.weight, mesh, dim)
    if module.bias is not None:
        module.bias = shard_parameter(module.bias, mesh)
    module.out_features, module.in_features = module.weight.shape


def sequence_slice(tokens, labels, extra_kwargs, *, cp_mesh, tp_mesh):
    """Select one contiguous TP-within-CP span from an already shifted document."""
    tp = tp_mesh.size() if tp_mesh is not None else 1
    cp = cp_mesh.size() if cp_mesh is not None else 1
    rank = (cp_mesh.get_local_rank() if cp_mesh is not None else 0) * tp
    rank += tp_mesh.get_local_rank() if tp_mesh is not None else 0
    length, remainder = divmod(tokens.size(1), tp * cp)
    if not length or remainder:
        raise ValueError("A8 requires equal nonempty sequence shards")
    start, end = rank * length, (rank + 1) * length
    kwargs = dict(extra_kwargs)
    if "positions" in kwargs:
        kwargs["positions"] = kwargs["positions"][:, start:end].contiguous()
    if start:
        kwargs["engram_prefix"] = tokens[:, max(0, start - 3) : start].contiguous()
    return tokens[:, start:end].contiguous(), labels[:, start:end].contiguous(), kwargs
