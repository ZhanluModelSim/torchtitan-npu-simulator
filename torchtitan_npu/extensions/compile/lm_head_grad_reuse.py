# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging

import torch
from torch import fx
from torch.multiprocessing.reductions import StorageWeakRef
from torchtitan.experiments.graph_trainer.common_utils import (
    node_tensor_meta,
    parameter_gradient_fqns,
    same_tensor_metadata,
    sole_user,
    walk_up_unary_chain,
)

from torchtitan_npu.patches.torchtitan.experiments.graph_trainer import register_graph_pass

logger = logging.getLogger(__name__)

_ADD = torch.ops.aten.add.Tensor
_REDUCE_SCATTER = torch.ops._c10d_functional.reduce_scatter_tensor.default
_TO_COPY = torch.ops.aten._to_copy.default
_GRAD_LAYOUT_OPS = (
    torch.ops.aten.alias.default,
    torch.ops.aten.clone.default,
    torch.ops.aten.detach.default,
    torch.ops.aten.permute.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten.view.default,
    torch.ops.aten._unsafe_view.default,
)


def _is_grad_cast(node: fx.Node) -> bool:
    if node.target != _TO_COPY or not node.args or not isinstance(node.args[0], fx.Node):
        return False
    source = node_tensor_meta(node.args[0])
    grad = node_tensor_meta(node)
    if source is None or grad is None:
        return False
    return (
        source.dtype == torch.bfloat16
        and grad.dtype == torch.float32
        and grad.layout == torch.strided
        and grad.ndim == 2
        and all(type(size) is int for size in grad.shape)
        and grad.is_contiguous()
    )


def _match_chunk_adds(
    reduce_scatter: fx.Node,
) -> tuple[list[tuple[fx.Node, fx.Node, fx.Node]], tuple[fx.Node, ...]]:
    if not reduce_scatter.args or not isinstance(reduce_scatter.args[0], fx.Node):
        return [], ()
    chain = walk_up_unary_chain(reduce_scatter.args[0], reduce_scatter, lambda node: node.target in _GRAD_LAYOUT_OPS)
    if chain is None:
        return [], ()
    node = chain[0]
    adds = []
    while node.target == _ADD:
        if len(node.args) != 2 or node.kwargs:
            return [], ()
        lhs, rhs = node.args
        if not isinstance(lhs, fx.Node) or not isinstance(rhs, fx.Node) or lhs is rhs:
            return [], ()
        if not _is_grad_cast(rhs):
            return [], ()
        if not same_tensor_metadata(lhs, node) or not same_tensor_metadata(lhs, rhs):
            return [], ()
        adds.append((node, lhs, rhs))
        node = lhs

    if not _is_grad_cast(node):
        return [], ()
    return adds[::-1], chain[1:]


def _rebase_tail_aliases(
    tail: tuple[fx.Node, ...], output: torch.Tensor, buffer: torch.Tensor
) -> dict[fx.Node, torch.Tensor] | None:
    original = StorageWeakRef(output.untyped_storage())
    rebased = {}
    for node in tail:
        value = node_tensor_meta(node)
        if value is None or StorageWeakRef(value.untyped_storage()) != original:
            continue
        if value.dtype != buffer.dtype:
            return None
        offset = buffer.storage_offset() + value.storage_offset() - output.storage_offset()
        try:
            rebased[node] = buffer.as_strided(value.shape, value.stride(), offset)
        except RuntimeError:
            return None
    return rebased


def _reuse_add_buffer(add: fx.Node, lhs: fx.Node, rhs: fx.Node, tail: tuple[fx.Node, ...]) -> bool:
    # An untouched out-of-place add starts a fresh buffer for later chunks.
    # Keep mutations within the chain so the only aliasing users to rebase are
    # the layout ops between the last add and the reduce-scatter.
    if not sole_user(lhs, add) or len(add.users) != 1:
        return False
    left, right, output = node_tensor_meta(lhs), node_tensor_meta(rhs), node_tensor_meta(add)
    if left is None or right is None or output is None:
        return False
    if StorageWeakRef(left.untyped_storage()) == StorageWeakRef(right.untyped_storage()):
        return False

    rebased = _rebase_tail_aliases(tail, output, left)
    if rebased is None:
        return False
    add.target = torch.ops.aten.add_.Tensor
    add.meta["val"] = left
    for node, value in rebased.items():
        node.meta["val"] = value
    return True


@register_graph_pass
def reuse_lm_head_grad_buffer_pass(gm: fx.GraphModule, _example_inputs: tuple) -> fx.GraphModule:
    """Reuse private FP32 buffers in a sharded, chunked LM Head gradient."""
    num_adds = 0
    for node in gm.graph.nodes:
        if node.target != _REDUCE_SCATTER or parameter_gradient_fqns(node) != ("lm_head.weight",):
            continue
        adds, tail = _match_chunk_adds(node)
        for index, (add, lhs, rhs) in enumerate(adds):
            num_adds += _reuse_add_buffer(add, lhs, rhs, tail if index == len(adds) - 1 else ())

    if num_adds:
        gm.graph.lint()
        gm.recompile()
        logger.info("Reused the FP32 LM Head gradient accumulator for %d chunk additions", num_adds)
    return gm
