# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pack compatible language-layer gathers without duplicating large forward buffers."""

import re
from functools import wraps
from unittest.mock import patch

import torch
from torch._inductor.fx_passes import bucketing
from torch._inductor.fx_passes.overlap_manual_scheduling import get_full_bucket_key
from torchtitan.experiments.graph_trainer import fsdp_passes
from torchtitan.experiments.graph_trainer.common_utils import _get_module_fqn, _is_backward_node

from .passes import compile_lock

_FORWARD_GATHER_LIMIT = 512 * 1024**2
_LANGUAGE_BLOCK = re.compile(r"^(?:model\.)?layers\.(\d+)(?:\.|$)")
_MIXED_DTYPES = {torch.float32, torch.bfloat16}
_ORIGINAL_PACK = bucketing.all_gather_merge_fn_to_trace_custom_ops


def _common_layer_index(group):
    layers = (_LANGUAGE_BLOCK.match(_get_module_fqn(n)) for n in group)
    ids = {m[1] if m else None for m in layers}
    return ids.pop() if len(ids) == 1 else None


def _pack_mixed_all_gather(inputs, group, world_size, dtype, out_dtypes, rank):
    # FP32 slices must start at four-byte offsets, including within odd ranks.
    order = sorted(range(len(inputs)), key=lambda i: -out_dtypes[i].itemsize)
    packed_inputs = [inputs[i] for i in order]
    packed_dtypes = [out_dtypes[i] for i in order]
    shard_bytes = sum(t.numel() * dt.itemsize for t, dt in zip(inputs, out_dtypes, strict=True))
    if shard_bytes % 4:
        packed_inputs.append(inputs[0].new_zeros((1,), dtype=torch.bfloat16))
        packed_dtypes.append(torch.bfloat16)
    packed_outputs = _ORIGINAL_PACK(packed_inputs, group, world_size, dtype, packed_dtypes, rank)
    return [packed_outputs[i] for i in sorted(range(len(order)), key=order.__getitem__)]


def _is_large_forward_gather(node):
    # Leave large parameters unbucketed to avoid a second full-size packing buffer.
    if not fsdp_passes.is_all_gather(node) or _is_backward_node(node):
        return False
    value = node.meta.get("val")
    static = isinstance(value, torch.Tensor) and all(isinstance(d, int) for d in value.shape)
    return static and value.nbytes >= _FORWARD_GATHER_LIMIT


class _MixedDtypeBucketer(fsdp_passes.FSDPParamOrderBucketer):
    def _group_collectives(self, nodes):
        groups, mixed = [], {}
        eligible = [node for node in nodes if not _is_large_forward_gather(node)]
        for group in super()._group_collectives(eligible):
            first = next(iter(group))
            layer = _common_layer_index(group) if bucketing.is_all_gather_into_tensor(first) else None
            if layer is None or first.meta["val"].dtype not in _MIXED_DTYPES:
                groups.append(group)
                continue
            key = layer, get_full_bucket_key(first, "custom_ops_multidtype")
            if key not in mixed:
                mixed[key] = group
                groups.append(group)
            else:
                mixed[key].update(group)
        return groups

    def _bucket_group(self, coll_nodes):
        if (
            not bucketing.is_all_gather_into_tensor(coll_nodes[0])
            or {node.meta["val"].dtype for node in coll_nodes} != _MIXED_DTYPES
            or _common_layer_index(coll_nodes) is None
        ):
            return super()._bucket_group(coll_nodes)
        with (
            patch.object(bucketing, "pick_bucket_dtype", lambda *args, **kwargs: torch.uint8),
            patch.object(bucketing, "all_gather_merge_fn_to_trace_custom_ops", _pack_mixed_all_gather),
        ):
            return super()._bucket_group(coll_nodes)


def with_mixed_dtype_all_gather(bucket_pass):
    @wraps(bucket_pass)
    def run(*args, **kwargs):
        with compile_lock, patch.object(fsdp_passes, "FSDPParamOrderBucketer", _MixedDtypeBucketer):
            return bucket_pass(*args, **kwargs)

    return run
