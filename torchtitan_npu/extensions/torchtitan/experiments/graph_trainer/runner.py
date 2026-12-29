# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Isolate lazy compilation from the SPMD step that owns gradient outputs."""

from collections import defaultdict

import torch
from torch.distributed.tensor import DTensor
from torchtitan.experiments.graph_trainer.common_utils import accumulate_param_grads_


def _local_tensor(tensor):
    return tensor._local_tensor if isinstance(tensor, DTensor) else tensor


def _can_batch_copy(param, grad):
    if param.grad is not None or grad.requires_grad or grad.device.type != "npu":
        return False
    attrs = ("device", "dtype", "shape", "device_mesh", "placements")
    if any(getattr(grad, key, None) != getattr(param, key, None) for key in attrs):
        return False
    local = _local_tensor(grad)
    regular = local.layout == torch.strided and not local.is_conj() and not local.is_neg()
    return regular and local.shape == _local_tensor(param).shape


def _accumulate_single_microbatch_grads(stage, graphs, grads):
    """GA1 has unit scale. Keep independent optimizer storage even for bucket views."""
    pending, size = defaultdict(list), 0

    def flush():
        nonlocal size
        for pairs in pending.values():
            destinations, sources = zip(*pairs, strict=True)
            torch._foreach_copy_(destinations, sources)
        pending.clear()
        size = 0

    grads = graphs.param_grads_for_accumulation(grads)
    for param, grad in zip(stage.state.trainable_params, grads, strict=True):
        if grad is None:
            continue
        if not _can_batch_copy(param, grad):
            flush()
            accumulate_param_grads_([param], [grad], clone_grads_to_initialize_param_grad=True)
            continue
        local = _local_tensor(grad)
        param.grad = torch.empty_like(param, requires_grad=False)
        # Empty FSDP shards keep a grad but cannot enter the NPU foreach kernel.
        if local.numel() == 0:
            continue
        pending[local.device, local.dtype].append((_local_tensor(param.grad), local))
        size += local.numel() * local.element_size()
        if size >= 256 * 1024**2:
            flush()
    flush()


def configure_v41_graph_runtime(runtime, model, *, quantized: bool, full_inductor: bool) -> None:
    """Bind shared W13 before lazy graph capture in both compilation modes."""
    if quantized:
        from torchtitan_npu.extensions.adaptor.torchao.components.deepseek_v4_1 import bind_block_mx_shared_w13

        bind_block_mx_shared_w13(model)

    if not full_inductor:
        return
    if not runtime.is_spmd or runtime.num_microbatches != 1:
        raise ValueError("Full Inductor requires a single-microbatch SPMD runtime")
    handlers = runtime.schedule._comp_type_to_function_map
    actions = [key for key, handler in handlers.items() if handler == runtime._handle_forward_backward]
    if not actions:
        raise RuntimeError("Missing GraphRuntime forward/backward handler")

    def run(action, ctx):
        # Compile before entering the frame that will own param_grads.
        runtime.ensure_ready(ctx)
        return runtime._handle_forward_backward(action, ctx)

    for key in actions:
        handlers[key] = run
    runtime._accumulate_direct_stage_backward_grads = _accumulate_single_microbatch_grads
