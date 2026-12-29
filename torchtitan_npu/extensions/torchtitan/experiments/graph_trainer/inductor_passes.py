# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NPU compilation policies scoped to the DeepSeek V4.1 Full Inductor regions."""

import logging
import operator
from functools import cache, wraps
from unittest.mock import patch

import torch
from torch._functorch import config as functorch_config
from torch._inductor import config as inductor_config
from torch._inductor import ir
from torch._inductor.graph import GraphLowering
from torch._inductor.scheduler import Scheduler
from torch._inductor.virtualized import V
from torchtitan.experiments.graph_trainer.common_utils import _get_module_fqn, set_graph_module_boxed_codegen
from torchtitan.experiments.graph_trainer.inductor_passes import full_inductor_compilation_pass
from torchtitan.experiments.graph_trainer.subgraph_regions import mark_invoke_subgraph

from .passes import compile_lock

_DISPATCH_OPS = {f"deepep.dispatch{suffix}.default" for suffix in ("", "_quantized", "_quantized_cached", "_backward")}


def _is_engram_origin(node):
    paths = (str(path) for path, *_ in (node.meta.get("nn_module_stack") or {}).values())
    return "engram" in _get_module_fqn(node).split(".") or any("engram" in path.split(".") for path in paths)


def _compile_model_region(module, example_inputs, *, inductor_configs, engram_options, backward=False):
    from torch_npu._inductor.ascendc import asc_ops
    from torch_npu._inductor.ascendc.asc_overrides import NPUOverrides
    from torch_npu._inductor.ascendc.npu import NpuWrapperCodeGen as Wrapper

    inductor_configs = {"emulate_precision_casts": True, **(inductor_configs or {})}
    to_dtype = NPUOverrides.to_dtype
    run_node, can_fuse = GraphLowering.run_node, Scheduler.can_fuse

    def cast(x, dtype, src_dtype=None, use_compute_types=True):
        # AscendC promotes low-precision casts to FP32 even for Inductor's
        # explicit rounding barriers. Round before widening for the next op.
        if not use_compute_types and dtype in (torch.bfloat16, torch.float16):
            return asc_ops.cast(asc_ops.cast(x, dst=dtype), dst=torch.float32)
        return to_dtype(x, dtype, src_dtype, use_compute_types)

    def run_engram_node(lowering, node):
        if node.op != "call_function" or not _is_engram_origin(node):
            return run_node(lowering, node)
        with inductor_config.patch(engram_options):
            result = run_node(lowering, node)
            if (
                isinstance(result, ir.TensorBox)
                and isinstance(result.data, ir.StorageBox)
                and isinstance(result.data.data, (ir.Pointwise, ir.Reduction))
            ):
                result.realize()
            return result

    @cache
    def is_engram(leaf):
        return any(_is_engram_origin(n) for n in getattr(leaf.node, "origins", ()))

    def scoped_can_fuse(scheduler, first, second, *args, **kwargs):
        if getattr(first.get_device(), "type", None) == "npu":
            left, right = first.get_nodes(), second.get_nodes()
            if len(left) + len(right) > engram_options["max_fusion_size"] and any(map(is_engram, (*left, *right))):
                return False
        return can_fuse(scheduler, first, second, *args, **kwargs)

    with (
        patch.object(NPUOverrides, "to_dtype", staticmethod(cast)),
        patch.object(GraphLowering, "run_node", run_engram_node),
        patch.object(Scheduler, "can_fuse", scoped_can_fuse),
        patch.object(Wrapper, "codegen_multi_output", _with_dispatch_tuple_release(Wrapper.codegen_multi_output)),
    ):
        if backward:
            return _compile_backward(module, example_inputs, inductor_configs)
        return full_inductor_compilation_pass(
            module, example_inputs, boxed_codegen=False, inductor_configs=inductor_configs
        )


def _with_dispatch_tuple_release(codegen):
    """Drop the DeepEP tuple once all surviving projections own their outputs."""
    extracted = {}

    @wraps(codegen)
    def emit(wrapper, node):
        codegen(wrapper, node)
        source = node.inputs[0]
        if str(getattr(source, "op_overload", None)) not in _DISPATCH_OPS:
            return
        name = source.get_name()
        seen = extracted.setdefault((wrapper, name), set())
        seen.add(node.get_name())
        live = {output.get_name() for output in source.outputs if output is not None} - V.graph.removed_buffers
        if live <= seen and name not in wrapper.freed:
            wrapper.writeline(wrapper.make_free_by_names([name]))
            wrapper.freed.add(name)

    return emit


def _compile_backward(module, inputs, configs):
    # Give Inductor ownership of one fresh list. Positional arguments would
    # keep all saved activations alive until the end of backward.
    graph = module.graph
    placeholders = list(graph.find_nodes(op="placeholder"))
    with graph.inserting_before(placeholders[0]):
        args = graph.placeholder("args")
        args.meta.update(val=inputs, steal_arg=True)
    for i, node in enumerate(placeholders):
        node.op, node.target, node.args = "call_function", operator.getitem, (args, i)
    module.recompile()
    with (
        inductor_config.patch({"reorder_for_peak_memory": True, **configs}),
        functorch_config.patch(remat_using_tags_for_fwd_loss_bwd_graph=False),
    ):
        artifact = torch._inductor.standalone_compile(
            module, [inputs], dynamic_shapes="from_graph", donate_graph_module=True
        )
    logging.getLogger(__name__).info("Chunk loss compiled with one backward region, %d inputs", len(inputs))

    def run_backward(args):
        return artifact(args)

    return run_backward


def _model_regions(graph):
    nodes = [n for n in graph.nodes if n.op not in {"placeholder", "get_attr", "output"}]
    scopes = [_get_module_fqn(n).split(".", 1)[0] for n in nodes]
    losses = [i for i, scope in enumerate(scopes) if scope == "loss"]
    if not losses:
        raise ValueError("Could not locate the chunk-loss interval")
    start, stop = losses[0], losses[-1] + 1
    if "layers" in scopes[start:stop]:
        raise ValueError("Multiple chunk-loss intervals separated by model work")
    # Only adjacent lm_head ops belong with loss, not hoisted gathers or deferred reductions.
    while start and scopes[start - 1] == "lm_head":
        start -= 1
    while stop < len(nodes) and scopes[stop] == "lm_head":
        stop += 1
    if not start or stop == len(nodes):
        raise ValueError("Expected model work on both sides of chunk loss")
    return nodes[:start], nodes[stop:]


@wraps(full_inductor_compilation_pass)
def compile_full_inductor(gm, example_inputs, *, engram_options, boxed_codegen=False, inductor_configs=None):
    graph = gm.graph
    for node, value in zip(graph.find_nodes(op="placeholder"), example_inputs, strict=True):
        node.meta["val"] = value
    # Outline only the model. Chunk loss stays in the parent in its original FX order.
    forward, backward = _model_regions(graph)
    for name, nodes in (("model_forward", forward), ("model_backward", backward)):
        call = mark_invoke_subgraph(graph, nodes, region_name_prefix=name)
        attr, target, *args = call.args
        if not isinstance(target, str):
            raise ValueError(f"Expected a named subgraph for {name}")
        child = gm.get_submodule(target)
        inputs = [n.meta["val"] for n in child.graph.find_nodes(op="placeholder")]
        with compile_lock:
            compiled = _compile_model_region(
                child,
                inputs,
                inductor_configs=inductor_configs,
                engram_options=engram_options,
                backward=nodes is backward,
            )
        if nodes is backward:
            with graph.inserting_before(call):
                owned = graph.call_function(list, (tuple(args),))
            call.target, call.args = compiled, (owned,)
            delattr(gm, target)
        else:
            setattr(gm, target, compiled)
            call.op, call.target, call.args = "call_module", target, tuple(args)
        graph.erase_node(attr)
    graph.lint()
    gm.recompile()
    return set_graph_module_boxed_codegen(gm, boxed=boxed_codegen)
