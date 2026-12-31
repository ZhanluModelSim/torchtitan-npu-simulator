# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native DeepSeek V4 model/loss/optimizer capture with explicit correctness gates."""

import json
import logging
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
from typing import Literal

import torch

from torchtitan_simulator.capture.fsdp_residency import install_fsdp_residency_hooks
from torchtitan_simulator.capture.op_mapping import communication_primitive
from torchtitan_simulator.compat.checkpoint import logical_named_parameters
from torchtitan_simulator.compat.distributed import logical_world
from torchtitan_simulator.compat.routing import install_balanced_dispatch
from torchtitan_simulator.config import build_meta_model, prepare_capture_config
from torchtitan_simulator.host_timing import HostTimings
from torchtitan_simulator.meta_env import compute_block
from torchtitan_simulator.metadata import to_meta_metadata
from torchtitan_simulator.runtime import meta_runtime
from torchtitan_simulator.step import run_simulation_step
from torchtitan_simulator.warmup import warmup_training_iteration


def _uses_sparse_gradient(parameter) -> bool:
    return bool(getattr(parameter, "_engram_host_offload", False) or getattr(parameter, "_engram_device_sparse", False))


def _has_pending_host_gradient(table):
    from torchtitan_npu.extensions.torchtitan.components.optimizer.optimizer import _table_has_pending_grad

    return _table_has_pending_grad(table)


def _gradient_manifest(model, inactive_parameters=()):
    manifest = {}
    exemptions = []
    missing = []
    host_tables = {
        id(module.weight): module
        for module in model.modules()
        if getattr(module, "uses_host_offload", False) and getattr(module, "weight", None) is not None
    }
    for name, parameter in logical_named_parameters(model):
        if not parameter.requires_grad:
            continue
        if _uses_sparse_gradient(parameter):
            # On both host and device, table gradients reach SparseAdam through
            # the pending sparse-grad path, never as a dense parameter grad.
            # The exemption is only valid with captured sparse work behind
            # it (PR #19 review): every table must hold a pending sparse
            # gradient once its backward has run.
            table = host_tables.get(id(parameter))
            if table is None:
                raise RuntimeError(f"Host-offload parameter {name} has no owning Engram table module")
            if not _has_pending_host_gradient(table):
                raise RuntimeError(
                    f"Host-offload table {name} produced no pending sparse gradient; the dense "
                    "gradient-contract exemption requires captured sparse work"
                )
            # Master's cross-EP-topology checkpoint scheme (!1092) keeps the
            # optimizer on stable canonical FQNs: EP shard identity lives in
            # CheckpointableTensor metadata, not in the parameter name.
            exemptions.append(name)
            continue
        gradient = parameter.grad
        if gradient is None:
            if name not in inactive_parameters:
                missing.append(name)
            continue
        if gradient.shape != parameter.shape or gradient.dtype != parameter.dtype:
            raise RuntimeError(f"Gradient metadata differs from parameter {name}")
        if getattr(gradient, "placements", ()) != getattr(parameter, "placements", ()):
            raise RuntimeError(f"Gradient placement differs from parameter {name}")
        gradient_mesh = getattr(gradient, "device_mesh", None)
        parameter_mesh = getattr(parameter, "device_mesh", None)
        # Native reductions can return equivalent mesh views. Validate
        # topology and actual process groups, rather than Python identity.
        if gradient_mesh is not parameter_mesh and (
            gradient_mesh != parameter_mesh
            or gradient_mesh is None
            or parameter_mesh is None
            or gradient_mesh.mesh_dim_names != parameter_mesh.mesh_dim_names
            or any(
                gradient_mesh.get_group(axis) is not parameter_mesh.get_group(axis)
                for axis in range(parameter_mesh.ndim)
            )
        ):
            raise RuntimeError(f"Gradient mesh topology/groups differ from parameter {name}")
        local = getattr(gradient, "_local_tensor", gradient)
        parameter_local = getattr(parameter, "_local_tensor", parameter)
        if local.shape != parameter_local.shape:
            raise RuntimeError(f"Local gradient shape differs from parameter {name}")
        manifest[name] = {
            "shape": tuple(gradient.shape),
            "local_shape": tuple(local.shape),
            "dtype": str(gradient.dtype),
            "placements": str(getattr(gradient, "placements", ())),
        }
    if missing:
        raise RuntimeError(f"Expected parameter gradients are missing: {missing}")
    return manifest, exemptions


def _buffer_signature(model):
    signature = {}
    for name, value in model.named_buffers():
        tensor = getattr(value, "_local_tensor", value)
        storage = tensor.untyped_storage()
        signature[name] = (tuple(tensor.shape), tensor.dtype, tensor.device, int(storage._cdata), storage.nbytes())
    return signature


def _sparse_optimizer_validation(optimizers, model):
    """Evidence that every exempted host table executed its sparse update.

    The dense gradient contract exempts the host-offload tables only because
    their work lives in the pending-sparse-grad / SparseAdam path; after the
    captured optimizer step each table must have consumed its pending
    gradient and hold actual SparseAdam state (PR #19 review). Names come
    from the same logical enumeration as the gradient manifest, so the
    evidence set reconciles with the exemptions under any wrapper tree
    (activation checkpointing included).
    """
    owners = getattr(optimizers, "optimizers", None) or (optimizers,)
    state_keys_by_param: dict[int, list[str]] = {}
    for owner in owners:
        state = getattr(owner, "state", None)
        if not state:
            continue
        for parameter, parameter_state in state.items():
            state_keys_by_param[id(parameter)] = sorted(parameter_state)
    host_tables = {
        id(module.weight): module
        for module in model.modules()
        if getattr(module, "uses_host_offload", False) and getattr(module, "weight", None) is not None
    }
    validation = {}
    for name, parameter in logical_named_parameters(model):
        if not _uses_sparse_gradient(parameter):
            continue
        table = host_tables.get(id(parameter))
        record = {
            "state_keys": state_keys_by_param.get(id(parameter), []),
            "pending_consumed": table is not None and not _has_pending_host_gradient(table),
        }
        if not record["state_keys"]:
            raise RuntimeError(
                f"Host-offload table {name} reached no SparseAdam state; the sparse update did not execute"
            )
        if not record["pending_consumed"]:
            raise RuntimeError(
                f"Host-offload table {name} did not consume its pending sparse gradient in the optimizer step"
            )
        # Stable canonical FQN, matching the SparseAdam group naming (master's
        # cross-EP-topology checkpoint scheme keeps shard identity in tensor
        # metadata), so the evidence set reconciles against the dense gradient
        # exemptions at any EP degree.
        validation[name] = record
    return validation


def simulate(simulation):
    """Capture a workload and report host diagnostics independently of simulated time."""
    timings = HostTimings()
    status: Literal["completed", "failed"] = "failed"
    try:
        from torchtitan_simulator.capture.sac_trace import SacTrace, active_trace
        from torchtitan_simulator.selective_offload import strict_actions

        policy = simulation.activation_policy or {}
        if not isinstance(policy, dict):
            raise ValueError("Expected an activation policy object")
        trace = SacTrace() if policy.get("profile") or policy.get("strict") else None
        token = active_trace.set(trace)
        try:
            with timings.measure("total"):
                workload = _simulate(simulation, timings)
            if trace is not None:
                annotations = workload.iteration.schedule.annotations
                rules = strict_actions(policy)
                annotations["sac_execution"] = trace.finish(annotations["memory_plan"], set(rules) if rules else None)
        finally:
            active_trace.reset(token)
            if simulation.memory_offload_params:
                from torchtitan_simulator.compat.distributed import reset_param_offload_registry

                reset_param_offload_registry()
        status = "completed"
        workload.iteration.schedule.annotations["host_timings"] = timings.summary(status)
        return workload
    finally:
        logging.getLogger(__name__).info(
            "Simulation host timings: %s", json.dumps(timings.summary(status), sort_keys=True)
        )


@contextmanager
def _isolated_aux_loss_state():
    """Scope framework-wide auxiliary-loss registers to one simulation."""
    from torchtitan_npu.patches.torchtitan.models.common.aux_loss import AuxLoss

    previous_state = (AuxLoss._step_denominator, AuxLoss._group_counts, AuxLoss.group_acc)
    AuxLoss._step_denominator = None
    AuxLoss._group_counts = defaultdict(int)
    AuxLoss.group_acc = {}
    try:
        yield AuxLoss
    finally:
        AuxLoss._step_denominator, AuxLoss._group_counts, AuxLoss.group_acc = previous_state


@contextmanager
def _isolated_optimizer_step():
    """Prevent PyTorch's class-level step wrapper from nesting across sessions."""
    from torchtitan.components.optimizer import OptimizersContainer

    original = OptimizersContainer.step
    if getattr(original, "hooked", False):
        OptimizersContainer.step = original.__wrapped__
    try:
        yield
    finally:
        OptimizersContainer.step = original


def _simulate(simulation, timings: HostTimings):
    with timings.measure("configuration"):
        prepared = prepare_capture_config(simulation)
    simulation = prepared.simulation
    config = prepared.trainer
    with meta_runtime() as runtime:
        runtime.configure_model(prepared)
        with (
            logical_world(prepared, runtime, rank=simulation.logical_rank) as dims,
            _isolated_aux_loss_state() as aux_loss,
            _isolated_optimizer_step(),
        ):
            with timings.measure("model_build"):
                model = build_meta_model(prepared)
            quantized_parameters = []
            if simulation.enable_quantized_training:
                from torchao_npu.wrapper_tensors.mx_wrapper_tensor import MXTrainingWeightWrapperTensor

                quantized_parameters = [
                    name
                    for name, parameter in logical_named_parameters(model)
                    if isinstance(parameter, MXTrainingWeightWrapperTensor)
                ]
                if not quantized_parameters:
                    raise RuntimeError("Native all_mxfp8 recipe selected no MX training weights")
            original_shapes = {name: tuple(parameter.shape) for name, parameter in logical_named_parameters(model)}
            from torchtitan_simulator.compat.meta_initialization import meta_initialization

            bind_cp_permutation = None
            if config.model_spec.name in {"deepseek_v4", "deepseek_v4_1"} and dims.get_optional_mesh("cp") is not None:
                from torchtitan_simulator.compat.cp_exchange import observe_deepseek_v4_cp_exchange

                bind_cp_permutation = observe_deepseek_v4_cp_exchange(runtime.patches)

            teacher = None
            teacher_shapes = {}
            if getattr(config.loss, "distill", False):
                # The reference distillation runs a frozen teacher VLA per step
                # (backbone forward only: embed_prefix + layers + finish with
                # logits) and distills logits KL + hidden MSE. The teacher is
                # a meta model of the same capture config (widths equal, so the
                # Distiller projection is Identity; the reference loads the
                # real teacher size from a checkpoint the file does not carry).
                # Production distillation shards the teacher in-loop with the
                # same FSDP2+EP recipe as the student: the teacher is a second
                # independent FSDP tree (same one-process two-tree shape as
                # qwen3_vl's vision tower + decoder), so its forward all-
                # gathers and EP all-to-alls are captured natively. Frozen +
                # no_grad keeps it out of backward and the optimizer.
                with timings.measure("teacher_build"):
                    teacher = build_meta_model(prepared)
                    teacher.eval()
                    teacher.requires_grad_(False)
                    teacher_shapes = {
                        name: tuple(parameter.shape) for name, parameter in logical_named_parameters(teacher)
                    }
                with timings.measure("teacher_parallelize"), meta_initialization():
                    # No AC and no compile on the frozen tree; the dense FSDP2
                    # and EP wiring match the student exactly.
                    teacher = config.model_spec.parallelize_fn(
                        teacher,
                        parallel_dims=dims,
                        training=config.training,
                        parallelism=config.parallelism,
                        compile_config=replace(config.compile, enable=False),
                        ac_config=None,
                        dump_folder=config.dump_folder,
                    )
                # FSDP2 unshard rides the ROOT module's __call__ pre-hook; the
                # root unit owns the vision stem, so the teacher entry must be
                # a module call. Bind the instance forward to the backbone
                # path (the loss-side contract) instead of bypassing __call__
                # via backbone_forward, which would leave the root-sharded
                # vision conv weight a DTensor inside aten.convolution.
                teacher.forward = teacher.backbone_forward

            if simulation.memory_offload_params:
                from torchtitan_simulator.compat.distributed import (
                    apply_param_offload_scope,
                    install_param_offload_registry,
                    reset_param_offload_registry,
                )

                runtime.capabilities.update(install_param_offload_registry(runtime.patches))
                reset_param_offload_registry()
            with timings.measure("parallelize"), meta_initialization():
                model = config.model_spec.parallelize_fn(
                    model,
                    parallel_dims=dims,
                    training=config.training,
                    parallelism=config.parallelism,
                    compile_config=config.compile,
                    ac_config=config.activation_checkpoint,
                    dump_folder=config.dump_folder,
                )
            if simulation.enable_fsdp_allgather_fp8:
                from torchtitan_simulator.compat.fsdp_fp8_comm import install_fsdp_fp8_comm

                fp8_fsdp_modules = install_fsdp_fp8_comm(model)
                runtime.capabilities["fsdp_fp8_comm_modules"] = fp8_fsdp_modules
            if simulation.memory_offload_params:
                from torchtitan_simulator.compat.distributed import apply_param_offload_scope

                runtime.capabilities.update(
                    apply_param_offload_scope(simulation.memory_offload_params_scope, simulation.stream_policy)
                )
            parameter_layouts = {}
            for name, parameter in logical_named_parameters(model):
                local = getattr(parameter, "_local_tensor", parameter)
                mesh = getattr(parameter, "device_mesh", None)
                parameter_layouts[name] = {
                    "original_shape": original_shapes[name],
                    "local_shape": tuple(local.shape),
                    "dtype": str(parameter.dtype),
                    "device": local.device.type,
                    "storage_bytes": local.numel() * local.element_size(),
                    "mesh_dim_names": tuple(mesh.mesh_dim_names) if mesh is not None else (),
                    "mesh_shape": tuple(mesh.shape) if mesh is not None else (),
                    "placements": str(getattr(parameter, "placements", ())),
                    # Host-resident parameters (Engram CPU tables) report their
                    # own budget; device-byte reconciliation excludes them.
                    "residency": "host" if getattr(parameter, "_engram_host_offload", False) else "device",
                }
            runtime.capabilities.update(
                install_balanced_dispatch(
                    runtime.patches,
                    model,
                    uniform_geometry_source="simulator_uniform_synthetic_spmd_v1",
                )
            )
            from torchtitan_simulator.compat.routing import install_head_parallel_facts

            runtime.capabilities.update(install_head_parallel_facts(runtime.patches, model))
            prepare_model_inputs = getattr(model, "prepare_simulation_inputs", None)
            if prepare_model_inputs is None:
                loss_fn = config.loss.build(compile_config=config.compile)
                from torchtitan.components.loss import ChunkedLossWrapper

                chunked_head = isinstance(loss_fn, ChunkedLossWrapper)
                # Upstream chunked wrappers and our model-family losses (e.g.
                # sys2mot, whose forward drops "hidden" unless _skip_lm_head) both
                # require the wired head. MotVLA owns its scalar objective in
                # prepare_simulation_inputs and does not build a BaseLoss.
                if chunked_head or hasattr(loss_fn, "set_lm_head"):
                    loss_fn.set_lm_head(model.lm_head)
                    model._skip_lm_head = True
            else:
                loss_fn = None
                chunked_head = False
            if teacher is not None:
                loss_fn.set_teacher(teacher)
                model._distill_capture = True
            from torchtitan_npu.extensions.torchtitan.distributed.flex_shard.planning import collect_planning_timings

            with collect_planning_timings() as planning_timings:
                try:
                    with timings.measure("optimizer_build"):
                        optimizers = config.optimizer.build(model_parts=[model])
                        if config.model_spec.post_optimizer_build_fn is not None:
                            config.model_spec.post_optimizer_build_fn(optimizers, [model], dims)
                finally:
                    for name, measurement in planning_timings.items():
                        timings.add(
                            f"optimizer_planning.{name}",
                            measurement.wall_seconds,
                            calls=measurement.calls,
                        )
            if simulation.stream_policy:
                from torchtitan_simulator.capture.stream_groups import partition_adamw

                partition_adamw(optimizers.step, simulation.stream_policy["parts"])
            scheduler = config.lr_scheduler.build(optimizers=optimizers, training_steps=config.training.steps)

            seq_len = simulation.seq_len
            batch_size = prepared.batch.local_batch_size
            batch_degree = prepared.batch.data_parallel_degree
            gradient_accumulation = prepared.batch.gradient_accumulation
            source = torch.arange(batch_size * (seq_len + 1)).reshape(batch_size, seq_len + 1)
            source %= config.model_spec.model.vocab_size
            tokens, labels = source[:, :-1].contiguous(), source[:, 1:].contiguous()
            family = config.model_spec.name
            cp_mesh = dims.get_optional_mesh("cp")
            closed_document = family == "omni100t" and config.loss.closed_document
            if prepare_model_inputs is not None:
                inputs, labels, valid_tokens = prepare_model_inputs(tokens, labels)
            else:
                if closed_document:
                    from torchtitan_simulator.compat.omni100t import document_labels

                    labels = document_labels(tokens)
                valid_tokens = int((labels != -100).sum().item())
                positions = torch.arange(seq_len).expand(batch_size, -1).contiguous()
                if family in {"deepseek_v3_2", "deepseek_v4", "deepseek_v4_1", "glm5_2"} or (
                    family == "qwen3" and cp_mesh is not None
                ):
                    # The native backend builds metadata from concrete positions.
                    # Capture uses plain Meta tensors after host preprocessing.
                    host_parallelism = (
                        config.parallelism
                        if family == "qwen3"
                        else replace(config.parallelism, spmd_backend="partial_dtensor")
                    )
                    tokens, labels, kwargs = model.preprocess_inputs(
                        {"input": tokens, "positions": positions},
                        labels,
                        parallel_dims=dims,
                        device=tokens.device,
                        parallelism=host_parallelism,
                    )
                    if cp_mesh is not None and family in {"deepseek_v4", "deepseek_v4_1"}:
                        permutation = getattr(model, "_cp_permutation", None)
                        if permutation is None:
                            raise RuntimeError("Native CP preprocessing did not retain its token permutation")
                        assert bind_cp_permutation is not None
                        bind_cp_permutation(permutation)
                else:
                    if cp_mesh is not None:
                        from torch.distributed.device_mesh import DeviceMesh

                        cp_mesh = DeviceMesh.from_group(
                            cp_mesh.get_group(), "cpu", mesh=cp_mesh.mesh, mesh_dim_names=cp_mesh.mesh_dim_names
                        )
                    tokens, labels, kwargs = model.build_attention_masks(
                        tokens,
                        labels,
                        {"positions": positions},
                        cp_mesh=cp_mesh,
                        load_balancer_type=config.parallelism.context_parallel_load_balancer,
                    )
                inputs = {"tokens": tokens.to("meta"), **to_meta_metadata(kwargs)}
                labels = labels.to("meta")
            # Offline distillation consumes the teacher's precomputed outputs as
            # explicit loss inputs. The runner supplies deterministic stand-ins
            # shaped to the student side; building them HERE keeps the
            # synthesis outside the captured graph, so the step matches a real
            # offline training step (KD/hidden math on loaded tensors only).
            # Full contiguous Meta storages -- NOT stride-0 expand views: the
            # step registers these as initial-memory inputs, and a stride-0
            # view's underlying storage would misreport the loaded input bytes.
            teacher_loss_inputs: dict[str, torch.Tensor] = {}
            if getattr(config.loss, "distill_offline", False):
                teacher_loss_inputs["teacher_logits"] = torch.zeros(
                    (batch_size, seq_len, config.model_spec.model.vocab_size), dtype=torch.float32, device="meta"
                )
                teacher_loss_inputs["teacher_hidden"] = torch.zeros(
                    (batch_size, seq_len, config.model_spec.model.dim), dtype=torch.float32, device="meta"
                )
            declare_inactive = getattr(model, "inactive_gradient_parameters", None)
            inactive_parameters = declare_inactive(seq_len) if declare_inactive is not None else ()
            gradient_manifest = {}
            dense_gradient_exemptions = set()
            from torchtitan.distributed.utils import clip_grad_norm_, get_spmd_context

            train_context = get_spmd_context(parallel_dims=dims, spmd_typechecking=config.debug.spmd_typechecking)

            execution = "warmup"

            def forward_backward(*, input_dict, labels, global_valid_tokens):
                with train_context():
                    with timings.measure(f"{execution}.forward"), compute_block("F"):
                        if family == "qwen3_5" and cp_mesh is not None:
                            # Native CP's forward pre-hook reads the positional
                            # token row, matching Trainer's model(tokens, ...) call.
                            predictions = model(
                                input_dict["tokens"],
                                **{key: value for key, value in input_dict.items() if key != "tokens"},
                            )
                        else:
                            predictions = model(**input_dict)
                        if prepare_model_inputs is None:
                            loss, _ = loss_fn(
                                predictions,
                                labels,
                                global_valid_tokens,
                                positions=input_dict["positions"],
                                **teacher_loss_inputs,
                            )
                        else:
                            loss = predictions
                    with timings.measure(f"{execution}.backward"), compute_block("B"):
                        loss.backward()
                manifest, exemptions = _gradient_manifest(model, inactive_parameters)
                gradient_manifest.update(manifest)
                dense_gradient_exemptions.update(exemptions)
                return loss

            def clip_gradients():
                # Route through the native mixed container exactly like the
                # production trainer, so host sparse gradients join the
                # global clip norm instead of bypassing it (PR #19 review).
                from torchtitan_npu.extensions.torchtitan.components.optimizer.optimizer import (
                    HostSparseOptimizersContainer,
                )

                if isinstance(optimizers, HostSparseOptimizersContainer):
                    return optimizers.clip_grad_norm(
                        model.parameters(),
                        config.training.max_norm,
                        foreach=False,
                        pp_mesh=None,
                        ep_enabled=dims.ep_enabled,
                    )
                return clip_grad_norm_(
                    model.parameters(),
                    config.training.max_norm,
                    foreach=False,
                    pp_mesh=None,
                    ep_enabled=dims.ep_enabled,
                )

            num_global_valid_tokens = valid_tokens * batch_degree * gradient_accumulation
            if num_global_valid_tokens <= 0:
                raise ValueError("A simulation step requires at least one valid target token")
            token_count: torch.Tensor | None = None
            global_valid_tokens: float | torch.Tensor = float(num_global_valid_tokens)
            if aux_loss._group_counts:
                # Synthetic DP ranks and microbatches have identical label geometry.
                # The native trainer uses an on-device integer token count.
                token_count = torch.scalar_tensor(num_global_valid_tokens, dtype=torch.int64, device=labels.device)
                global_valid_tokens = token_count

            def warmup_microbatch():
                forward_backward(input_dict=inputs, labels=labels, global_valid_tokens=global_valid_tokens)

            logging.getLogger(__name__).info("Warming training state with %d microbatches", gradient_accumulation)
            if token_count is not None:
                aux_loss.set_step_denominator(token_count)
            from torchtitan_simulator.capture.sac_trace import sac_warmup_scope

            with timings.measure("warmup"), sac_warmup_scope():
                warmup_training_iteration(
                    gradient_accumulation=gradient_accumulation,
                    forward_backward=warmup_microbatch,
                    clip_gradients=clip_gradients,
                    optimizer_step=optimizers.step,
                    zero_grad=optimizers.zero_grad,
                )
            gradient_manifest.clear()
            if teacher is not None:
                # The frozen teacher tree carries its own sharded parameters
                # (persistent storage, no optimizer states). Collect them
                # AFTER warmup so the recorded sizes match the steady state
                # the memory estimator snapshots: FSDP2 never runs a backward
                # for the teacher, so the root and the never-resharded
                # [norm, lm_head] unit stay unsharded on device across steps
                # while the remaining units reshard after every forward.
                for name, parameter in logical_named_parameters(teacher):
                    local = getattr(parameter, "_local_tensor", parameter)
                    mesh = getattr(parameter, "device_mesh", None)
                    parameter_layouts[f"teacher.{name}"] = {
                        "original_shape": teacher_shapes[name],
                        "local_shape": tuple(local.shape),
                        "dtype": str(parameter.dtype),
                        "storage_bytes": local.numel() * local.element_size(),
                        "mesh_dim_names": tuple(mesh.mesh_dim_names) if mesh is not None else (),
                        "mesh_shape": tuple(mesh.shape) if mesh is not None else (),
                        "placements": str(getattr(parameter, "placements", ())),
                    }
            # Install observers only after native lazy state has been initialized.
            # torch_npu may install its final FSDP layer on first fully_shard.
            install_fsdp_residency_hooks(runtime.patches, model)
            buffers_before = _buffer_signature(model)
            execution = "capture"
            if token_count is not None:
                aux_loss.set_step_denominator(token_count)
            aux_denominator = aux_loss._step_denominator
            with timings.measure("capture_step"):
                workload = run_simulation_step(
                    model_parts=[model, teacher] if teacher is not None else [model],
                    parallel_dims=dims,
                    forward_backward_step=forward_backward,
                    input_dict=inputs,
                    labels=labels,
                    extra_loss_inputs=teacher_loss_inputs or None,
                    extra_initial_tensors=[aux_denominator] if aux_denominator is not None else None,
                    optimizer_step=optimizers.step,
                    optimizer_zero_grad=optimizers.zero_grad,
                    lr_scheduler_step=scheduler.step,
                    clip_grad_norm=clip_gradients,
                    local_batch_size=batch_size,
                    seq_len=seq_len,
                    global_valid_tokens=global_valid_tokens,
                    gradient_accumulation=gradient_accumulation,
                    memory_parameter_storage_dtype=simulation.memory_parameter_storage_dtype,
                    memory_device_type="meta",
                    memory_offload_ac_saved_tensors=simulation.memory_offload_ac_saved_tensors,
                    activation_policy=simulation.activation_policy,
                    print_memory_summary=False,
                    scoped_backward_phases=True,
                    rank=simulation.logical_rank,
                    capture_process_rank=0,
                )
            for name, wall_seconds in workload.iteration.schedule.annotations["capture_timings"].items():
                timings.add(f"capture_step.{name}", wall_seconds)
            # The captured sparse work is part of the F/B/O contract: record
            # the host tables' SparseAdam evidence for downstream validation.
            workload.iteration.schedule.annotations["sparse_optimizer_validation"] = _sparse_optimizer_validation(
                optimizers, model
            )
            if _buffer_signature(model) != buffers_before:
                raise RuntimeError(
                    "Registered buffers changed storage/layout during capture; explicit residency modeling required"
                )
            annotations = workload.iteration.schedule.annotations
            annotations["capture"].update(
                mode="post_warmup",
                warmup_iterations=1,
                warmup_microbatches=gradient_accumulation,
                warmup_scheduler_advanced=False,
            )
            if simulation.selective_ac_save_ops and {"comm", "full"} & set(simulation.selective_ac_save_ops):
                memory = annotations["memory_plan"]
                cached_storages = {
                    slot.storage_key for slot in memory.autograd_saved_tensors if slot.source == "selective_cache"
                }
                matched = any(
                    communication_primitive(event.raw_op_type) is not None
                    and any(ref.storage_key in cached_storages for ref in event.outputs)
                    for event in memory.raw_events
                )
                if not matched:
                    message = (
                        "Native comm SAC save-set matched no dispatcher-visible collective outputs; "
                        "unmatched operations retain the native checkpoint policy."
                    )
                    logging.getLogger(__name__).warning(message)
                    prepared.adaptations.append(message)
            annotations["batch_configuration"] = {
                **prepared.batch_configuration,
                "captured_microbatches": 1,
                "global_valid_tokens": num_global_valid_tokens,
                "memory_scope": (
                    "post-warmup single microbatch and optimizer update; static storage budget, not GA replay"
                ),
            }
            annotations["capture_coordinates"] = {
                "logical_rank": simulation.logical_rank,
                "logical_world_size": simulation.world_size,
                "capture_workers": 1,
                "capture_process_rank": 0,
                "target_device_type": simulation.target_npu_device_type,
                "pipeline_stage": 0,
                "compute_device": "meta",
                "metadata_planning_device": "cpu",
            }
            annotations["parameter_layouts"] = parameter_layouts
            from torchtitan_simulator.capture.optimizer import (
                optimizer_group_state_bytes,
                optimizer_parameter_manifest,
            )

            manifest = optimizer_parameter_manifest(optimizers.step)
            for group, state_bytes in zip(manifest, optimizer_group_state_bytes(optimizers.step), strict=True):
                group["state_bytes"] = state_bytes
            annotations["optimizer_parameter_groups"] = manifest
            if simulation.stream_policy:
                from torchtitan_simulator.capture.stream_groups import selected_states, storage_id

                selected_keys = selected_states(
                    optimizers.step, simulation.stream_policy["optimizer"], manifest, annotations["memory_plan"]
                )
                grad_keys = {
                    name: storage_id(param.grad) for name, param in model.named_parameters() if param.grad is not None
                }

                annotations["stream_policy"] = simulation.stream_policy
                from torchtitan_simulator.capture.stream_groups import inventory

                groups = inventory(annotations.get("param_offload_facts", ()))
                for purpose, entries in groups.items():
                    ids = simulation.stream_policy[purpose]
                    if ids != "all" and set(ids) != set(entries):
                        raise ValueError(f"{purpose} group execution differs from policy")
                annotations["host_inventory"] = {
                    name: sum(sum(g.values()) for g in entries.values()) for name, entries in groups.items()
                }
                annotations["host_inventory"]["optimizer"] = sum(
                    g["state_bytes"]
                    for i, g in enumerate(manifest)
                    if simulation.stream_policy["optimizer"] == "all" or i in simulation.stream_policy["optimizer"]
                )
            from dataclasses import asdict

            annotations["model_configuration"] = {
                "config_factory": prepared.config_factory,
                "preset": simulation.config,
                "overrides": asdict(simulation.model_overrides) if simulation.model_overrides is not None else None,
                "dim": config.model_spec.model.dim,
                "vocab_size": config.model_spec.model.vocab_size,
                # DSV4 stores n_layers directly; Kimi exposes it as a property
                # over its layer list; Qwen3.5 carries a layers mapping only.
                "num_layers": (
                    len(config.model_spec.model.layers)
                    if getattr(config.model_spec.model, "layers", None) is not None
                    else config.model_spec.model.n_layers
                ),
                "num_mtp_layers": len(getattr(config.model_spec.model, "mtp_layers", ())),
            }
            if config.model_spec.name in {"deepseek_v3_2", "glm5_2", "deepseek_v4_1"}:
                from torchtitan_simulator.model_overrides import describe_model_override_defaults

                geometry = describe_model_override_defaults(config, num_mtp_modules=simulation.num_mtp_modules)
                if geometry is not None:
                    annotations["model_configuration"]["geometry"] = geometry
            elif config.model_spec.name == "omni100t" and config.model_spec.flavor in {"dsa", "dsa_tiny"}:
                geometry = config.model_spec.model.geometry
                annotations["model_configuration"]["engram_without_ffn"] = [
                    f"layers.{i}" for i in range(geometry.n_layers) if geometry.is_mem(i) and not geometry.has_ffn(i)
                ]
            annotations["quantization_configuration"] = {
                "enabled": simulation.enable_quantized_training,
                "recipe": simulation.quantization_recipe if simulation.enable_quantized_training else None,
                "selection_source": (
                    "simulator Kimi K3 expert selection using native TorchAO-NPU converter"
                    if config.model_spec.name == "kimi_k3" and simulation.enable_quantized_training
                    else "native TorchAO-NPU recipe; simulator FQN overrides unavailable"
                ),
                "quantized_parameters": quantized_parameters,
            }
            annotations["gradient_validation"] = gradient_manifest
            annotations["dense_gradient_exemptions"] = sorted(dense_gradient_exemptions)
            if inactive_parameters:
                annotations["inactive_gradient_parameters"] = sorted(inactive_parameters)
            annotations["runtime_capabilities"] = dict(runtime.capabilities)
            annotations["simulation_assumptions"] = prepared.adaptations
            annotations["input_source"] = (
                "synthetic closed text document, T-1 next-token targets with ignored terminal label"
                if closed_document
                else "synthetic single-document positions and valid next-token labels"
            )
            annotations["loss_execution"] = (
                "F owns native model/loss forward including interleaved chunked-head backward; "
                "B owns decoder backward. Per-op phase and execution_kind retain actual autograd execution."
                if chunked_head
                else "F owns native model, head and loss forward; B owns their full autograd backward."
            )
    from torchtitan_simulator.validation import validate_workload

    with timings.measure("workload_validation"):
        workload.iteration.schedule.annotations["capture_validation"] = validate_workload(workload)
    workload.iteration.schedule.annotations["precision_configuration"] = {
        name: getattr(prepared.trainer.training, name)
        for name in ("dtype", "mixed_precision_param", "mixed_precision_reduce")
    }
    from torchtitan_simulator.capture.fsdp_communication_view import project_fsdp_communication_view

    with timings.measure("fsdp_projection"):
        workload = project_fsdp_communication_view(workload)
    from torchtitan_simulator.capture.activation_transfers import insert_activation_transfers

    with timings.measure("activation_transfers"):
        workload = insert_activation_transfers(workload)
    if simulation.memory_offload_optimizer_states:
        from torchtitan_simulator.capture.optimizer_transfers import insert_optimizer_transfers

        with timings.measure("optimizer_transfers"):
            workload = (
                insert_optimizer_transfers(workload, selected_keys)
                if simulation.stream_policy
                else insert_optimizer_transfers(workload)
            )
    if simulation.memory_offload_params:
        from torchtitan_simulator.capture.param_transfers import insert_param_transfers

        with timings.measure("param_transfers"):
            workload = insert_param_transfers(workload)
            if simulation.stream_policy:
                from torchtitan_simulator.capture.stream_groups import project_shards

                meta = workload.iteration.schedule.annotations
                meta["memory_plan"] = project_shards(meta["memory_plan"], groups, grad_keys)
                meta["memory_summary"] = meta["memory_plan"].to_summary_dict()
    memory = workload.iteration.schedule.annotations["memory_plan"]
    workload.iteration.schedule.annotations["memory_configuration"] = {
        "offload_activations": memory.offload_ac_saved_tensors,
        "offload_optimizer_states": memory.offload_optimizer_states,
        "offload_params": simulation.memory_offload_params,
    }
    with timings.measure("workload_validation"):
        workload.iteration.schedule.annotations["capture_validation"] = validate_workload(workload)
    if simulation.output_formats:
        with timings.measure("export"):
            export_result(workload, simulation)
    # Session-scoped cleanup: drop the balanced-dispatch router hooks so they
    # do not outlive the capture session on long-lived module objects.
    handles = runtime.capabilities.get("router_hook_handles")
    if handles:
        for handle in handles:
            handle.remove()
    return workload


def export_result(workload, simulation):
    """Write memory artifacts only when explicitly requested by output_formats."""
    from torchtitan_simulator.memory.export import export_memory_details, export_memory_summary, print_memory_budget

    unknown = set(simulation.output_formats) - {"mem"}
    if unknown:
        raise ValueError(f"Unsupported output formats: {sorted(unknown)}; only mem is supported")
    if not simulation.output_formats:
        return
    memory = workload.iteration.schedule.annotations.get("memory_plan")
    if memory is None:
        raise ValueError("Cannot export mem without a captured memory plan")
    print_memory_budget(memory)
    export_memory_summary(memory, simulation.output_dir)
    if "mem" in simulation.output_formats:
        export_memory_details(memory, simulation.output_dir)
