# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import logging
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch._dynamo.decorators import mark_unbacked
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.graph_trainer import trainer as graph_trainer
from torchtitan.experiments.graph_trainer.common_utils import accumulate_param_grads_
from torchtitan.experiments.graph_trainer.graph_pp.pipeline import _validate_spmd_gradient_accumulation_support
from torchtitan.experiments.graph_trainer.make_fx_tracer import minimal_fx_tracer, run_traced
from torchtitan.experiments.graph_trainer.trainer import GraphTrainingEngine
from torchtitan_recipes.tests.graph_trainer.llama3 import graph_trainer_llama3_debugmodel

import torchtitan_npu.extensions.torchtitan.experiments.graph_trainer as npu_graph
from torchtitan_npu.extensions.torchtitan.experiments.graph_trainer import GraphTrainerEx
from torchtitan_npu.models.common.metadata import KernelFrame
from torchtitan_npu.override.a3_workaround import A3KeyWorkaround
from torchtitan_npu.override.deepseek_v4.cp_metadata import (
    DocumentCPMetadata,
    FlattenExchange,
    WindowExchange,
    dynamic_graph_metadata,
)
from torchtitan_npu.override.deepseek_v4.metadata import (
    AicpuGeometry,
    AicpuMetadata,
    AscLightningIndexerMetadata,
    AscSparseAttentionMetadata,
    AscV4Metadata,
)
from torchtitan_npu_recipes.graph_trainer.deepseek_v4 import _to_graph_config
from torchtitan_npu_recipes.tests.models.deepseek_v4 import deepseek_v4_debugmodel


def test_cp_engine_retraces_changed_splits_and_replays_new_tensor_values(monkeypatch):
    config = _to_graph_config(
        deepseek_v4_debugmodel(parallelism=ParallelismConfig(context_parallel_degree=2, data_parallel_shard_degree=1))
    )
    engine_cls = GraphTrainerEx.engine_cls
    engine = engine_cls.__new__(engine_cls)
    engine.config = config
    engine.model_config = config.model
    engine.parallelism_context = SimpleNamespace(cp=2, pp_enabled=False)
    stage = SimpleNamespace(graphs=None)
    engine.pp_schedule = SimpleNamespace(schedule=SimpleNamespace(_stages=[stage]))

    # Isolate NPU scheduling; use the real tracer/replay consumer of CP metadata.
    def run_microbatch(self, *, inputs, labels, model_kwargs, loss_kwargs, finalize_gradients):
        def first_split_sum(x, metadata):
            return x.split(metadata.flat.send_split)[0].sum() + metadata.position_k.sum()

        metadata = model_kwargs[0]["attention_metadata"]
        if stage.graphs is None:
            stage.graphs = minimal_fx_tracer(first_split_sum)(inputs[0][0], metadata)
        return run_traced(stage.graphs)(inputs[0][0], metadata)

    monkeypatch.setattr(GraphTrainingEngine, "_pp_forward_backward_microbatch_group", run_microbatch)
    x = torch.tensor([1.0, 2.0, 4.0, 8.0])

    def metadata(splits, positions):
        return DocumentCPMetadata(
            entries=(),
            flat=FlattenExchange(None, splits, splits, torch.arange(4)),
            window=WindowExchange(torch.empty(0, dtype=torch.int64), [0, 0], [0, 0], ()),
            position_k=torch.tensor(positions),
            compressor_cu_seqlens=torch.tensor([0, 4]),
        )

    for entry, expected in (
        (metadata([2, 2], [0, 1, 2, 3]), 9.0),
        (metadata([1, 3], [0, 1, 2, 3]), 7.0),
        (metadata([1, 3], [1, 2, 3, 4]), 11.0),
    ):
        result = engine._pp_forward_backward_microbatch_group(
            inputs=[(x,)], labels=None, model_kwargs=[{"attention_metadata": entry}], loss_kwargs=[{}]
        )
        torch.testing.assert_close(result, torch.tensor(expected), rtol=0, atol=0)


@pytest.mark.parametrize("family", ["v4", "v41"])
def test_cp_engine_reuses_dynamic_layout_graph_and_retraces_static_token_shapes(family, monkeypatch):
    parallelism = ParallelismConfig(context_parallel_degree=2, data_parallel_shard_degree=1)
    if family == "v4":
        config = _to_graph_config(deepseek_v4_debugmodel(parallelism=parallelism))
    else:
        from torchtitan_npu_recipes.graph_trainer.deepseek_v4_1 import (
            graph_trainer_deepseek_v4_1_flash_40layers_16experts_text,
        )

        config = graph_trainer_deepseek_v4_1_flash_40layers_16experts_text(
            flavor="deepseek_v4_1_debugmodel_text",
            seq_len=8,
            parallelism=parallelism,
            hf_assets_path="tests/assets/deepseek_v3",
            engram_enabled=False,
        )
    engine_cls = GraphTrainerEx.engine_cls
    engine = engine_cls.__new__(engine_cls)
    engine.config = config
    engine.model_config = config.model
    engine.parallelism_context = SimpleNamespace(cp=2, pp_enabled=False)
    stage = SimpleNamespace(graphs=None)
    engine.pp_schedule = SimpleNamespace(schedule=SimpleNamespace(_stages=[stage]))
    traces = []

    def run_microbatch(self, *, inputs, labels, model_kwargs, loss_kwargs, finalize_gradients):
        def joint(x, metadata):
            sizes = [split.size(0) for split in metadata.flat.send_split]
            loss = x.split(sizes)[0].square().sum() + metadata.position_k.sum()
            loss = loss + metadata.compressor_cu_seqlens.sum()
            return loss, torch.autograd.grad(loss, x)[0]

        args = inputs[0][0], model_kwargs[0]["attention_metadata"]
        if stage.graphs is None:
            stage.graphs = minimal_fx_tracer(joint)(*args)
            traces.append(stage.graphs)
        return run_traced(stage.graphs)(*args)

    monkeypatch.setattr(GraphTrainingEngine, "_pp_forward_backward_microbatch_group", run_microbatch)
    cases = (
        ([2, 2], [0, 1, 2, 3], [0, 2, 4], 17.0, [2.0, 4.0, 0.0, 0.0]),
        ([1, 3], [1, 2, 3, 4], [0, 4], 15.0, [2.0, 0.0, 0.0, 0.0]),
        ([0, 4], [1, 2, 3, 4], [0, 4], 14.0, [0.0, 0.0, 0.0, 0.0]),
        ([2, 2], [0, 1, 2, 3], [0, 2, 4], 17.0, [2.0, 4.0, 0.0, 0.0]),
        ([4, 4], list(range(8)), [0, 8], 66.0, [2.0, 4.0, 6.0, 8.0, 0.0, 0.0, 0.0, 0.0]),
    )
    for splits, positions, bounds, expected_loss, expected_grad in cases:
        metadata = dynamic_graph_metadata(
            DocumentCPMetadata(
                entries=(),
                flat=FlattenExchange(None, splits, splits, torch.arange(len(positions))),
                window=WindowExchange(torch.empty(0, dtype=torch.int64), [0, 0], [0, 0], ()),
                position_k=torch.tensor(positions),
                compressor_cu_seqlens=torch.tensor(bounds),
            )
        )
        x = torch.arange(1.0, len(positions) + 1, requires_grad=True)
        loss, grad = engine._pp_forward_backward_microbatch_group(
            inputs=[(x,)], labels=None, model_kwargs=[{"attention_metadata": metadata}], loss_kwargs=[{}]
        )
        torch.testing.assert_close(loss, torch.tensor(expected_loss), rtol=0, atol=0)
        torch.testing.assert_close(grad, torch.tensor(expected_grad), rtol=0, atol=0)
        assert len(traces) == (1 if len(positions) == 4 else 2)


def test_cp_gradient_accumulation_uses_each_layout_and_one_global_denominator(monkeypatch):
    config = _to_graph_config(
        deepseek_v4_debugmodel(parallelism=ParallelismConfig(context_parallel_degree=2, data_parallel_shard_degree=1))
    )
    config.training.num_tokens_per_train_step = 2 * config.training.num_tokens_per_microbatch_per_dp_rank
    config.training.disable_cuda_graphs = True
    config.compile.memory_policy = "full"
    engine_cls = GraphTrainerEx.engine_cls
    engine = engine_cls.__new__(engine_cls)
    engine.config = config
    engine.model_config = config.model
    engine.parallelism_context = SimpleNamespace(cp=2, pp_enabled=False, dp_replicate=1, dp_shard=1)
    model = torch.nn.Module()
    model.register_parameter("weight", torch.nn.Parameter(torch.tensor(2.0)))
    engine.model_parts = [model]
    engine.device = torch.device("cpu")
    engine.loss_fn = None
    stage = SimpleNamespace(graphs=None, is_first=True, is_last=True)

    def one_microbatch_runtime(*args, gradient_accumulation_steps, **kwargs):
        assert gradient_accumulation_steps == 1
        return SimpleNamespace(num_microbatches=1, schedule=SimpleNamespace(_stages=[stage]))

    def run_microbatch(self, *, inputs, labels, model_kwargs, loss_kwargs, finalize_gradients):
        def joint(x, splits, denominator):
            loss = model.weight * x.split(splits)[0].sum() / denominator
            return loss, torch.autograd.grad(loss, model.weight)[0]

        args = (inputs[0][0], model_kwargs[0]["splits"], loss_kwargs[0]["global_loss_token_counts"])
        if stage.graphs is None:
            stage.graphs = minimal_fx_tracer(joint, module=model)(*args)
        loss, grad = run_traced(stage.graphs, module=model)(*args)
        accumulate_param_grads_([model.weight], [grad])
        return loss, [{}]

    monkeypatch.setattr(graph_trainer, "make_spmd_graph_runtime", one_microbatch_runtime)
    monkeypatch.setattr(graph_trainer, "maybe_apply_numa_binding", lambda *args: None)
    monkeypatch.setattr(GraphTrainingEngine, "_pp_forward_backward_microbatch_group", run_microbatch)
    engine._initialize_forward_backward()

    x = torch.tensor([1.0, 2.0, 4.0, 8.0])
    groups = [([(x,)], [{"splits": splits}], [torch.tensor(0)]) for splits in ([2, 2], [1, 3])]
    result = engine._forward_backward_body(groups, torch.tensor(4), defer_fsdp_gradient_reduction=False)

    torch.testing.assert_close(result.loss, torch.tensor(2.0), rtol=0, atol=0)
    torch.testing.assert_close(model.weight.grad, torch.tensor(1.0), rtol=0, atol=0)


def _document_cp_graph_config(family):
    parallelism = ParallelismConfig(context_parallel_degree=2, data_parallel_shard_degree=1)
    if family == "v4":
        return _to_graph_config(deepseek_v4_debugmodel(parallelism=parallelism, seq_len=8))
    from torchtitan_npu_recipes.graph_trainer.deepseek_v4_1 import (
        graph_trainer_deepseek_v4_1_flash_40layers_16experts_text,
    )

    return graph_trainer_deepseek_v4_1_flash_40layers_16experts_text(
        flavor="deepseek_v4_1_debugmodel_text",
        seq_len=8,
        parallelism=parallelism,
        hf_assets_path="tests/assets/deepseek_v3",
        engram_enabled=False,
    )


def _uninitialized_graph_engine(config, *, cp=2, pp_enabled=False):
    engine_cls = GraphTrainerEx.engine_cls
    engine = engine_cls.__new__(engine_cls)
    engine.config = config
    engine.model_config = config.model
    engine.parallelism_context = SimpleNamespace(cp=cp, pp_enabled=pp_enabled, dp_replicate=1, dp_shard=4)
    engine.model_parts = [torch.nn.Module()]
    engine.device = torch.device("cpu")
    engine.loss_fn = None
    config.training.disable_cuda_graphs = True
    config.compile.memory_policy = "full"
    return engine


@pytest.mark.parametrize("family", ["v4", "v41"])
@pytest.mark.parametrize("factory_error", [False, True], ids=["initialized", "factory-error"])
def test_document_cp_initializes_one_microbatch_before_native_ga_validation(family, factory_error, monkeypatch):
    config = _document_cp_graph_config(family)
    engine = _uninitialized_graph_engine(config)
    # Resolved DP degree, rather than a configured auto degree, controls GA.
    config.parallelism.data_parallel_shard_degree = -1
    budget = 2 * config.training.num_tokens_per_microbatch_per_dp_rank * 4
    config.training.num_tokens_per_train_step = budget
    config.compile.ep_overlap.enabled = True
    config.compile.pass_pipeline = "mutation-functionalization+npu_auto_overlap"
    training = config.training
    observed = []
    stage = SimpleNamespace(graphs=None, is_first=True, is_last=True)

    # Isolate pipeline allocation, retaining the actual upstream engine initializer.
    def build_runtime(*args, gradient_accumulation_steps, trainer_config, **kwargs):
        observed.append(trainer_config)
        if gradient_accumulation_steps > 1:
            _validate_spmd_gradient_accumulation_support(trainer_config.compile)
        assert gradient_accumulation_steps == 1
        assert engine.config is trainer_config
        assert trainer_config is not config and trainer_config.training is not training
        assert trainer_config.training.num_tokens_per_train_step == -1
        assert config.training.num_tokens_per_train_step == budget
        assert trainer_config.compile is config.compile
        assert trainer_config.compile.ep_overlap.enabled
        assert trainer_config.compile.pass_pipeline == "mutation-functionalization+npu_auto_overlap"
        if factory_error:
            raise RuntimeError("runtime allocation failed")
        return SimpleNamespace(num_microbatches=1, schedule=SimpleNamespace(_stages=[stage]))

    monkeypatch.setattr(graph_trainer, "make_spmd_graph_runtime", build_runtime)
    monkeypatch.setattr(graph_trainer, "maybe_apply_numa_binding", lambda *args: None)
    if factory_error:
        with pytest.raises(RuntimeError, match="runtime allocation failed"):
            engine._initialize_forward_backward()
    else:
        engine._initialize_forward_backward()
        assert engine.pp_schedule.num_microbatches == 1
        assert engine.pp_has_first_stage and engine.pp_has_last_stage

    assert engine.config is config
    assert config.training is training
    assert config.training.num_tokens_per_train_step == budget
    assert len(observed) == 1
    # The runtime provider retains this view for later trace/pass construction.
    assert observed[0].training.num_tokens_per_train_step == budget


@pytest.mark.parametrize("path", ["cp1-ga2", "unmarked-cp2-ga2", "document-ga1", "automatic-budget", "pipeline"])
def test_other_runtime_initialization_retains_original_config_and_native_ga(path, monkeypatch):
    config = graph_trainer_llama3_debugmodel() if path == "unmarked-cp2-ga2" else _document_cp_graph_config("v4")
    cp = 1 if path == "cp1-ga2" else 2
    engine = _uninitialized_graph_engine(config, cp=cp, pp_enabled=path == "pipeline")
    config.compile.ep_overlap.enabled = False
    config.compile.pass_pipeline = "default"
    micro_tokens = config.training.num_tokens_per_microbatch_per_dp_rank * 4
    budget = -1 if path == "automatic-budget" else micro_tokens * (1 if path == "document-ga1" else 2)
    config.training.num_tokens_per_train_step = budget
    training = config.training
    stage = SimpleNamespace(graphs=None, is_first=True, is_last=True)
    native_runtime = SimpleNamespace(num_microbatches=2, schedule=SimpleNamespace(_stages=[stage]))
    if path == "pipeline":
        engine.pp_schedule = native_runtime
    seen = []

    def build_runtime(*args, gradient_accumulation_steps, trainer_config, **kwargs):
        seen.append(gradient_accumulation_steps)
        assert trainer_config is config and trainer_config.training is training
        if gradient_accumulation_steps > 1:
            _validate_spmd_gradient_accumulation_support(trainer_config.compile)
        native_runtime.num_microbatches = gradient_accumulation_steps
        return native_runtime

    monkeypatch.setattr(graph_trainer, "make_spmd_graph_runtime", build_runtime)
    monkeypatch.setattr(graph_trainer, "maybe_apply_numa_binding", lambda *args: None)
    engine._initialize_forward_backward()

    expected_ga = 1 if path in {"document-ga1", "automatic-budget"} else 2
    assert seen == ([] if path == "pipeline" else [expected_ga])
    assert engine.pp_schedule is native_runtime
    assert engine.config is config and config.training is training
    assert config.training.num_tokens_per_train_step == budget


@pytest.mark.parametrize("family", ["llama3-cp2", "v41-document-cp2", "v4-cp1"])
def test_non_document_v4_cp_preserves_native_schedule_and_cached_graph(family, monkeypatch):
    if family == "llama3-cp2":
        config = graph_trainer_llama3_debugmodel()
        config.parallelism.context_parallel_degree = 2
        config.parallelism.data_parallel_shard_degree = 1
    elif family == "v41-document-cp2":
        from torchtitan_npu_recipes.tests.models.deepseek_v4_1 import _make_trainer_config

        config = _make_trainer_config(
            "deepseek_v4_1_debugmodel_text",
            parallelism=ParallelismConfig(context_parallel_degree=2, data_parallel_shard_degree=1),
            engram_enabled=False,
        )
    else:
        config = _to_graph_config(
            deepseek_v4_debugmodel(
                parallelism=ParallelismConfig(context_parallel_degree=1, data_parallel_shard_degree=1)
            )
        )
    engine_cls = GraphTrainerEx.engine_cls
    engine = engine_cls.__new__(engine_cls)
    engine.config = config
    engine.model_config = config.model
    engine.parallelism_context = SimpleNamespace(cp=config.parallelism.context_parallel_degree, pp_enabled=False)
    cached_graph = object()
    stage = SimpleNamespace(graphs=cached_graph)
    native_runtime = SimpleNamespace(num_microbatches=2, schedule=SimpleNamespace(_stages=[stage]))
    calls = []

    def initialize_native_schedule(self):
        self.pp_schedule = native_runtime

    def native_forward_backward(self, **kwargs):
        calls.append(kwargs)
        assert self.pp_schedule is native_runtime
        assert self.pp_schedule.num_microbatches == 2
        assert stage.graphs is cached_graph
        return torch.tensor(7.0), [{}, {}]

    def unexpected_vote(*args, **kwargs):
        pytest.fail("Non-document or CP1 execution must not synchronize graph invalidation")

    monkeypatch.setattr(npu_graph.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(npu_graph.dist, "all_reduce", unexpected_vote)
    monkeypatch.setattr(GraphTrainingEngine, "_initialize_forward_backward", initialize_native_schedule)
    monkeypatch.setattr(GraphTrainingEngine, "_pp_forward_backward_microbatch_group", native_forward_backward)
    engine._initialize_forward_backward()
    inputs = [(torch.tensor([1, 2]),), (torch.tensor([3, 4]),)]
    model_kwargs = [{}, {}]
    loss, metrics = engine._pp_forward_backward_microbatch_group(
        inputs=inputs, labels=None, model_kwargs=model_kwargs, loss_kwargs=[{}, {}]
    )

    torch.testing.assert_close(loss, torch.tensor(7.0))
    assert metrics == [{}, {}]
    assert len(calls) == 1
    assert calls[0]["inputs"] is inputs
    assert calls[0]["model_kwargs"] is model_kwargs
    assert not hasattr(engine, "_cp_graph_input_signature")


@pytest.mark.parametrize("change", ["aicpu-shape", "a3-shape", "a3-presence"])
def test_cp_engine_replays_ascend_metadata_values_and_logs_static_rebuild(change, monkeypatch, caplog):
    config = _to_graph_config(
        deepseek_v4_debugmodel(parallelism=ParallelismConfig(context_parallel_degree=2, data_parallel_shard_degree=1))
    )
    engine_cls = GraphTrainerEx.engine_cls
    engine = engine_cls.__new__(engine_cls)
    engine.model_config = config.model
    engine.parallelism_context = SimpleNamespace(cp=2, pp_enabled=False)
    stage = SimpleNamespace(graphs=None)
    engine.pp_schedule = SimpleNamespace(schedule=SimpleNamespace(_stages=[stage]))
    traces = []

    def run_microbatch(self, *, inputs, labels, model_kwargs, loss_kwargs, finalize_gradients):
        def joint(x, metadata):
            entry = metadata.entries[0]
            keys = A3KeyWorkaround.indexer_keys(x, entry, a5=False)
            records = entry.aicpu_metadata
            loss = keys.square().sum() + entry.q.cu_seqlens.sum()
            loss = loss + sum(
                t.sum()
                for t in (
                    records.sparse_attn.fwd,
                    records.sparse_attn.bwd,
                    records.lightning_indexer.fwd,
                    records.lightning_indexer.bwd,
                )
            )
            return loss, torch.autograd.grad(loss, x)[0]

        args = inputs[0][0], model_kwargs[0]["attention_metadata"]
        if stage.graphs is None:
            stage.graphs = minimal_fx_tracer(joint)(*args)
            traces.append(stage.graphs)
        return run_traced(stage.graphs)(*args)

    monkeypatch.setattr(GraphTrainingEngine, "_pp_forward_backward_microbatch_group", run_microbatch)
    caplog.set_level(logging.DEBUG, logger=npu_graph.logger.name)
    # CPU buffers exercise opaque metadata inputs, not the NPU kernels' record format.
    cases = [
        ([0, 4], 1, 2, [0, 2], 41.0, [2.0, 0.0, 8.0, 0.0]),
        ([0, 2, 4], 2, 2, [1, 3], 102.0, [0.0, 4.0, 0.0, 16.0]),
    ]
    cases.append(
        {
            "aicpu-shape": ([0, 2, 4], 3, 3, [1, 3], 128.0, [0.0, 4.0, 0.0, 16.0]),
            "a3-shape": ([0, 2, 4], 3, 2, [0], 43.0, [2.0, 0.0, 0.0, 0.0]),
            "a3-presence": ([0, 2, 4], 3, 2, None, 127.0, [2.0, 4.0, 8.0, 16.0]),
        }[change]
    )
    for index, (bounds, value, size, gather, expected_loss, expected_grad) in enumerate(cases):
        offsets = torch.tensor(bounds, dtype=torch.int32)
        frame = KernelFrame(
            cu_seqlens=offsets, seqused=offsets.diff(), residual=torch.zeros(len(bounds) - 1, dtype=torch.int32)
        )
        record = torch.full((size,), value, dtype=torch.int32)
        entry = AscV4Metadata(
            ratio=4,
            q=frame,
            swa_k=frame,
            cmp_k=frame,
            position_k=torch.arange(4),
            aicpu_metadata=AicpuMetadata(
                geometry=AicpuGeometry(
                    num_heads=1, head_dim=1, window_size=4, index_topk=2, index_num_heads=1, index_head_dim=1
                ),
                sparse_attn=AscSparseAttentionMetadata(fwd=record, bwd=record + 1),
                lightning_indexer=AscLightningIndexerMetadata(fwd=record + 2, bwd=record + 3),
            ),
            a3_workaround=A3KeyWorkaround(cmp_k_gather=None if gather is None else torch.tensor(gather)),
        )
        metadata = dynamic_graph_metadata(
            DocumentCPMetadata(
                entries=(entry,),
                flat=FlattenExchange(None, [4, 0], [4, 0], torch.arange(4)),
                window=WindowExchange(torch.empty(0, dtype=torch.int64), [0, 0], [0, 0], ()),
                position_k=torch.arange(4),
                compressor_cu_seqlens=offsets,
            )
        )
        loss, grad = engine._pp_forward_backward_microbatch_group(
            inputs=[(torch.tensor([1.0, 2.0, 4.0, 8.0], requires_grad=True),)],
            labels=None,
            model_kwargs=[{"attention_metadata": metadata}],
            loss_kwargs=[{}],
        )

        torch.testing.assert_close(loss, torch.tensor(expected_loss), rtol=0, atol=0)
        torch.testing.assert_close(grad, torch.tensor(expected_grad), rtol=0, atol=0)
        assert len(traces) == (1 if index < 2 or change == "a3-shape" else 2)
    rebuilds = [record for record in caplog.records if "static input signature changed" in record.getMessage()]
    assert len(rebuilds) == (0 if change == "a3-shape" else 1)


def _distributed_document_cp_rebuild_worker(rank, rendezvous):
    assert not torch.npu.is_initialized(), "CPU cache-invalidation test must not initialize NPU"
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=60))
    groups = []
    try:
        groups = [dist.new_group(ranks=ranks, backend="gloo") for ranks in ([0, 1], [2, 3])]
        cp_group = groups[rank // 2]
        assert dist.get_process_group_ranks(cp_group) == ([0, 1] if rank < 2 else [2, 3])
        config = _document_cp_graph_config("v4")
        config.parallelism.data_parallel_shard_degree = 2
        engine = _uninitialized_graph_engine(config)
        engine.parallelism_context.dp_shard = 2
        stage = SimpleNamespace(graphs=None)
        engine.pp_schedule = SimpleNamespace(schedule=SimpleNamespace(_stages=[stage]))
        traces = []
        iteration = 0
        expected_rebuilds = (True, False, True, False, True, False, True, False)

        # Isolate NPU graph allocation, retaining real FX trace/replay and
        # WORLD/CP Gloo communication around the actual engine decision.
        def run_microbatch(self, *, inputs, labels, model_kwargs, loss_kwargs, finalize_gradients):
            assert finalize_gradients is True
            rebuilding = stage.graphs is None
            decisions = [None] * 4
            dist.all_gather_object(decisions, rebuilding)
            assert decisions == [expected_rebuilds[iteration]] * 4, (
                f"Compile/replay decisions diverged at iteration {iteration}: {decisions}"
            )

            def joint(x, metadata):
                loss = x.square().sum() + metadata.sum()
                return loss, torch.autograd.grad(loss, x)[0]

            args = inputs[0][0], model_kwargs[0]["document_rows"]
            if rebuilding:
                stage.graphs = minimal_fx_tracer(joint)(*args)
                traces.append(stage.graphs)
            return run_traced(stage.graphs)(*args)

        with patch.object(GraphTrainingEngine, "_pp_forward_backward_microbatch_group", run_microbatch):
            for iteration in range(len(expected_rebuilds)):
                # A change in the other CP group must also invalidate ranks 0/1.
                token_count = 5 if rank == 2 and iteration >= 2 else 4
                if rank == 1 and iteration == 4:
                    del engine._cp_graph_input_signature
                if rank == 3 and iteration == 6:
                    assert hasattr(engine, "_cp_graph_input_signature")
                    stage.graphs = None
                x = (torch.arange(1, token_count + 1, dtype=torch.float64) + rank).requires_grad_()
                rows = torch.arange(2 + rank + iteration, dtype=torch.float64)
                mark_unbacked(rows, 0, min=1)

                loss, grad = engine._pp_forward_backward_microbatch_group(
                    inputs=[(x,)], labels=None, model_kwargs=[{"document_rows": rows}], loss_kwargs=[{}]
                )

                torch.testing.assert_close(loss, x.detach().square().sum() + rows.sum(), rtol=0, atol=0)
                torch.testing.assert_close(grad, 2 * x.detach(), rtol=0, atol=0)
                assert len(traces) == sum(expected_rebuilds[: iteration + 1])
                # Cached training still communicates inside each independent CP group.
                group_loss = loss.detach().clone()
                dist.all_reduce(group_loss, group=cp_group)
                expected_group_loss = 0.0
                for peer in [0, 1] if rank < 2 else [2, 3]:
                    count = 5 if peer == 2 and iteration >= 2 else 4
                    expected_group_loss += sum((value + peer) ** 2 for value in range(1, count + 1))
                    expected_group_loss += sum(range(2 + peer + iteration))
                torch.testing.assert_close(
                    group_loss, torch.tensor(expected_group_loss, dtype=torch.float64), rtol=0, atol=0
                )
        assert not torch.npu.is_initialized()
    finally:
        for group in groups:
            if isinstance(group, dist.ProcessGroup):
                dist.destroy_process_group(group)
        dist.destroy_process_group()


def test_document_cp_rebuilds_all_ranks_and_reuses_dynamic_graphs_across_two_cp_groups(tmp_path, monkeypatch):
    # Spawn imports the plugin before entering the worker. Make torch_npu's
    # availability probe honor an empty device list during those imports.
    monkeypatch.setenv("PYTORCH_HAL_BASED_NPU_CHECK", "1")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")
    rendezvous = "file://" + str(tmp_path / "document-cp-rebuild")
    mp.spawn(_distributed_document_cp_rebuild_worker, args=(rendezvous,), nprocs=4, join=True)


def test_document_cp_ga_fallback_retains_upstream_deferred_reduction_rejection(monkeypatch):
    config = _document_cp_graph_config("v4")
    config.parallelism.fsdp_defer_gradient_reduction = True
    budget = config.training.num_tokens_per_microbatch_per_dp_rank * 4 * 2
    config.training.num_tokens_per_train_step = budget
    engine = _uninitialized_graph_engine(config)
    monkeypatch.setattr(graph_trainer, "maybe_apply_numa_binding", lambda *args: None)

    with pytest.raises(ValueError, match="GraphTrainer does not support fsdp_defer_gradient_reduction"):
        engine._initialize_forward_backward()

    assert engine.config is config
    assert config.training.num_tokens_per_train_step == budget
