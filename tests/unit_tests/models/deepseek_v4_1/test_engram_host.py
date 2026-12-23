# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Host Engram sparse updates, clipping and checkpoint restoration."""

import copy
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import DefaultDeviceType, checkpoint
from torchtitan.components.optimizer import ParamGroupConfig

from torchtitan_npu.extensions.torchtitan.components.optimizer import optimizer as host_mod
from torchtitan_npu.models.deepseek_v4_1.engram.host import HostEngramTable

pytestmark = pytest.mark.cpu
_DIM = 128


def table_config():
    return HostEngramTable.Config(
        vocab_size=16,
        layer_id=0,
        ngram_orders=(2,),
        num_heads=1,
        head_vocab_sizes=(11,),
        embedding_dim=4,
        num_embeddings=12,
        require_token_id_map=False,
        pin_memory=False,
    )


@pytest.mark.parametrize("recompute", [False, True], ids=["eager", "full_ac"])
def test_local_sparse_training_and_checkpoint_match_embedding(monkeypatch, recompute):
    # CPU-only inputs otherwise inherit the registered NPU checkpoint backend.
    monkeypatch.setattr(DefaultDeviceType, "_default_device_type", "cpu")
    table = table_config().build()
    with torch.no_grad():
        table.weight.copy_(torch.arange(48).view(12, 4) / 16)
    reference = torch.nn.Embedding.from_pretrained(table.weight.detach().clone(), freeze=False, sparse=True)
    optimizer = torch.optim.SparseAdam([table.weight], lr=0.05)
    ref_optimizer = torch.optim.SparseAdam(reference.parameters(), lr=0.05)
    for step, rows in enumerate(([0, 7, 7, 11], [1, 7, 1], [0, 7, 2])):
        ids = torch.tensor(rows)
        output = (
            checkpoint(table._distributed_lookup, ids, use_reentrant=False)
            if recompute
            else table._distributed_lookup(ids)
        )
        expected = reference(ids)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        grad = torch.arange(output.numel()).reshape_as(output).float() + 1
        output.backward(grad)
        expected.backward(grad)
        pending = table.pending_sparse_grad()
        assert table.weight.grad is None and pending.is_sparse
        torch.testing.assert_close(pending.to_dense(), reference.weight.grad.to_dense(), rtol=0, atol=0)
        table.prepare_sparse_optimizer_step()
        optimizer.step()
        ref_optimizer.step()
        torch.testing.assert_close(table.weight, reference.weight, rtol=0, atol=0)
        table.clear_sparse_gradient()
        ref_optimizer.zero_grad(set_to_none=True)
        if step == 1:
            weights, states = copy.deepcopy(table.state_dict()), copy.deepcopy(optimizer.state_dict())
            table = table_config().build()
            table.load_state_dict(weights)
            optimizer = torch.optim.SparseAdam([table.weight], lr=0.05)
            optimizer.load_state_dict(states)


def _ramp(rows):
    return torch.arange(rows * _DIM, dtype=torch.float32).reshape(rows, _DIM)


def _host_table_config():
    return HostEngramTable.Config(
        vocab_size=16,
        layer_id=0,
        ngram_orders=(2,),
        num_heads=1,
        head_vocab_sizes=(7,),
        embedding_dim=_DIM,
        num_embeddings=10,
        require_token_id_map=False,
        pin_memory=False,
    )


@pytest.mark.skipif(
    not hasattr(torch.distributed.checkpoint, "CheckpointableTensor"), reason="CheckpointableTensor is required"
)
def test_host_offload_weight_and_moments_describe_global_row_shard():
    table = HostEngramTable(_host_table_config())
    table.weight = torch.nn.Parameter(_ramp(5))
    table._ep_rank = 1
    table._ep_size = 2
    table._mark_host_weight()

    state = table.state_dict()
    assert list(state) == ["weight"]
    assert state["weight"].global_shape == (10, _DIM)
    assert state["weight"].global_offsets == ((5, 0),)
    assert state["weight"].local_offsets == ((0, 0),)
    assert state["weight"].local_sizes == ((5, _DIM),)

    model = torch.nn.Module()
    model.add_module("table", table)
    optimizer = host_mod.HostSparseOptimizersContainer.Config(
        implementation="for-loop",
        param_groups=[ParamGroupConfig(pattern=r"table\.weight$", optimizer_name="SparseAdam")],
    ).build(model_parts=[model])

    optim_state = optimizer.state_dict()
    for name in ("exp_avg", "exp_avg_sq"):
        moment = optim_state[f"state.table.weight.{name}"]
        assert moment.global_shape == (10, _DIM)
        assert moment.global_offsets == ((5, 0),)
        assert moment.local_offsets == ((0, 0),)
        assert moment.local_sizes == ((5, _DIM),)
        assert moment.data_ptr() == optimizer.optimizers[0].state[table.weight][name].data_ptr()

    restored = HostEngramTable(_host_table_config())
    restored.weight = torch.nn.Parameter(torch.zeros(5, _DIM))
    restored._ep_rank = 1
    restored._ep_size = 2
    restored._mark_host_weight()
    restored.load_state_dict(state)
    torch.testing.assert_close(restored.weight, table.weight)


def test_trainer_clip_owns_only_its_tables(monkeypatch):
    from torchtitan.distributed import utils as dist_utils

    from torchtitan_npu.models.deepseek_v4_1.config_registry import DeepSeekV41Trainer

    table = HostEngramTable(_host_table_config())
    values = torch.zeros(1, _DIM)
    values[0, 0] = 4
    table.accumulate_sparse_gradient(torch.tensor([0]), values)
    model = torch.nn.Module()
    model.add_module("table", table)
    optimizer = object.__new__(host_mod.HostSparseOptimizersContainer)
    optimizer.model_parts = [model]
    trainer = object.__new__(DeepSeekV41Trainer)
    trainer.optimizers = optimizer
    other = object.__new__(DeepSeekV41Trainer)
    other.optimizers = object()

    def dense_clip(parameters, max_norm, norm_type=2.0, **kwargs):
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type, foreach=False)

    monkeypatch.setattr(dist_utils, "clip_grad_norm_", dense_clip)
    dense = torch.nn.Parameter(torch.zeros(1))
    dense.grad = torch.tensor([3.0])
    assert trainer.clip_grad_norm([dense], 1.0).item() == pytest.approx(5.0)
    assert dense.grad.item() == pytest.approx(0.6, rel=1e-5)
    assert table.pending_sparse_grad().values()[0, 0].item() == pytest.approx(0.8, rel=1e-5)
    dense.grad = torch.tensor([3.0])
    assert other.clip_grad_norm([dense], 1.0).item() == pytest.approx(3.0)
    assert dense.grad.item() == pytest.approx(1.0, rel=1e-5)
    assert dist_utils.clip_grad_norm_ is dense_clip


@pytest.mark.parametrize("overflow_source", ["dense", "sparse"])
def test_trainer_clip_aborts_before_nonfinite_correction(monkeypatch, overflow_source):
    from torchtitan.distributed import utils as dist_utils

    from torchtitan_npu.models.deepseek_v4_1.config_registry import DeepSeekV41Trainer

    table = HostEngramTable(_host_table_config())
    values = torch.zeros(1, _DIM)
    values[0, 0] = 3e32 if overflow_source == "sparse" else 4.0
    table.accumulate_sparse_gradient(torch.tensor([0]), values)
    model = torch.nn.Module()
    model.add_module("table", table)
    dense = torch.nn.Parameter(torch.ones(2))
    model.register_parameter("dense", dense)
    dense.grad = torch.tensor([3e32 if overflow_source == "dense" else 3.0, 1.0])
    optimizer = object.__new__(host_mod.HostSparseOptimizersContainer)
    optimizer.model_parts = [model]
    trainer = object.__new__(DeepSeekV41Trainer)
    trainer.optimizers = optimizer

    def dense_clip(parameters, max_norm, norm_type=2.0, **kwargs):
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type, foreach=False)

    monkeypatch.setattr(dist_utils, "clip_grad_norm_", dense_clip)

    with pytest.raises(RuntimeError, match=r"nonfinite .* gradient norm; optimizer update aborted"):
        trainer.clip_grad_norm(model.parameters(), 1.0)

    # Clipping may have scaled dense gradients, but must not introduce NaNs
    # or modify parameters/the pending sparse gradient before raising.
    assert torch.isfinite(dense.grad).all()
    torch.testing.assert_close(dense, torch.ones(2), rtol=0, atol=0)
    torch.testing.assert_close(table.pending_sparse_grad().values(), values, rtol=0, atol=0)


@pytest.mark.parametrize("anticipatory", [False, True], ids=["standard", "anticipatory"])
def test_training_step_preserves_parent_context_and_sparse_clipping(monkeypatch, anticipatory):
    from torchtitan.components.optimizer import ParamGroupConfig
    from torchtitan.distributed import utils as dist_utils
    from torchtitan.models.common.linear import Linear
    from torchtitan.trainer import Trainer

    from torchtitan_npu.extensions.experiment.anticipatory_routing.config import AnticipatoryRoutingConfig
    from torchtitan_npu.extensions.experiment.anticipatory_routing.router import AnticipatoryHashRouter
    from torchtitan_npu.extensions.experiment.anticipatory_routing.schedule import AnticipatorySchedule
    from torchtitan_npu.models.deepseek_v4_1.config_registry import DeepSeekV41Trainer
    from torchtitan_npu.models.deepseek_v4_1.indexer import FULL
    from torchtitan_npu.override.deepseek_v4_1.lightning_indexer.ascendc import AscInnerIndexer

    class RoutingModel(torch.nn.Module):
        """CPU fixture whose initialization forward visits the real router."""

        def forward(self, input_ids):
            return self.router((input_ids.float() + 1).unsqueeze(-1))[0]

    model = RoutingModel()
    model.add_module("table", table_config().build())
    model.register_parameter("dense", torch.nn.Parameter(torch.ones(1)))
    with torch.no_grad():
        model.table.weight.fill_(1)
    optimizer = host_mod.HostSparseOptimizersContainer.Config(
        lr=0.1,
        weight_decay=0.0,
        implementation="for-loop",
        param_groups=[
            ParamGroupConfig(pattern="table.weight", optimizer_name="SparseAdam"),
            ParamGroupConfig(pattern="dense", optimizer_name="AdamW"),
        ],
    ).build(model_parts=[model])
    trainer = object.__new__(DeepSeekV41Trainer)
    trainer.model_parts, trainer.optimizers = [model], optimizer
    model.inner_indexer = AscInnerIndexer.Config(
        mode=FULL,
        compress_ratio=1,
        num_index_heads=1,
        index_head_dim=4,
        index_topk=1,
    ).build()
    model.router = AnticipatoryHashRouter.Config(
        num_experts=2,
        top_k=1,
        gate=Linear.Config(in_features=1, out_features=2),
    ).build()
    with torch.no_grad():
        model.router.gate.weight.copy_(torch.tensor([[1.0], [-1.0]]))
    trainer._indexer_selectors = [model.inner_indexer]
    trainer.config = SimpleNamespace(
        training=SimpleNamespace(disable_cuda_graphs=True, max_norm=1.0, steps=2),
        anticipatory=AnticipatoryRoutingConfig(enable=anticipatory),
        checkpoint=SimpleNamespace(interval=1, keep_latest_k=0),
    )
    trainer.parallel_dims = SimpleNamespace(
        dp_enabled=False,
        pp_enabled=False,
        ep_enabled=False,
        dp_cp_enabled=False,
        get_optional_mesh=lambda name: None,
    )
    trainer.device = torch.device("cpu")
    trainer.step = trainer.num_pipeline_parallel_microbatches = 1
    trainer.gradient_accumulation_steps = 2
    trainer.ntokens_seen = 1
    trainer.train_context = nullcontext

    def preprocess(inputs, labels):
        trainer.ntokens_seen += labels.numel()
        return inputs["input"], labels, {}

    trainer.post_dataloading_process = preprocess
    events, metrics = [], []
    trainer.lr_schedulers = SimpleNamespace(get_metrics=lambda: {}, step=lambda: events.append("lr"))
    trainer.checkpointer = SimpleNamespace(
        maybe_wait_for_staging=lambda: events.append("staging"), save=lambda *a: True
    )
    trainer.metrics_processor = SimpleNamespace(
        should_log=lambda step: True,
        log=lambda *args, **kwargs: metrics.append(args),
        ntokens_since_last_log=0,
        data_loading_times=[],
    )
    trainer._sdc = SimpleNamespace(finalize_sdc_step=lambda: events.append("sdc"))

    class Loader:
        """Two fixed CPU batches for the schedule's initial training step."""

        def __iter__(self):
            yield {"input": torch.tensor([0])}, torch.tensor([-100])
            yield {"input": torch.tensor([0, 1])}, torch.tensor([1, 2])

        def state_dict(self):
            return {}

    trainer.dataloader = Loader()
    trainer.anticipatory_schedule = AnticipatorySchedule(trainer) if anticipatory else None

    def forward_backward(self, input_dict, **kwargs):
        events.append("forward_backward")
        if anticipatory:
            assert trainer.anticipatory_schedule.engine.in_step
        loss = (3 * model.dense.sum() + 4 * model.table._distributed_lookup(input_dict["input"])[0, 0]) / 2
        loss.backward()
        return loss

    def dense_clip(parameters, max_norm, norm_type=2.0, **kwargs):
        events.append("clip")
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type, foreach=False)

    # Keep the real parent training loop and TrainerEx hooks; only replace the
    # NPU forward/backward boundary and the distributed dense norm on CPU.
    monkeypatch.setattr(Trainer, "forward_backward_step", forward_backward)
    monkeypatch.setattr(dist_utils, "clip_grad_norm_", dense_clip)
    original_step = Trainer.train_step
    batches = trainer.anticipatory_schedule.data if anticipatory else iter(trainer.dataloader)
    trainer.train_step(batches)

    expected_events = ["forward_backward", "sdc"] * 2 + ["clip", "staging", "lr"]
    if anticipatory:
        engine = trainer.anticipatory_schedule.engine
        assert engine.last_global_loss == 7.0 and not engine.in_step and not engine.failed
        assert trainer.metrics_processor.ntokens_since_last_log == 3
        assert trainer.ntokens_seen == 1  # Initialization must not credit training tokens.
        buffer = model.router._anticipatory_replay_buffer
        torch.testing.assert_close(buffer.indices, torch.zeros(1, 1, dtype=torch.int64))
    assert events == expected_events
    assert metrics == [(1, 7.0, 7.0, 5.0)]
    torch.testing.assert_close(model.dense.grad, torch.tensor([3 / (5 + 1e-6)]))
    sparse = next(opt for opt in optimizer.optimizers if isinstance(opt, torch.optim.SparseAdam))
    expected_moment = torch.zeros_like(model.table.weight)
    expected_moment[0, 0] = (1 - sparse.param_groups[0]["betas"][0]) * 4 / (5 + 1e-6)
    torch.testing.assert_close(sparse.state[model.table.weight]["exp_avg"], expected_moment)
    assert model.table.weight[0, 0] < 1 and model.dense.item() < 1
    torch.testing.assert_close(model.table.weight[1:], torch.ones_like(model.table.weight[1:]))
    assert model.table.pending_sparse_grad() is None
    assert Trainer.train_step is original_step
    assert Trainer.train_step.__globals__["dist_utils"] is dist_utils
    assert dist_utils.clip_grad_norm_ is dense_clip


def test_disjoint_block_accum_and_chunked_sparse_adam_match_reference():
    torch.manual_seed(0)
    cfg = HostEngramTable.Config(
        vocab_size=32,
        layer_id=0,
        ngram_orders=(2,),
        num_heads=1,
        head_vocab_sizes=(29,),
        embedding_dim=16,
        num_embeddings=32,
        require_token_id_map=False,
        pin_memory=False,
    )
    table = cfg.build()
    with torch.no_grad():
        table.weight.normal_()
    ref_weight = torch.nn.Parameter(table.weight.detach().clone())
    ref_opt = torch.optim.SparseAdam([ref_weight], lr=0.05, betas=(0.9, 0.95), eps=1e-6)

    model = torch.nn.Module()
    model.add_module("table", table)
    optimizer = host_mod.HostSparseOptimizersContainer.Config(
        implementation="for-loop",
        param_groups=[
            ParamGroupConfig(
                pattern=r"table\.weight$",
                optimizer_name="SparseAdam",
                optimizer_kwargs={"lr": 0.05, "betas": (0.9, 0.95), "eps": 1e-6},
            )
        ],
    ).build(model_parts=[model])
    sparse_opt = optimizer.optimizers[0]
    assert type(sparse_opt) is torch.optim.SparseAdam
    sparse_opt._chunk_rows = 3  # force multi-chunk updates

    # Step 1 & 2: multi-microbatch accumulation with overlapping & disjoint rows + clipping
    for step_idx in range(2):
        ref_pending = None
        for mb in range(4):
            ids = torch.randint(0, 32, (10,), dtype=torch.int64)
            vals = torch.randn(10, 16, dtype=torch.float32)
            table.accumulate_sparse_gradient(ids, vals)
            sg = torch.sparse_coo_tensor(
                ids.unsqueeze(0), vals, size=ref_weight.shape, dtype=torch.float32, check_invariants=False
            ).coalesce()
            ref_pending = sg if ref_pending is None else (ref_pending + sg).coalesce()
        torch.testing.assert_close(table.pending_sparse_grad().to_dense(), ref_pending.to_dense(), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            table.pending_sparse_grad_squared_norm(),
            ref_pending.values().pow(2).sum(),
            rtol=1e-5,
            atol=1e-6,
        )
        table.scale_pending_sparse_grad(0.5)
        ref_pending = torch.sparse_coo_tensor(
            ref_pending.indices(), ref_pending.values() * 0.5, ref_pending.shape
        ).coalesce()
        ref_weight.grad = ref_pending
        optimizer.step()
        ref_opt.step()
        ref_weight.grad = None
        assert table.weight.grad is None
        assert not table.has_pending_sparse_grad()
        assert table.pending_sparse_grad() is None
        torch.testing.assert_close(table.weight, ref_weight, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            sparse_opt.state[table.weight]["exp_avg"], ref_opt.state[ref_weight]["exp_avg"], rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(
            sparse_opt.state[table.weight]["exp_avg_sq"], ref_opt.state[ref_weight]["exp_avg_sq"], rtol=1e-5, atol=1e-6
        )

    # Step 3: zero-hit microbatch still increments step count like stock SparseAdam
    empty_ids = torch.empty((0,), dtype=torch.int64)
    empty_vals = torch.empty((0, 16), dtype=torch.float32)
    table.accumulate_sparse_gradient(empty_ids, empty_vals)
    ref_weight.grad = torch.sparse_coo_tensor(
        empty_ids.unsqueeze(0), empty_vals, size=ref_weight.shape, dtype=torch.float32
    ).coalesce()
    optimizer.step()
    ref_opt.step()
    assert sparse_opt.state[table.weight]["step"] == ref_opt.state[ref_weight]["step"] == 3
    assert table.weight.grad is None and not table.has_pending_sparse_grad()

    # Step 4: verify PyTorch optimizer step hooks, LRScheduler integration, and
    # that caller-owned sorted CPU grad tensors are never mutated in-place.
    hook_events: list[str] = []
    h_pre = sparse_opt.register_step_pre_hook(lambda _o, _a, _kw: hook_events.append("pre"))
    h_post = sparse_opt.register_step_post_hook(lambda _o, _a, _kw: hook_events.append("post"))
    scheduler = torch.optim.lr_scheduler.LambdaLR(sparse_opt, lambda step: 1.0)
    try:
        caller_ids = torch.tensor([1, 3, 5], dtype=torch.int64)
        caller_vals = torch.ones((3, 16), dtype=torch.float32) * 2.0
        caller_vals_snap = caller_vals.clone()
        table.accumulate_sparse_gradient(caller_ids, caller_vals)
        table.scale_pending_sparse_grad(0.5)
        torch.testing.assert_close(caller_vals, caller_vals_snap, rtol=0.0, atol=0.0)
        optimizer.step()
        scheduler.step()
    finally:
        h_pre.remove()
        h_post.remove()
    assert hook_events == ["pre", "post"]
    assert sparse_opt.state[table.weight]["step"] == 4


def test_host_sparse_step_falls_back_for_legacy_table_without_block_api():
    class _LegacyHostTable(torch.nn.Module):
        """Stub host table implementing only the legacy pending_sparse_grad protocol."""

        uses_host_offload = True
        layer_id = 0
        lookup_mesh = None

        def __init__(self, init_weight: torch.Tensor) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(init_weight.clone())
            self._pending: torch.Tensor | None = None
            self.prepared = 0
            self.refreshed_rows: list[list[int]] = []
            self.completed = 0

        def pending_sparse_grad(self) -> torch.Tensor | None:
            return self._pending

        def reduce_sparse_gradient_across_replicas(self) -> None:
            return None

        def scale_pending_sparse_grad(self, scale: float) -> None:
            if self._pending is not None:
                self._pending = torch.sparse_coo_tensor(
                    self._pending.indices(),
                    self._pending.values() * scale,
                    self._pending.shape,
                ).coalesce()

        def prepare_sparse_optimizer_step(self) -> None:
            self.prepared += 1
            self.weight.grad = self._pending

        def refresh_lookup_storage(self, rows: torch.Tensor) -> None:
            self.refreshed_rows.append(rows.tolist())

        def mark_sparse_step_complete(self) -> None:
            self.completed += 1
            self._pending = None
            self.weight.grad = None

        def clear_sparse_gradient(self) -> None:
            self._pending = None
            self.weight.grad = None

    torch.manual_seed(7)
    init_weight = torch.randn(16, 8, dtype=torch.float32)
    table = _LegacyHostTable(init_weight)
    ref_weight = torch.nn.Parameter(init_weight.clone())
    ref_opt = torch.optim.SparseAdam([ref_weight], lr=0.05, betas=(0.9, 0.95), eps=1e-6)

    model = torch.nn.Module()
    model.add_module("table", table)
    optimizer = host_mod.HostSparseOptimizersContainer.Config(
        implementation="for-loop",
        param_groups=[
            ParamGroupConfig(
                pattern=r"table\.weight$",
                optimizer_name="SparseAdam",
                optimizer_kwargs={"lr": 0.05, "betas": (0.9, 0.95), "eps": 1e-6},
            )
        ],
    ).build(model_parts=[model])

    ids = torch.tensor([2, 7, 11], dtype=torch.int64)
    vals = torch.randn(3, 8, dtype=torch.float32)
    grad = torch.sparse_coo_tensor(ids.unsqueeze(0), vals, size=init_weight.shape).coalesce()
    table._pending = grad
    ref_weight.grad = grad.clone()

    optimizer.step()
    ref_opt.step()

    assert table.prepared == 1
    assert table.refreshed_rows == [[2, 7, 11]]
    assert table.completed == 1
    assert table.weight.grad is None
    torch.testing.assert_close(table.weight, ref_weight, rtol=1e-5, atol=1e-6)


def test_accumulate_cpu_rows_multi_block_hits_slice_once_and_preserve_disjoint_blocks(monkeypatch):
    torch.manual_seed(11)
    table = HostEngramTable.Config(
        vocab_size=64,
        layer_id=0,
        ngram_orders=(2,),
        num_heads=1,
        head_vocab_sizes=(59,),
        embedding_dim=8,
        num_embeddings=64,
        require_token_id_map=False,
        pin_memory=False,
    ).build()
    expected = torch.zeros(64, 8, dtype=torch.float32)

    # Seed 4 disjoint prior blocks: [0..3], [4..7], [8..11], [12..15].
    for block_idx in range(4):
        ids = torch.arange(block_idx * 4, block_idx * 4 + 4, dtype=torch.int64)
        vals = torch.randn(4, 8, dtype=torch.float32)
        table.accumulate_sparse_gradient(ids, vals)
        expected.index_add_(0, ids, vals)
    assert len(table._pending_grad_blocks) == 4

    # Track 2D row slices on u_vals to ensure missed rows are copied at most once.
    selected_row_counts: list[int] = []
    orig_index_select = torch.Tensor.index_select

    def _counting_index_select(self, dim, index):
        if self.ndim == 2 and dim == 0:
            selected_row_counts.append(int(index.numel()))
        return orig_index_select(self, dim, index)

    monkeypatch.setattr(torch.Tensor, "index_select", _counting_index_select)

    # Microbatch hitting 1 row in every prior block plus 10 brand-new missed rows.
    ids_partial = torch.tensor([0, 5, 10, 15, *range(20, 30)], dtype=torch.int64)
    vals_partial = torch.randn(ids_partial.numel(), 8, dtype=torch.float32)
    table.accumulate_sparse_gradient(ids_partial, vals_partial)
    expected.index_add_(0, ids_partial, vals_partial)
    assert len(table._pending_grad_blocks) == 5
    assert table._pending_grad_blocks[-1][0].tolist() == list(range(20, 30))
    # 4 single-row hit selects + 1 final slice for the 10 missed rows (no per-hit miss copies).
    assert selected_row_counts == [1, 1, 1, 1, 10]

    # Microbatch hitting only existing rows across multiple blocks (0 misses -> no new block).
    selected_row_counts.clear()
    ids_full_hit = torch.tensor([1, 6, 11, 20], dtype=torch.int64)
    vals_full_hit = torch.randn(4, 8, dtype=torch.float32)
    table.accumulate_sparse_gradient(ids_full_hit, vals_full_hit)
    expected.index_add_(0, ids_full_hit, vals_full_hit)
    assert len(table._pending_grad_blocks) == 5
    assert selected_row_counts == [1, 1, 1, 1]

    # Microbatch with 0 hits -> zero-copy append when owns_values=True.
    selected_row_counts.clear()
    ids_zero_hit = torch.tensor([40, 41, 42], dtype=torch.int64)
    vals_zero_hit = torch.randn(3, 8, dtype=torch.float32)
    table._accumulate_cpu_rows(ids_zero_hit, vals_zero_hit, owns_values=True)
    expected.index_add_(0, ids_zero_hit, vals_zero_hit)
    assert len(table._pending_grad_blocks) == 6
    assert selected_row_counts == []
    assert table._pending_grad_blocks[-1][1].data_ptr() == vals_zero_hit.data_ptr()

    # Unsorted microbatch with duplicates hitting multiple blocks plus a new miss row.
    selected_row_counts.clear()
    ids_dup = torch.tensor([25, 5, 25, 0, 5, 50, 41], dtype=torch.int64)
    vals_dup = torch.randn(ids_dup.numel(), 8, dtype=torch.float32)
    table.accumulate_sparse_gradient(ids_dup, vals_dup)
    expected.index_add_(0, ids_dup, vals_dup)
    assert len(table._pending_grad_blocks) == 7
    assert table._pending_grad_blocks[-1][0].tolist() == [50]
    assert selected_row_counts == [1, 1, 1, 1, 1]

    # Verify all blocks remain strictly sorted, mutually disjoint, and match dense sum.
    seen: set[int] = set()
    for b_ids, _ in table._pending_grad_blocks:
        b_list = b_ids.tolist()
        assert b_list == sorted(b_list)
        assert not (seen & set(b_list))
        seen.update(b_list)
    torch.testing.assert_close(table.pending_sparse_grad().to_dense(), expected, rtol=1e-5, atol=1e-6)
