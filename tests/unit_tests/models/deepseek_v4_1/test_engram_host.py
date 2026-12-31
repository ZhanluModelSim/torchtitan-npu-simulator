# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Host Engram sparse updates, clipping and checkpoint restoration."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torchtitan.components.optim import AdamW, LRSchedulersContainer

from torchtitan_npu.config import OptimConfig
from torchtitan_npu.extensions.components.gradient_clipping import GradientClippingOptim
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


def test_local_sparse_training_and_checkpoint_match_embedding():
    table = table_config().build()
    with torch.no_grad():
        table.weight.copy_(torch.arange(48).view(12, 4) / 16)
    reference = torch.nn.Embedding.from_pretrained(table.weight.detach().clone(), freeze=False, sparse=True)
    optimizer = torch.optim.SparseAdam([table.weight], lr=0.05)
    ref_optimizer = torch.optim.SparseAdam(reference.parameters(), lr=0.05)
    for step, rows in enumerate(([0, 7, 7, 11], [1, 7, 1], [0, 7, 2])):
        ids = torch.tensor(rows)
        output = table._distributed_lookup(ids)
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


def test_token_forward_microbatch_clipping_and_sparse_adam_match_embedding():
    table = table_config().build()
    table._init_self_buffers(buffer_device=torch.device("cpu"))
    with torch.no_grad():
        table.weight.copy_(torch.arange(48).view(12, 4) / 16)
    initial_weight = table.weight.detach().clone()
    reference = torch.nn.Embedding.from_pretrained(initial_weight.clone(), freeze=False, sparse=True)
    model = torch.nn.Module()
    model.add_module("table", table)
    context = _parallelism_context()
    optim = OptimConfig(
        optimizer=host_mod.HostSparseOptimizersContainer.Config(
            optimizers=[host_mod.SparseAdam.Config(pattern=r"table\.weight$", lr=0.05)]
        ),
        lr_scheduler=LRSchedulersContainer.Config(warmup_steps=0),
    ).build(model_parts=[model], parallelism_context=context, training_steps=2, pp_has_last_stage=True)
    assert isinstance(optim, GradientClippingOptim)
    optimizer = optim.optimizers
    ref_optimizer = torch.optim.SparseAdam(reference.parameters(), lr=0.05, betas=(0.9, 0.95), eps=1e-6)

    for step in range(2):
        for microbatch, tokens in enumerate(([4, 4, 4, 5], [4, 5, 4, 4])):
            ids, positions = torch.tensor(tokens), torch.arange(4)
            row_ids = table.hash(ids, positions)
            output = table(ids, positions)
            expected = reference(row_ids).flatten(1)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            upstream = torch.arange(output.numel()).reshape_as(output).float() / 8 + step + microbatch
            output.backward(upstream)
            expected.backward(upstream)
            pending = table.pending_sparse_grad()
            ref_grad = reference.weight.grad.coalesce()
            assert table.weight.grad is None
            torch.testing.assert_close(pending.indices(), ref_grad.indices(), rtol=0, atol=0)
            torch.testing.assert_close(pending.values(), ref_grad.values(), rtol=0, atol=0)

        expected_norm = ref_grad.values().square().sum().sqrt()
        expected_scale = torch.clamp(1.0 / (expected_norm + 1e-6), max=1.0)
        norm = optim.gradient_clipper.clip_grad_norm_(optim.parameters, 1.0, parallelism_context=context)
        reference.weight.grad = torch.sparse_coo_tensor(
            ref_grad.indices(),
            ref_grad.values() * expected_scale,
            ref_grad.shape,
        ).coalesce()
        torch.testing.assert_close(norm, expected_norm, rtol=0, atol=0)
        torch.testing.assert_close(
            table.pending_sparse_grad().values(),
            reference.weight.grad.values(),
            rtol=0,
            atol=0,
        )
        optimizer.step()
        ref_optimizer.step()
        torch.testing.assert_close(table.weight, reference.weight, rtol=0, atol=0)
        actual_state = optimizer.optimizers[0].state[table.weight]
        expected_state = ref_optimizer.state[reference.weight]
        assert actual_state["step"] == expected_state["step"] == step + 1
        for name in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(actual_state[name], expected_state[name], rtol=0, atol=0)
        untouched = torch.ones(table.num_embeddings, dtype=torch.bool)
        untouched[ref_grad.indices()[0]] = False
        torch.testing.assert_close(table.weight[untouched], initial_weight[untouched], rtol=0, atol=0)
        optimizer.zero_grad(set_to_none=True)
        ref_optimizer.zero_grad(set_to_none=True)
        assert table.pending_sparse_grad() is None and table.weight.grad is None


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
        optimizers=[host_mod.SparseAdam.Config(pattern=r"table\.weight$")],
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


def _parallelism_context():
    return SimpleNamespace(get_optional_mesh=lambda _name: None, pp_enabled=False, ep_enabled=False)


@pytest.mark.parametrize("overflow_source", ["dense", "sparse"])
def test_optimizer_aborts_before_nonfinite_host_gradient_update(overflow_source):
    table = _host_table_config().build()
    with torch.no_grad():
        table.weight.copy_(_ramp(table.num_embeddings) / 128)
    values = torch.zeros(1, _DIM)
    values[0, 0] = 3e32 if overflow_source == "sparse" else 4.0
    table.accumulate_sparse_gradient(torch.tensor([0]), values)
    model = torch.nn.Module()
    model.add_module("table", table)
    dense = torch.nn.Parameter(torch.ones(2))
    model.register_parameter("dense", dense)
    dense.grad = torch.tensor([3e32 if overflow_source == "dense" else 3.0, 1.0])
    original_table = table.weight.detach().clone()
    optim = OptimConfig(
        optimizer=host_mod.HostSparseOptimizersContainer.Config(
            optimizers=[
                host_mod.SparseAdam.Config(pattern=r"table\.weight$", lr=0.05),
                AdamW.Config(pattern=r".*", lr=0.1, fused=False),
            ]
        ),
        lr_scheduler=LRSchedulersContainer.Config(warmup_steps=0),
    ).build(model_parts=[model], parallelism_context=_parallelism_context(), training_steps=2, pp_has_last_stage=True)
    assert isinstance(optim, GradientClippingOptim)

    with pytest.raises(RuntimeError, match=r"nonfinite .* gradient norm; optimizer update aborted"):
        optim.step(torch.tensor(1.0), current_step=1)

    assert torch.isfinite(dense.grad).all()
    torch.testing.assert_close(dense, torch.ones(2), rtol=0, atol=0)
    torch.testing.assert_close(table.weight, original_table, rtol=0, atol=0)
    torch.testing.assert_close(table.pending_sparse_grad().values(), values, rtol=0, atol=0)
    assert table.weight.grad is None


def test_lora_host_table_accepts_folded_parent_keywords_without_frozen_autograd():
    table = HostEngramTable.Config(
        vocab_size=16,
        layer_id=0,
        ngram_orders=(2,),
        num_heads=1,
        head_vocab_sizes=(11,),
        embedding_dim=4,
        num_embeddings=12,
        require_token_id_map=False,
        pin_memory=False,
    ).build()
    table._init_self_buffers(buffer_device=torch.device("cpu"))
    with torch.no_grad():
        table.weight.copy_(torch.arange(48).view(12, 4) / 16)
    table.weight.requires_grad_(False)
    tokens, positions = torch.tensor([3, 4, 3, 4]), torch.arange(4)

    output = table(input_ids_T=tokens, positions_T=positions)

    expected = table.weight[table.hash(tokens, positions)].flatten(1)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert not output.requires_grad


@pytest.mark.parametrize(
    ("max_norm", "grad_scale"),
    [(0.0, 1.0), (1e-42, 1e6)],
    ids=["max_norm_zero", "dense_coef_underflow"],
)
def test_host_sparse_clip_zero_dense_coef_zeros_grads_without_nan(max_norm, grad_scale):
    table = HostEngramTable(_host_table_config())
    values = torch.zeros(1, _DIM)
    values[0, 0] = 4.0 * grad_scale
    table.accumulate_sparse_gradient(torch.tensor([0]), values)
    model = torch.nn.Module()
    model.add_module("table", table)
    dense = torch.nn.Parameter(torch.zeros(1))
    model.register_parameter("dense", dense)
    dense.grad = torch.tensor([3.0 * grad_scale])

    optim = OptimConfig(
        optimizer=host_mod.HostSparseOptimizersContainer.Config(
            optimizers=[
                host_mod.SparseAdam.Config(pattern=r"table\.weight$", lr=0.05),
                AdamW.Config(pattern=r".*", lr=0.1, fused=False),
            ]
        ),
        lr_scheduler=LRSchedulersContainer.Config(warmup_steps=0),
        max_norm=max_norm,
    ).build(
        model_parts=[model],
        parallelism_context=_parallelism_context(),
        training_steps=2,
        pp_has_last_stage=True,
    )
    assert isinstance(optim, GradientClippingOptim)

    # Independent expected values from PyTorch's dense clipper on combined parameters.
    ref_dense = torch.nn.Parameter(torch.zeros(1))
    ref_dense.grad = torch.tensor([3.0 * grad_scale])
    ref_sparse = torch.nn.Parameter(torch.zeros_like(values))
    ref_sparse.grad = values.clone()
    expected_norm = torch.nn.utils.clip_grad_norm_([ref_dense, ref_sparse], max_norm, foreach=True)

    norm = optim.gradient_clipper.clip_grad_norm_(
        optim.parameters, max_norm, parallelism_context=_parallelism_context()
    )

    assert torch.isfinite(norm)
    torch.testing.assert_close(norm, expected_norm)
    assert torch.isfinite(dense.grad).all()
    torch.testing.assert_close(dense.grad, ref_dense.grad, rtol=0, atol=0)
    pending = table.pending_sparse_grad()
    assert pending is not None
    assert torch.isfinite(pending.values()).all()
    torch.testing.assert_close(pending.values(), ref_sparse.grad, rtol=0, atol=0)


def test_host_sparse_clip_positive_max_norm_preserves_correction(monkeypatch):
    table = HostEngramTable(_host_table_config())
    values = torch.zeros(1, _DIM)
    values[0, 0] = 4.0
    table.accumulate_sparse_gradient(torch.tensor([0]), values)
    model = torch.nn.Module()
    model.add_module("table", table)
    dense = torch.nn.Parameter(torch.zeros(1))
    model.register_parameter("dense", dense)
    dense.grad = torch.tensor([3.0])

    max_norm = 1.0
    optim = OptimConfig(
        optimizer=host_mod.HostSparseOptimizersContainer.Config(
            optimizers=[
                host_mod.SparseAdam.Config(pattern=r"table\.weight$", lr=0.05),
                AdamW.Config(pattern=r".*", lr=0.1, fused=False),
            ]
        ),
        lr_scheduler=LRSchedulersContainer.Config(warmup_steps=0),
        max_norm=max_norm,
    ).build(
        model_parts=[model],
        parallelism_context=_parallelism_context(),
        training_steps=2,
        pp_has_last_stage=True,
    )
    assert isinstance(optim, GradientClippingOptim)
    assert isinstance(optim.optimizers, host_mod.HostSparseOptimizersContainer)

    recorded_corrections: list[float] = []
    original_scale = optim.optimizers._scale_dense_gradients

    def record_scale(parameters, correction: float) -> None:
        recorded_corrections.append(correction)
        original_scale(parameters, correction)

    monkeypatch.setattr(optim.optimizers, "_scale_dense_gradients", record_scale)

    norm = optim.gradient_clipper.clip_grad_norm_(
        optim.parameters, max_norm, parallelism_context=_parallelism_context()
    )

    # Original formula before the zero-guard: float(total_coef / dense_coef).
    dense_norm_ref = torch.tensor(3.0, dtype=torch.float32)
    total_norm_ref = torch.tensor(5.0, dtype=torch.float32)
    dense_coef_ref = torch.clamp(max_norm / (dense_norm_ref + 1e-6), max=1.0)
    total_coef_ref = torch.clamp(max_norm / (total_norm_ref + 1e-6), max=1.0)
    expected_correction = float(total_coef_ref / dense_coef_ref)

    assert recorded_corrections == [expected_correction]
    assert norm.item() == pytest.approx(5.0)
    assert dense.grad.item() == pytest.approx(0.6, rel=1e-5)
    pending = table.pending_sparse_grad()
    assert pending is not None
    assert pending.values()[0, 0].item() == pytest.approx(0.8, rel=1e-5)


def test_materialize_missing_adam_state_skips_empty_param_group():
    p = torch.nn.Parameter(torch.ones(2, 3))
    optimizer = torch.optim.AdamW([p])
    optimizer.param_groups = [{"params": [], "fused": True, "capturable": True}, {"params": [p]}]

    host_mod._materialize_missing_adam_state(optimizer)

    state = optimizer.state[p]
    assert set(state) == {"step", "exp_avg", "exp_avg_sq"}
    assert state["step"].shape == ()
    assert state["step"].dtype == torch.float32
    assert state["step"].item() == 0.0
    torch.testing.assert_close(state["exp_avg"], torch.zeros_like(p), rtol=0, atol=0)
    torch.testing.assert_close(state["exp_avg_sq"], torch.zeros_like(p), rtol=0, atol=0)


def test_disjoint_block_accum_and_chunked_sparse_adam_match_reference(monkeypatch):
    with torch.random.fork_rng(devices=[]):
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
            optimizers=[
                host_mod.SparseAdam.Config(
                    pattern=r"table\.weight$",
                    lr=0.05,
                    betas=(0.9, 0.95),
                    eps=1e-6,
                )
            ],
        ).build(model_parts=[model])
        sparse_opt = optimizer.optimizers[0]
        assert type(sparse_opt) is host_mod.SparseAdam
        monkeypatch.setattr(host_mod, "_MAX_CHUNK_ROWS", 3)

        # Step 1 & 2: multi-microbatch accumulation with overlapping & disjoint rows + clipping
        for _step_idx in range(2):
            ref_pending = None
            for _mb in range(4):
                ids = torch.randint(0, 32, (10,), dtype=torch.int64)
                vals = torch.randn(10, 16, dtype=torch.float32)
                table.accumulate_sparse_gradient(ids, vals)
                sg = torch.sparse_coo_tensor(
                    ids.unsqueeze(0), vals, size=ref_weight.shape, dtype=torch.float32, check_invariants=False
                ).coalesce()
                ref_pending = sg if ref_pending is None else (ref_pending + sg).coalesce()
            # Accumulating blocks must not eagerly materialize the COO buffer.
            assert table._host_buffers()._raw_get("_pending_sparse_grad") is None
            torch.testing.assert_close(
                table.pending_sparse_grad_squared_norm(),
                ref_pending.values().pow(2).sum(),
                rtol=1e-5,
                atol=1e-6,
            )
            assert table._host_buffers()._raw_get("_pending_sparse_grad") is None
            torch.testing.assert_close(
                table.pending_sparse_grad().to_dense(), ref_pending.to_dense(), rtol=1e-5, atol=1e-6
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
                sparse_opt.state[table.weight]["exp_avg_sq"],
                ref_opt.state[ref_weight]["exp_avg_sq"],
                rtol=1e-5,
                atol=1e-6,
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

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        init_weight = torch.randn(16, 8, dtype=torch.float32)
        table = _LegacyHostTable(init_weight)
        ref_weight = torch.nn.Parameter(init_weight.clone())
        ref_opt = torch.optim.SparseAdam([ref_weight], lr=0.05, betas=(0.9, 0.95), eps=1e-6)

        model = torch.nn.Module()
        model.add_module("table", table)
        optimizer = host_mod.HostSparseOptimizersContainer.Config(
            optimizers=[
                host_mod.SparseAdam.Config(
                    pattern=r"table\.weight$",
                    lr=0.05,
                    betas=(0.9, 0.95),
                    eps=1e-6,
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
    with torch.random.fork_rng(devices=[]):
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


def test_graph_calibration_isolates_same_row_hits_without_mutating_saved_blocks():
    table = table_config().build()
    table.accumulate_sparse_gradient(torch.tensor([1, 3]), torch.ones(2, 4))
    with table.graph_trainer_calibration_context():
        # Hitting an already-accumulated row must not mutate the saved block in place.
        table.accumulate_sparse_gradient(torch.tensor([1, 5]), torch.full((2, 4), 7.0))
        assert table._host_buffers()._raw_get("_pending_sparse_grad") is None
    assert table._host_buffers()._raw_get("_pending_sparse_grad") is None
    pending = table.pending_sparse_grad()
    assert pending is not None
    torch.testing.assert_close(pending.indices(), torch.tensor([[1, 3]]), rtol=0, atol=0)
    torch.testing.assert_close(pending.values(), torch.ones(2, 4), rtol=0, atol=0)


def test_restore_normalizes_sparse_rows_for_read_clip_and_legacy_step():
    table = table_config().build()
    values = torch.tensor([[1, 0, 0, 0], [2, 0, 0, 0], [0, 4, 0, 0]], dtype=torch.float64)
    incoming = torch.sparse_coo_tensor(torch.tensor([[1, 1, 3]]), values, table.weight.shape)
    table._buffers["_pending_sparse_grad"] = incoming
    pending = table.pending_sparse_grad()
    assert pending.is_coalesced() and pending.device.type == "cpu" and pending.dtype == torch.float32
    torch.testing.assert_close(pending.indices(), torch.tensor([[1, 3]]))
    torch.testing.assert_close(pending.values(), torch.tensor([[3.0, 0, 0, 0], [0, 4.0, 0, 0]]))
    assert table.pending_sparse_grad_squared_norm() == 25
    table.scale_pending_sparse_grad(0.5)
    table.prepare_sparse_optimizer_step()
    torch.testing.assert_close(table.weight.grad.to_dense(), incoming.float().to_dense() * 0.5)
    assert table.pending_sparse_grad_squared_norm() == 6.25
    for bad in (torch.zeros_like(table.weight), torch.ones(12, 4).to_sparse(), torch.ones(3, 4).to_sparse(1)):
        with pytest.raises(ValueError, match="row-sparse COO"):
            table._buffers["_pending_sparse_grad"] = bad
    assert table.pending_sparse_grad_squared_norm() == 6.25
    table._buffers["_pending_sparse_grad"] = None
    assert not table.has_pending_sparse_grad()


def test_host_checkpoint_skips_pending_rows_but_replay_can_read_them():
    table = table_config().build()
    for row in (1, 3):
        table.accumulate_sparse_gradient(torch.tensor([row]), torch.full((1, 4), float(row)))
    snapshot = table.state_dict()
    assert "_pending_sparse_grad" not in snapshot
    assert table._host_buffers()._raw_get("_pending_sparse_grad") is None
    table.load_state_dict(snapshot)
    assert table._host_buffers()._raw_get("_pending_sparse_grad") is None
    pending = dict(table._buffers.items())["_pending_sparse_grad"]
    torch.testing.assert_close(pending.indices(), torch.tensor([[1, 3]]))
    torch.testing.assert_close(pending.values(), torch.tensor([[1.0] * 4, [3.0] * 4]))


def _sparse_container(model):
    return host_mod.HostSparseOptimizersContainer.Config(
        optimizers=[host_mod.SparseAdam.Config(pattern=r".*weight$", lr=0.05)]
    ).build(model_parts=[model])


def test_custom_sparse_adam_keeps_its_own_step():
    class CustomSparseAdam(torch.optim.SparseAdam):
        def step(self, closure=None):
            self.calls += 1
            return super().step(closure)

    table = table_config().build()
    table.weight.detach().zero_()
    container = _sparse_container(table)
    custom = CustomSparseAdam([table.weight], lr=0.05)
    custom.calls = 0
    container.optimizers[0] = custom
    table.accumulate_sparse_gradient(torch.tensor([3]), torch.ones(1, 4))
    container.step()
    assert custom.calls == 1
    assert custom.state[table.weight]["step"] == 1
    torch.testing.assert_close(table.weight[3], torch.full((4,), -0.05))
    assert table.weight.grad is None


@pytest.mark.parametrize("limit", [1, 3, 4, 5], ids=["single", "tail", "exact", "short"])
def test_host_chunks_release_storage_and_update_only_once(monkeypatch, limit):
    monkeypatch.setattr(host_mod, "_MAX_CHUNK_ROWS", limit)
    first, second = table_config().build(), table_config().build()
    model = torch.nn.ModuleList([first, second])
    container = _sparse_container(model)
    for table in model:
        table.weight.detach().zero_()
        table.accumulate_sparse_gradient(torch.arange(4), torch.ones(4, 4))
    first_storage = StorageWeakRef(first._pending_grad_blocks[0][1].untyped_storage())
    observed = []
    original = torch.zeros_like

    def observe_moment(param, *args, **kwargs):
        if param is second.weight:
            observed.append(first_storage.expired())
        return original(param, *args, **kwargs)

    monkeypatch.setattr(torch, "zeros_like", observe_moment)
    container.step()
    assert observed == [True, True]
    for table in model:
        assert container.optimizers[0].state[table.weight]["step"] == 1
        torch.testing.assert_close(table.weight[:4], torch.full((4, 4), -0.05))
        assert torch.count_nonzero(table.weight[4:]) == 0


def test_sparse_adam_budget_scales_with_embedding_dim():
    for width, rows in [(128, 32768), (256, 32768), (1024, 8192), (2048, 4096)]:
        assert host_mod._sparse_adam_chunk_rows(torch.empty(1, width)) == rows


def test_sparse_failed_update_unbinds_and_preserves_unvisited_table(monkeypatch):
    first, second = table_config().build(), table_config().build()
    container = _sparse_container(torch.nn.ModuleList([first, second]))
    for table in (first, second):
        table.weight.detach().zero_()
        table.accumulate_sparse_gradient(torch.tensor([1]), torch.ones(1, 4))

    def fail_refresh(rows):
        raise RuntimeError("refresh failed")

    monkeypatch.setattr(first, "refresh_lookup_storage", fail_refresh)
    with pytest.raises(RuntimeError, match="refresh failed"):
        container.step()
    assert not container.optimizers[0]._bound_host_tables
    assert second.has_pending_sparse_grad()
    assert torch.count_nonzero(second.weight) == 0
    container.zero_grad()
    assert not second.has_pending_sparse_grad()


def test_mixed_host_and_native_sparse_parameters_dispatch_hooks_once():
    model = torch.nn.Module()
    model.table = table_config().build()
    model.other = torch.nn.Embedding(12, 4, sparse=True)
    for param in model.parameters():
        param.detach().zero_()
    container = _sparse_container(model)
    opt = container.optimizers[0]
    calls = []
    opt.register_step_pre_hook(lambda *_: calls.append("pre"))
    opt.register_step_post_hook(lambda *_: calls.append("post"))
    model.table.accumulate_sparse_gradient(torch.tensor([1]), torch.ones(1, 4))
    model.other(torch.tensor([2])).sum().backward()
    container.step()
    assert calls == ["pre", "post"]
    for param, changed in [(model.table.weight, 1), (model.other.weight, 2)]:
        expected = torch.zeros_like(param)
        expected[changed].fill_(-0.05)
        torch.testing.assert_close(param, expected)
        assert opt.state[param]["step"] == 1

    container.zero_grad()
    model.other(torch.tensor([3])).sum().backward()
    result = opt.step(lambda: 0.25)
    assert result == 0.25
    assert calls == ["pre", "post", "pre", "post"]
    assert opt.state[model.table.weight]["step"] == 1
    assert opt.state[model.other.weight]["step"] == 2
