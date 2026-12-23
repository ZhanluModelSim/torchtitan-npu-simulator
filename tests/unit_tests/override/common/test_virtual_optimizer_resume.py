# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise swap-backed optimizer state through the normal DCP entry points."""

import copy
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from torchtitan.components.optimizer import default_adamw

from torchtitan_npu.override.common import optimizer as common_optimizer

pytestmark = pytest.mark.cpu


class _ProjectionModel(nn.Module):
    """A text projection, normalization vector, and conditionally used head."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 4, bias=False)
        self.norm = nn.LayerNorm(4)
        self.conditional = nn.Linear(4, 3, bias=False)
        generator = torch.Generator().manual_seed(917)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) / 4)

    def forward(self, tokens, *, use_conditional):
        hidden = self.norm(self.projection(tokens))
        return self.conditional(hidden) if use_conditional else hidden


def _config(*, virtual, amsgrad):
    config = default_adamw(lr=0.005, weight_decay=0.02, amsgrad=amsgrad)
    config.implementation = "for-loop"
    return common_optimizer.virtual(config) if virtual else config


@pytest.fixture
def allocations(monkeypatch):
    """Replace only the NPU allocator so stock CPU AdamW and DCP do the math."""
    created = []

    def allocate(size, *, dtype, device):
        state = torch.empty(size, dtype=dtype, device=device)
        created.append(state)
        return state

    monkeypatch.setattr(common_optimizer.torch_npu, "empty_with_swapped_memory", allocate)
    return created


def _step(model, optimizers, index, *, use_conditional):
    optimizers.zero_grad(set_to_none=True)
    tokens = torch.tensor([[0.5, -0.125, 0.875], [0.1, -0.7, 0.3]]) + index / 10
    output = model(tokens, use_conditional=use_conditional)
    loss = (output - 0.2).square().mean()
    loss.backward()
    optimizers.step()
    return loss.detach()


def _assert_same_weights(left, right):
    for name, value in left.state_dict().items():
        torch.testing.assert_close(value, right.state_dict()[name], atol=0, rtol=0)


def _assert_same_optimizer_states(left_model, left, right_model, right):
    paired_parameters = zip(left_model.named_parameters(), right_model.named_parameters(), strict=True)
    for (name, lhs), (other_name, rhs) in paired_parameters:
        assert name == other_name
        lhs_state = left.optimizers[0].state.get(lhs, {})
        rhs_state = right.optimizers[0].state.get(rhs, {})
        assert lhs_state.keys() == rhs_state.keys()
        for field, tensor in lhs_state.items():
            torch.testing.assert_close(tensor, rhs_state[field], atol=0, rtol=0)


@pytest.mark.parametrize("amsgrad", [False, True])
def test_virtual_updates_match_plain_adamw(allocations, amsgrad):
    model = _ProjectionModel()
    reference = copy.deepcopy(model)
    virtual = _config(virtual=True, amsgrad=amsgrad).build(model_parts=[model])
    plain = _config(virtual=False, amsgrad=amsgrad).build(model_parts=[reference])
    assert isinstance(virtual, common_optimizer.VirtualOptimizersContainer)
    states_per_tensor = 3 if amsgrad else 2

    for index, conditional in enumerate((False, False, True, False, True)):
        actual = _step(model, virtual, index, use_conditional=conditional)
        expected = _step(reference, plain, index, use_conditional=conditional)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        _assert_same_weights(model, reference)
        _assert_same_optimizer_states(model, virtual, reference, plain)
        # A late gradient allocates moments once. A subsequent step with no
        # gradient must retain those moments for the next supervised batch.
        expected_parameters = 3 if index < 2 else 4
        assert len(allocations) == states_per_tensor * expected_parameters


@pytest.mark.parametrize("amsgrad", [False, True])
@pytest.mark.parametrize("save_after", [1, 3])
def test_virtual_dcp_resumes_with_the_same_weights_and_moments(tmp_path, allocations, amsgrad, save_after):
    model = _ProjectionModel()
    config = _config(virtual=True, amsgrad=amsgrad)
    live = config.build(model_parts=[model])
    uses_head = (False, True, False, True, False, True)

    for index in range(save_after):
        _step(model, live, index, use_conditional=uses_head[index])

    checkpoint = tmp_path / "step"
    dcp.save({"model": model.state_dict(), "optimizer": live.state_dict()}, checkpoint_id=checkpoint)

    restored_model = _ProjectionModel()
    restored = config.build(model_parts=[restored_model])
    states = {"model": restored_model.state_dict(), "optimizer": restored.state_dict()}
    # DCP loads into template states. Remember the swap-backed destinations
    # before calling load_state_dict to catch replacing those tensors.
    destinations = {
        (name, key): tensor
        for name, parameter in restored_model.named_parameters()
        for key, tensor in restored.optimizers[0].state[parameter].items()
        if key != "step"
    }
    dcp.load(states, checkpoint_id=checkpoint)
    restored_model.load_state_dict(states["model"])
    restored.load_state_dict(states["optimizer"])

    _assert_same_weights(model, restored_model)
    _assert_same_optimizer_states(model, live, restored_model, restored)
    for name, parameter in restored_model.named_parameters():
        for key, tensor in restored.optimizers[0].state[parameter].items():
            if key != "step":
                assert tensor is destinations[name, key]

    for index in range(save_after, len(uses_head)):
        torch.testing.assert_close(
            _step(model, live, index, use_conditional=uses_head[index]),
            _step(restored_model, restored, index, use_conditional=uses_head[index]),
            atol=0,
            rtol=0,
        )
    _assert_same_weights(model, restored_model)
    _assert_same_optimizer_states(model, live, restored_model, restored)


def test_checkpoint_includes_unused_parameter_without_counting_an_update(allocations):
    model = _ProjectionModel()
    config = _config(virtual=True, amsgrad=True)
    optimizer = config.build(model_parts=[model])
    unused = model.conditional.weight
    _step(model, optimizer, 0, use_conditional=False)
    assert unused not in optimizer.optimizers[0].state
    before = unused.detach().clone()

    optimizer.state_dict()

    state = optimizer.optimizers[0].state[unused]
    assert state["step"].item() == 0
    for field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        assert torch.count_nonzero(state[field]) == 0
        assert state[field].shape == unused.shape
    torch.testing.assert_close(unused, before, atol=0, rtol=0)
    count = len(allocations)
    optimizer.state_dict()
    assert len(allocations) == count


def test_loading_ordinary_adamw_state_preserves_virtual_destinations(allocations):
    source = _ProjectionModel()
    plain = _config(virtual=False, amsgrad=False).build(model_parts=[source])
    _step(source, plain, 0, use_conditional=True)
    fresh = copy.deepcopy(source)
    virtual = _config(virtual=True, amsgrad=False).build(model_parts=[fresh])
    virtual.state_dict()
    initial = {id(tensor) for tensor in allocations}

    virtual.load_state_dict(copy.deepcopy(plain.state_dict()))

    _assert_same_optimizer_states(source, plain, fresh, virtual)
    for parameter in fresh.parameters():
        for key in ("exp_avg", "exp_avg_sq"):
            assert id(virtual.optimizers[0].state[parameter][key]) in initial
    _step(source, plain, 1, use_conditional=True)
    _step(fresh, virtual, 1, use_conditional=True)
    _assert_same_weights(source, fresh)


class _ShardedProjection(nn.Module):
    def __init__(self, mesh):
        super().__init__()
        matrix = torch.arange(10, dtype=torch.float32).reshape(5, 2).div(8)
        head = torch.tensor([[0.25, -0.5]])
        self.matrix = nn.Parameter(distribute_tensor(matrix, mesh, [Shard(0)]))
        self.head = nn.Parameter(distribute_tensor(head, mesh, [Shard(0)]))


def _sharded_step(model, optimizer, *, train_head, index):
    optimizer.zero_grad(set_to_none=True)
    for name, parameter in model.named_parameters():
        if name == "head" and not train_head:
            assert parameter.grad is None
            continue
        # Supply repeatable gradients directly to cover optimizer and state
        # movement without depending on a distributed forward implementation.
        parameter.grad = torch.full_like(parameter, (index + 1) / 16)
    optimizer.step()


def _local_moments(optimizer, model):
    for name, parameter in model.named_parameters():
        state = optimizer.optimizers[0].state[parameter]
        for field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            value = state[field]
            assert isinstance(value, DTensor)
            assert value.placements == parameter.placements
            assert value.device_mesh is parameter.device_mesh
            assert value.shape == parameter.shape
            local = value.to_local()
            assert local.shape == parameter.to_local().shape
            assert local.dtype == parameter.dtype
            yield (name, field), value, local


def _assert_sharded_weights_and_state(actual_model, actual, expected_model, expected):
    actual_parameters = dict(actual_model.named_parameters())
    expected_parameters = dict(expected_model.named_parameters())
    assert actual_parameters.keys() == expected_parameters.keys()
    for name, parameter in actual_parameters.items():
        other = expected_parameters[name]
        torch.testing.assert_close(parameter.to_local(), other.to_local(), atol=0, rtol=0)
        state = actual.optimizers[0].state[parameter]
        reference_state = expected.optimizers[0].state[other]
        torch.testing.assert_close(state["step"], reference_state["step"], atol=0, rtol=0)
    actual_moments = {key: local for key, _, local in _local_moments(actual, actual_model)}
    expected_moments = {key: local for key, _, local in _local_moments(expected, expected_model)}
    assert actual_moments.keys() == expected_moments.keys()
    for key, local in actual_moments.items():
        torch.testing.assert_close(local, expected_moments[key], atol=0, rtol=0)


def _check_sharded_restore(mesh, checkpoint, created):
    model = _ShardedProjection(mesh)
    config = _config(virtual=True, amsgrad=True)
    live = config.build(model_parts=[model])
    _sharded_step(model, live, train_head=False, index=0)
    head_state = live.optimizers[0].state
    assert model.head not in head_state

    # The checkpoint initializer must create the unused tensor's state on
    # both ranks even though its second rank owns an empty parameter shard.
    snapshot = {"model": model.state_dict(), "optimizer": live.state_dict()}
    assert head_state[model.head]["step"].item() == 0
    dcp.save(snapshot, checkpoint_id=checkpoint)

    loaded_model = _ShardedProjection(mesh)
    restored = config.build(model_parts=[loaded_model])
    load_template = {"model": loaded_model.state_dict(), "optimizer": restored.state_dict()}
    destinations = {key: value for key, value, _ in _local_moments(restored, loaded_model)}
    after_initialization = len(created)
    dcp.load(load_template, checkpoint_id=checkpoint)
    loaded_model.load_state_dict(load_template["model"])
    restored.load_state_dict(load_template["optimizer"])

    _assert_sharded_weights_and_state(loaded_model, restored, model, live)
    for key, destination, local in _local_moments(restored, loaded_model):
        assert destination is destinations[key]
        if key[0] == "head":
            assert bool(local.numel()) == (mesh.get_local_rank() == 0)

    for index in (1, 2):
        _sharded_step(model, live, train_head=True, index=index)
        _sharded_step(loaded_model, restored, train_head=True, index=index)
        _assert_sharded_weights_and_state(loaded_model, restored, model, live)
    assert len(created) == after_initialization
    for parameter in loaded_model.parameters():
        counter = restored.optimizers[0].state[parameter]["step"]
        assert counter.item() == (2 if parameter is loaded_model.head else 3)


def _restore_worker(rank, rendezvous, checkpoint):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=45))
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("fsdp",))
        created = []

        def allocate(size, *, dtype, device):
            result = torch.empty(size, dtype=dtype, device=device)
            assert result.numel() > 0, "The swap allocator cannot materialize an empty shard"
            created.append(result)
            return result

        with patch.object(common_optimizer.torch_npu, "empty_with_swapped_memory", side_effect=allocate):
            _check_sharded_restore(mesh, checkpoint, created)
        assert len(created) == (12 if rank == 0 else 6)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires a CPU Gloo process group")
def test_virtual_dcp_restores_uneven_and_empty_fsdp_shards(tmp_path):
    torch.multiprocessing.spawn(
        _restore_worker,
        args=((tmp_path / "optimizer-rendezvous").as_uri(), tmp_path / "checkpoint"),
        nprocs=2,
        join=True,
    )
