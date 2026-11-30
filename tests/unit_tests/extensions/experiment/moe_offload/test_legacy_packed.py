# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.nn import functional as F
from torchtitan.components.checkpointer.base import ModelWrapper
from torchtitan.components.optim import AdamW
from torchtitan.models.common.linear import Linear

from tests.unit_tests.override.common.test_swap_optimizer import _patch_fake_swap_runtime
from torchtitan_npu.config.configs import OptimizerConfig
from torchtitan_npu.extensions.experiment.moe_offload.legacy_adapter import independent_gate_up_class
from torchtitan_npu.models.common.deepseek_lora import DeepSeekPEFTAdapter
from torchtitan_npu.models.deepseek_v4_1.legacy_packed_checkpoint import (
    LegacyPackedCheckpoint,
    _ExpertShardPlanner,
    restore_legacy_states,
    source_names,
)
from torchtitan_npu.models.deepseek_v4_1.packed_checkpoint import PackedExpertCheckpoint
from torchtitan_npu.override.common.fp32_master_adamw import novaswap
from torchtitan_npu.override.common.optimizer import make_checkpointable_view
from torchtitan_npu_recipes.models.deepseek_v4_1 import deepseek_v4_1_flash_text_lora_legacy_packed


def test_historical_recipe_factor_shapes_and_targets():
    cfg = deepseek_v4_1_flash_text_lora_legacy_packed()
    with torch.device("meta"):
        model = cfg.model.build()
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert len(trainable) == 40 * 20
    assert len({old for name in trainable for old in source_names(name)}) == 40 * 21
    layer = model.layers["0"]
    assert hasattr(layer.feed_forward.shared_experts.w13.lora_a, "__getitem__")
    assert layer.feed_forward.shared_experts.w13.lora_a[0].weight.shape == (64, 5120)
    assert layer.feed_forward.shared_experts.w13.lora_b[1].weight.shape == (2304, 64)
    assert layer.attention.wo_a.lora_b.weight.shape == (8192, 64)
    assert cfg.training.dtype == "bfloat16"
    assert cfg.optim.optimizer.optimizers[0].lr == 1e-7


def test_independent_gate_up_matches_two_linears_and_gradients():
    torch.manual_seed(22)
    config = independent_gate_up_class(Linear).Config(in_features=6, out_features=4, num_linears=2, rank=2, alpha=4)
    model = config.build().double()
    for param in model.parameters():
        nn.init.normal_(param)
    x = torch.randn(3, 6, dtype=torch.float64, requires_grad=True)
    got = model(x)
    operands = [x, *model.lora_a.parameters(), *model.lora_b.parameters()]
    expected = torch.stack(
        [
            F.linear(x, model.weight[i]) + 2 * F.linear(F.linear(x, model.lora_a[i].weight), model.lora_b[i].weight)
            for i in (0, 1)
        ],
        dim=-2,
    )
    torch.testing.assert_close(got, expected)
    root = "layers.0.feed_forward.shared_experts.w13"

    class Exporter(DeepSeekPEFTAdapter):
        def __init__(self):
            self._lora_configs = {root: config}

    exporter = Exporter()
    exported = exporter.to_peft({f"{root}.{n}": p for n, p in model.state_dict().items()})
    for i, proj in enumerate(("gate_proj", "up_proj")):
        key = f"base_model.model.model.layers.0.mlp.shared_experts.{proj}"
        torch.testing.assert_close(exported[f"{key}.lora_A.weight"], model.lora_a[i].weight)
        torch.testing.assert_close(exported[f"{key}.lora_B.weight"], model.lora_b[i].weight)
    grad = torch.randn_like(got)
    torch.testing.assert_close(torch.autograd.grad(got, operands, grad), torch.autograd.grad(expected, operands, grad))


class Progress(dict):
    def state_dict(self):
        return dict(self)

    def load_state_dict(self, state_dict):
        self.update(state_dict)


def tiny_model(names):
    model = nn.Module()
    for name, shape in names.items():
        *path, leaf = name.split(".")
        parent = model
        for key in path:
            if not hasattr(parent, key):
                parent.add_module(key, nn.Module())
            parent = parent.get_submodule(key)
        parent.register_parameter(leaf, nn.Parameter(torch.randn(shape, dtype=torch.bfloat16)))
    return model


def make_optimizer(model):
    cfg = novaswap(OptimizerConfig(optimizers=[AdamW.Config(pattern=r".*", lr=0.003)]))
    return cfg.build(model_parts=[model])


def _check_legacy_state(original, target, orig_opt, target_opt, *, after_step):
    historical, native = orig_opt.state_dict(), target_opt.state_dict()
    for name, param in target.named_parameters():
        sources = source_names(name)
        expected = [original.get_parameter(src_name) for src_name in sources]
        torch.testing.assert_close(
            param, expected[0] if len(sources) == 1 else torch.stack(expected, dim=1), rtol=0, atol=0
        )
        for field in ("fp32_master", "exp_avg", "exp_avg_sq", "step"):
            previous = [historical[f"state.{s}.{field}"] for s in sources]
            expected = previous[0] if len(sources) == 1 or field == "step" else torch.stack(previous, dim=1)
            # Packed and separate AdamW updates can round the squared moment differently.
            rounded = after_step and len(sources) > 1 and field == "exp_avg_sq"
            rtol = torch.finfo(expected.dtype).eps if rounded else 0
            torch.testing.assert_close(native[f"state.{name}.{field}"], expected, rtol=rtol, atol=0)


@pytest.mark.parametrize("mismatch", [None, "cursor_order", "step", "group"])
def test_legacy_dcp_continuation(tmp_path, mismatch, monkeypatch):
    _patch_fake_swap_runtime(monkeypatch)
    torch.manual_seed(141)
    prefix = "layers.0."
    src = prefix + "moe.routed_experts.inner_experts."
    dst = prefix + "feed_forward.routed_experts."
    shared = prefix + "moe.shared_experts."
    old_shapes = {
        src + "w13_lora_a": (3, 2, 6),
        src + "w1_lora_b": (3, 4, 2),
        src + "w3_lora_b": (3, 4, 2),
        shared + "w1.lora_a.weight": (2, 6),
        shared + "w3.lora_a.weight": (2, 6),
    }
    new_shapes = {
        dst + "w13.lora_a.weight": (3, 2, 6),
        dst + "w13.lora_b.weight": (3, 2, 4, 2),
        prefix + "feed_forward.shared_experts.w13.lora_a.0.weight": (2, 6),
        prefix + "feed_forward.shared_experts.w13.lora_a.1.weight": (2, 6),
    }
    original, target = tiny_model(old_shapes), tiny_model(new_shapes)
    orig_opt, target_opt = make_optimizer(original), make_optimizer(target)
    for p in original.parameters():
        p.grad = torch.randn_like(p)
    orig_opt.step()
    opt_state = orig_opt.state_dict()
    if mismatch == "step":
        opt_state[f"state.{src}w3_lora_b.step"] = torch.tensor(10.0)
    if mismatch == "group":
        opt_state[f"param_groups.{shared}w3.lora_a.weight.lr"] = 0.2
    progress = {
        "train_state": Progress(step=1030, ntokens_seen=20480),
        "lr_scheduler": Progress(last_epoch=1030),
        "dataloader": Progress(order_hash="fixed", dp_world_size=2, cursor=4120),
    }
    dcp.save({**original.state_dict(), "optimizer": opt_state, **progress}, checkpoint_id=tmp_path)
    restore = {
        "model": ModelWrapper(target),
        "optimizer": target_opt,
        "train_state": Progress(step=0, ntokens_seen=0),
        "lr_scheduler": Progress(last_epoch=0),
        "dataloader": Progress(
            order_hash="other" if mismatch == "cursor_order" else "fixed", dp_world_size=2, cursor=0
        ),
    }
    reader = dcp.FileSystemReader(tmp_path)
    if mismatch:
        msg = {
            "cursor_order": "order_hash",
            "step": "unequal optimizer fields",
            "group": "within a target optimizer group",
        }[mismatch]
        with pytest.raises(ValueError, match=msg):
            restore_legacy_states(restore, reader)
        return
    restore_legacy_states(restore, reader)
    for key in progress:
        assert restore[key] == progress[key]
    _check_legacy_state(original, target, orig_opt, target_opt, after_step=False)
    next_grads = {name: torch.randn_like(param) for name, param in original.named_parameters()}
    for name, param in original.named_parameters():
        param.grad = next_grads[name]
    for name, param in target.named_parameters():
        sources = source_names(name)
        param.grad = (
            next_grads[sources[0]] if len(sources) == 1 else torch.stack([next_grads[s] for s in sources], dim=1)
        )
    orig_opt.step()
    target_opt.step()
    _check_legacy_state(original, target, orig_opt, target_opt, after_step=True)


def test_native_format_uses_standard_checkpoint_manager(tmp_path):
    dcp.save({"layers.0.attention.wq_a.lora_a.weight": torch.ones(2, 2)}, checkpoint_id=tmp_path)

    class Manager(LegacyPackedCheckpoint):
        def restore(self, states, checkpoint):
            self._load_checkpoint(states, checkpoint, from_hf=False, from_quantized=False)

    manager = object.__new__(Manager)
    manager.initial_load_path = str(tmp_path / "base")
    with patch.object(PackedExpertCheckpoint, "_load_checkpoint", autospec=True) as native:
        states = {"model": Mock()}
        manager.restore(states, str(tmp_path))
        native.assert_called_once_with(manager, states, str(tmp_path), from_hf=False, from_quantized=False)


def test_restore_rank_local_experts_from_correct_ep_offset(tmp_path, monkeypatch):
    _patch_fake_swap_runtime(monkeypatch)
    torch.manual_seed(40)
    prefix = "layers.0."
    old = prefix + "moe.routed_experts.inner_experts.w2_lora_a"
    new = prefix + "feed_forward.routed_experts.w2.lora_a.weight"
    src, target = tiny_model({old: (6, 2, 4)}), tiny_model({new: (3, 2, 4)})
    mesh = Mock()
    mesh.size.return_value = 2
    mesh.get_local_rank.return_value = 1
    target.get_submodule(new.split(".lora_")[0]).expert_mesh = mesh
    opt, restored_opt = make_optimizer(src), make_optimizer(target)
    src.get_parameter(old).grad = torch.randn_like(src.get_parameter(old))
    opt.step()
    progress = {
        "dataloader": Progress(order_hash="test", cursor=4, dp_world_size=2),
        "train_state": Progress(step=8, ntokens_seen=16),
        "lr_scheduler": Progress(last_epoch=8),
    }
    dcp.save({**src.state_dict(), "optimizer": opt, **progress}, checkpoint_id=tmp_path)
    restore_legacy_states(
        {"model": ModelWrapper(target), "optimizer": restored_opt, **progress}, dcp.FileSystemReader(tmp_path)
    )
    torch.testing.assert_close(target.get_parameter(new), src.get_parameter(old)[3:], atol=0, rtol=0)
    state, restored = opt.state_dict(), restored_opt.state_dict()
    for key in ("fp32_master", "exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(restored[f"state.{new}.{key}"], state[f"state.{old}.{key}"][3:], rtol=0, atol=0)


def test_legacy_load_into_novaswap_view_at_nonzero_fsdp_offset(tmp_path):
    full = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    dcp.save({"master": full}, checkpoint_id=tmp_path)
    storage = torch.zeros(12 * full.element_size(), dtype=torch.uint8)
    view = make_checkpointable_view(
        storage,
        byte_offset=0,
        dtype=full.dtype,
        shape=(3, 4),
        stride=(4, 1),
        global_shape=(6, 4),
        global_offsets=((3, 0),),
        local_offsets=((0, 0),),
        local_sizes=((3, 4),),
    )
    planner = _ExpertShardPlanner({"master": torch.Size([3, 0])})
    dcp.load({"master": view}, checkpoint_id=tmp_path, planner=planner)
    torch.testing.assert_close(storage.view(full.dtype).view(3, 4), full[3:], rtol=0, atol=0)


@pytest.mark.parametrize("offsets", [(0,), (0, 0)], ids=["gap", "overlap-and-gap"])
def test_legacy_shard_rejects_partial_or_duplicate_chunks(offsets):
    from torch.distributed.checkpoint.metadata import (
        ChunkStorageMetadata,
        Metadata,
        TensorProperties,
        TensorStorageMetadata,
    )

    from torchtitan_npu.models.deepseek_v4_1.legacy_packed_checkpoint import _ExpertShardPlanner

    local = torch.zeros(4)
    chunks = [ChunkStorageMetadata(torch.Size([i]), torch.Size([2])) for i in offsets]
    entry = TensorStorageMetadata(TensorProperties.create_from_tensor(local), torch.Size([8]), chunks)
    planner = _ExpertShardPlanner({"expert": torch.Size([0])})
    planner.set_up_planner({"expert": local}, Metadata({"expert": entry}), is_coordinator=False)
    with pytest.raises(ValueError, match="Incomplete or overlapping"):
        planner.create_local_plan()


@pytest.mark.parametrize("legacy", [True, False])
def test_packed_recipe_initializes_checkpointer_from_hf(tmp_path, legacy):
    from torchtitan_npu.models.deepseek_v4_1.state_dict_adapter import DeepSeekV41StateDictAdapter
    from torchtitan_npu_recipes.models.deepseek_v4_1 import deepseek_v4_1_flash_text_lora_packed

    recipe = deepseek_v4_1_flash_text_lora_legacy_packed if legacy else deepseek_v4_1_flash_text_lora_packed
    config = recipe(hf_assets_path=str(tmp_path))
    manager = config.checkpointer.build(
        model_parts=[torch.nn.Linear(2, 2)],
        optimizers=Mock(),
        lr_schedulers=Mock(),
        ema=None,
        extra_states={},
        sd_adapter=DeepSeekV41StateDictAdapter(config.model, None),
    )
    try:
        assert manager.initial_load_path == str(tmp_path)
        assert (
            manager.initial_load_in_hf and manager.initial_load_in_hf_quantized and manager.periodic_save_adapter_only
        )
    finally:
        manager.close()


def test_legacy_recipe_rejects_unaligned_custom_input():
    with pytest.raises(ValueError, match="dataloader_document_alignment"):
        deepseek_v4_1_flash_text_lora_legacy_packed(dataloader=object(), dataloader_document_alignment=1)
