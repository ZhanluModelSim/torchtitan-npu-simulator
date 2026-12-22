# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Contracts for the selective-AC save-op edit override."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch
from torchtitan.config import Configurable, OverrideConfig, apply_overrides
from torchtitan.config.override import parse_cli_imports
from torchtitan.distributed.activation_checkpoint import FullAC, SelectiveAC

from torchtitan_npu.override.common import activation_checkpoint
from torchtitan_npu.override.common.activation_checkpoint import (
    SelectiveACWithSaveOpEdits,
    update_save_ops,
)

pytestmark = pytest.mark.cpu

_OVERRIDE_TARGET = "torchtitan_npu.override.common.activation_checkpoint.update_save_ops"


class _Root(Configurable):
    """Minimal config root holding the activation-checkpoint node."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        activation_checkpoint: SelectiveAC.Config = field(default_factory=SelectiveAC.Config)


def _default_save_ops() -> set:
    return SelectiveAC.Config().build().get_save_ops()


def _edited_save_ops(edits: list[str]) -> set:
    config = update_save_ops(SelectiveAC.Config(), edits=edits)
    return config.build().get_save_ops()


def test_update_save_ops_override_replaces_the_selective_policy() -> None:
    imports = parse_cli_imports([f'{_OVERRIDE_TARGET}={{"edits": "-torch.ops.aten.bmm.default"}}'])
    config = _Root.Config(
        activation_checkpoint=SelectiveAC.Config(force_recompute_mm_shapes_by_fqns=["moe.router.gate"])
    )

    replacements = apply_overrides(OverrideConfig(imports=imports), config)

    assert len(replacements) == 1
    replaced = config.activation_checkpoint
    assert isinstance(replaced, SelectiveACWithSaveOpEdits.Config)
    assert replaced.save_op_edits == ["-torch.ops.aten.bmm.default"]
    assert replaced.force_recompute_mm_shapes_by_fqns == ["moe.router.gate"]


def test_update_save_ops_override_without_edits_keeps_the_default_save_set() -> None:
    config = _Root.Config()

    apply_overrides(OverrideConfig(imports=[_OVERRIDE_TARGET]), config)

    assert isinstance(config.activation_checkpoint, SelectiveACWithSaveOpEdits.Config)
    assert config.activation_checkpoint.save_op_edits == []
    assert config.activation_checkpoint.build().get_save_ops() == _default_save_ops()


def test_update_save_ops_override_does_not_replace_full_ac() -> None:
    config = _Root.Config(activation_checkpoint=FullAC.Config())

    replacements = apply_overrides(OverrideConfig(imports=[_OVERRIDE_TARGET]), config)

    assert replacements == []
    assert type(config.activation_checkpoint) is FullAC.Config


def test_empty_edits_keep_the_default_save_set() -> None:
    assert _edited_save_ops([]) == _default_save_ops()


def test_drop_edit_removes_only_the_named_op() -> None:
    dropped = _edited_save_ops(["-torch.ops.aten.bmm.default"])

    assert torch.ops.aten.bmm.default not in dropped
    assert dropped == _default_save_ops() - {torch.ops.aten.bmm.default}


def test_add_edit_adds_only_the_named_op() -> None:
    added = _edited_save_ops(["+torch.ops.aten.relu.default"])

    assert torch.ops.aten.relu.default in added
    assert added == _default_save_ops() | {torch.ops.aten.relu.default}


def test_edits_apply_in_order_so_the_last_edit_wins() -> None:
    dropped_then_added = _edited_save_ops(["-torch.ops.aten.mm.default", "+torch.ops.aten.mm.default"])
    added_then_dropped = _edited_save_ops(["+torch.ops.aten.mm.default", "-torch.ops.aten.mm.default"])

    assert torch.ops.aten.mm.default in dropped_then_added
    assert torch.ops.aten.mm.default not in added_then_dropped


def test_factory_parses_a_comma_separated_edit_string() -> None:
    config = update_save_ops(
        SelectiveAC.Config(),
        edits="-torch.ops.aten.bmm.default,+torch.ops.aten.relu.default",
    )

    assert config.save_op_edits == ["-torch.ops.aten.bmm.default", "+torch.ops.aten.relu.default"]


@pytest.mark.parametrize(
    "edit",
    [
        "torch.ops.aten.bmm.default",
        "+aten.bmm.default",
        "+torch.ops.aten..default",
        "+torch.ops.aten.bad-name.default",
        "",
    ],
    ids=["missing-sign", "missing-prefix", "empty-op", "invalid-op-name", "empty"],
)
def test_factory_rejects_a_malformed_edit(edit: str) -> None:
    with pytest.raises(ValueError):
        update_save_ops(SelectiveAC.Config(), edits=edit)


@pytest.mark.parametrize(
    ("op", "error"),
    [
        ("torch.ops.aten", "must name a specific op overload"),
        ("torch.ops.aten.bmm", "must name a specific op overload"),
        ("torch.ops.aten.not_an_op.default", "is not a registered torch op"),
        ("torch.ops.aten.bmm.default.extra", "is not a registered torch op"),
        ("torch.ops.aten.bmm.overloads", "must name a specific op overload"),
    ],
    ids=["namespace", "overload-packet", "unregistered-op", "missing-attribute", "non-overload-attribute"],
)
def test_policy_rejects_an_unresolvable_edit_when_building_save_set(op: str, error: str) -> None:
    config = update_save_ops(SelectiveAC.Config(), edits=f"+{op}")

    with pytest.raises(ValueError, match=error):
        config.build().get_save_ops()


def test_update_save_ops_fqn_mm_save_and_moe_gmm_policy(monkeypatch):
    """Typed update_save_ops saves FQN-matched matmuls and W1/W3 grouped_mm without breaking upstream rules."""
    from torch import nn
    from torch.utils.checkpoint import CheckpointPolicy

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq_a = nn.Linear(8, 4, bias=False)
            self.wq_b = nn.Linear(4, 16, bias=False)
            self.wo_b = nn.Linear(12, 8, bias=False)
            self.moe = nn.Module()
            self.moe.router = nn.Module()
            self.moe.router.gate = nn.Linear(8, 3, bias=False)

    captured_policy = []

    def _capture_contexts(policy_fn):
        captured_policy.append(policy_fn)

    def _capture_wrapper(module, *, context_fn, **kwargs):
        context_fn()
        return module

    monkeypatch.setattr(activation_checkpoint, "create_selective_checkpoint_contexts", _capture_contexts)
    monkeypatch.setattr(activation_checkpoint, "checkpoint_wrapper", _capture_wrapper)

    # Case 1: drop aten.mm/linear globally, save only FQN-selected shapes + W1/W3 grouped_mm.
    cfg = activation_checkpoint.update_save_ops(
        SelectiveAC.Config(),
        edits="-torch.ops.aten.mm.default,-torch.ops.aten.linear.default",
        save_mm_shapes_by_fqns=["wo_b", "wq_a"],
        save_moe_gmm_w1_w3=True,
    )
    policy_obj = cfg.build()
    block = _Block()
    policy_obj._wrap_block(block, base_fqn="layers.1")
    fn = captured_policy.pop()

    fwd_ctx = SimpleNamespace(is_recompute=False)
    x = torch.empty(2, 8)
    assert fn(fwd_ctx, torch.ops.aten.linear.default, x, block.wq_a.weight) == CheckpointPolicy.MUST_SAVE
    assert fn(fwd_ctx, torch.ops.aten.mm.default, x, block.wo_b.weight.t()) == CheckpointPolicy.MUST_SAVE
    assert fn(fwd_ctx, torch.ops.aten.linear.default, x, block.wq_b.weight) == CheckpointPolicy.PREFER_RECOMPUTE
    assert (
        fn(fwd_ctx, torch.ops.aten.linear.default, x, block.moe.router.gate.weight) == CheckpointPolicy.PREFER_RECOMPUTE
    )
    gmm_op = getattr(torch.ops.aten, "_grouped_mm", None)
    if gmm_op is not None:
        assert fn(fwd_ctx, gmm_op.default) == CheckpointPolicy.MUST_SAVE
        assert fn(fwd_ctx, gmm_op.default) == CheckpointPolicy.MUST_SAVE
        assert fn(fwd_ctx, gmm_op.default) == CheckpointPolicy.PREFER_RECOMPUTE

    # Case 2: preserve upstream every-second-mm and force_recompute_mm_shapes_by_fqns when aten.mm stays in save_ops.
    cfg_keep_mm = activation_checkpoint.update_save_ops(
        SelectiveAC.Config(),
        save_moe_gmm_w1_w3=True,
    )
    cfg_keep_mm.build()._wrap_block(block, base_fqn="layers.0")
    fn2 = captured_policy.pop()
    assert (
        fn2(fwd_ctx, torch.ops.aten.linear.default, x, block.moe.router.gate.weight)
        == CheckpointPolicy.PREFER_RECOMPUTE
    )
    assert fn2(fwd_ctx, torch.ops.aten.linear.default, x, block.wq_a.weight) == CheckpointPolicy.MUST_SAVE
    assert fn2(fwd_ctx, torch.ops.aten.linear.default, x, block.wq_b.weight) == CheckpointPolicy.PREFER_RECOMPUTE
    assert fn2(fwd_ctx, torch.ops.aten.linear.default, x, block.wo_b.weight) == CheckpointPolicy.MUST_SAVE


def test_update_save_ops_rejects_overlapping_fqn_shapes():
    from torch import nn

    class _OverlapBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.moe = nn.Module()
            self.moe.router = nn.Module()
            self.moe.router.gate = nn.Linear(8, 3, bias=False)

    cfg = activation_checkpoint.update_save_ops(SelectiveAC.Config(), save_mm_shapes_by_fqns=["moe.router.gate"])
    with pytest.raises(ValueError, match="same weight shape"):
        cfg.build()._wrap_block(_OverlapBlock(), base_fqn="layers.0")


def test_update_save_ops_recompute_addmm_and_rejects_3d_matmul_and_gmm_conflicts(monkeypatch):
    """Cover addmm recompute_shapes, strict 2D weight check, and save_moe_gmm_w1_w3 validations."""
    from torch import nn
    from torch.utils.checkpoint import CheckpointPolicy

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq_a = nn.Linear(8, 4, bias=True)
            self.wq_b = nn.Linear(4, 16, bias=True)

    captured_policy = []

    def _capture_contexts(policy_fn):
        captured_policy.append(policy_fn)
        return policy_fn

    def _capture_wrapper(module, *, context_fn, **_kwargs):
        context_fn()
        return module

    monkeypatch.setattr(activation_checkpoint, "create_selective_checkpoint_contexts", _capture_contexts)
    monkeypatch.setattr(activation_checkpoint, "checkpoint_wrapper", _capture_wrapper)

    block = _Block()
    cfg = update_save_ops(
        SelectiveAC.Config(force_recompute_mm_shapes_by_fqns=["wq_b"]),
        edits="-torch.ops.aten.mm.default,-torch.ops.aten.addmm.default,-torch.ops.aten.linear.default",
        save_mm_shapes_by_fqns=["wq_a"],
    )
    cfg.build()._wrap_block(block, base_fqn="layers.0")
    fn = captured_policy.pop()
    fwd_ctx = SimpleNamespace(is_recompute=False)

    # 1. addmm with bias=True matching force_recompute_mm_shapes_by_fqns -> PREFER_RECOMPUTE
    #    even if addmm were kept in save_ops; matching save_mm_shapes_by_fqns -> MUST_SAVE.
    x = torch.empty(2, 8)
    x_q = torch.empty(2, 4)
    assert (
        fn(fwd_ctx, torch.ops.aten.addmm.default, block.wq_a.bias, x, block.wq_a.weight.t())
        == CheckpointPolicy.MUST_SAVE
    )
    assert (
        fn(fwd_ctx, torch.ops.aten.addmm.default, block.wq_b.bias, x_q, block.wq_b.weight.t())
        == CheckpointPolicy.PREFER_RECOMPUTE
    )

    # Verify addmm recompute wins even when aten.addmm.default stays in save_ops.
    cfg_keep_addmm = update_save_ops(
        SelectiveAC.Config(force_recompute_mm_shapes_by_fqns=["wq_b"]),
        save_mm_shapes_by_fqns=["wq_a"],
    )
    cfg_keep_addmm.build()._wrap_block(block, base_fqn="layers.0")
    fn_keep = captured_policy.pop()
    assert (
        fn_keep(fwd_ctx, torch.ops.aten.addmm.default, block.wq_b.bias, x_q, block.wq_b.weight.t())
        == CheckpointPolicy.PREFER_RECOMPUTE
    )

    # 2. 3D matmul whose trailing dims match wq_a weight (8, 4) must NOT be matched by 2D Linear rule.
    matmul_op = getattr(torch.ops.aten.matmul, "default", None)
    if matmul_op is not None:
        assert fn(fwd_ctx, matmul_op, torch.empty(2, 3, 8), torch.empty(2, 8, 4)) == CheckpointPolicy.PREFER_RECOMPUTE

    # 3. save_moe_gmm_w1_w3=True conflicts with editing torch.ops.aten._grouped_mm.default in edits.
    with pytest.raises(ValueError, match="conflicts with editing"):
        update_save_ops(
            SelectiveAC.Config(),
            edits="-torch.ops.aten._grouped_mm.default",
            save_moe_gmm_w1_w3=True,
        )
    with pytest.raises(ValueError, match="conflicts with editing"):
        update_save_ops(
            SelectiveAC.Config(),
            edits="+torch.ops.aten._grouped_mm.default",
            save_moe_gmm_w1_w3=True,
        )

    # 4. save_moe_gmm_w1_w3=True raises explicit ValueError if aten._grouped_mm is unavailable.
    monkeypatch.setattr(
        activation_checkpoint,
        "_resolve_gmm_ops",
        lambda: (_ for _ in ()).throw(
            ValueError("save_moe_gmm_w1_w3 requires aten._grouped_mm or npu.npu_grouped_matmul")
        ),
    )
    cfg_gmm = update_save_ops(SelectiveAC.Config(), save_moe_gmm_w1_w3=True)
    with pytest.raises(ValueError, match=r"aten\._grouped_mm or npu\.npu_grouped_matmul"):
        cfg_gmm.build()._wrap_block(block, base_fqn="layers.0")


def test_save_mm_shapes_preserves_every_second_mm_parity_in_fwd_and_recompute(monkeypatch):
    """Whitelisting an odd-positioned linear must not flip the parity of subsequent unmatched linears."""
    from torch import nn
    from torch.utils.checkpoint import CheckpointPolicy

    class _AttnLike(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq_a = nn.Linear(8, 4, bias=False)
            self.wq_b = nn.Linear(4, 16, bias=False)
            self.wo_b = nn.Linear(12, 8, bias=False)

    captured_policy = []

    def _capture_contexts(policy_fn):
        captured_policy.append(policy_fn)
        return policy_fn

    def _capture_wrapper(module, *, context_fn, **_kwargs):
        context_fn()
        return module

    monkeypatch.setattr(activation_checkpoint, "create_selective_checkpoint_contexts", _capture_contexts)
    monkeypatch.setattr(activation_checkpoint, "checkpoint_wrapper", _capture_wrapper)

    block = _AttnLike()
    cfg = update_save_ops(SelectiveAC.Config(), save_mm_shapes_by_fqns=["wq_a"])
    cfg.build()._wrap_block(block, base_fqn="layers.0")
    fn = captured_policy.pop()

    x = torch.empty(2, 8)
    xq = torch.empty(2, 4)
    xo = torch.empty(2, 12)
    for is_recompute in (False, True):
        ctx = SimpleNamespace(is_recompute=is_recompute)
        # 1st linear (wq_a, whitelisted): MUST_SAVE, still increments mm counter to 1
        assert fn(ctx, torch.ops.aten.linear.default, x, block.wq_a.weight) == CheckpointPolicy.MUST_SAVE
        # 2nd linear (wq_b, unmatched): counter becomes 2 (even) -> PREFER_RECOMPUTE (matches upstream)
        assert fn(ctx, torch.ops.aten.linear.default, xq, block.wq_b.weight) == CheckpointPolicy.PREFER_RECOMPUTE
        # 3rd linear (wo_b, unmatched): counter becomes 3 (odd) -> MUST_SAVE (matches upstream)
        assert fn(ctx, torch.ops.aten.linear.default, xo, block.wo_b.weight) == CheckpointPolicy.MUST_SAVE

    # Also verify npu.npu_grouped_matmul.default conflicts with save_moe_gmm_w1_w3=True
    with pytest.raises(ValueError, match="conflicts with editing"):
        update_save_ops(
            SelectiveAC.Config(),
            edits="+torch.ops.npu.npu_grouped_matmul.default",
            save_moe_gmm_w1_w3=True,
        )


def test_update_save_ops_skip_last_layers_generic_and_passthrough():
    """skip_last_layers works on arbitrary model.layers without affecting extension blocks."""
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper

    from torchtitan_npu.override.common.activation_checkpoint import _no_recompute_passthrough

    class _CountingBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = torch.nn.Linear(4, 4, bias=False)
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return self.fc(x)

    class _GenericModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Non-sequential / PP-style layer keys prove no hardcoded indexing assumption.
            self.layers = torch.nn.ModuleDict(
                {
                    "10": _CountingBlock(),
                    "11": _CountingBlock(),
                    "stage_a": _CountingBlock(),
                    "stage_b": _CountingBlock(),
                }
            )
            self.aux_block = _CountingBlock()

    with pytest.raises(ValueError, match="skip_last_layers must be >= 0"):
        update_save_ops(SelectiveAC.Config(), skip_last_layers=-1)

    model = _GenericModel()
    cfg = update_save_ops(SelectiveAC.Config(), skip_last_layers=2)
    policy = cfg.build()
    policy.apply(model)

    for key in ("10", "11"):
        wrapped = model.layers[key]
        assert isinstance(wrapped, CheckpointWrapper)
        assert wrapped.checkpoint_fn.func is not _no_recompute_passthrough

    for key in ("stage_a", "stage_b"):
        wrapped = model.layers[key]
        assert isinstance(wrapped, CheckpointWrapper)
        assert wrapped.checkpoint_fn.func is _no_recompute_passthrough

    # Forward + backward on skipped block executes only once (no recompute) and strips checkpoint kwargs.
    x = torch.randn(2, 4, requires_grad=True)
    tail_block = model.layers["stage_b"]
    out = tail_block.checkpoint_fn(
        tail_block._checkpoint_wrapped_module,
        x,
        use_reentrant=False,
        respect_saved_tensors_hooks=True,
    )
    out.sum().backward()
    assert tail_block._checkpoint_wrapped_module.calls == 1

    # Post-apply extension block wrapping is unaffected (skip state cleared after apply()).
    wrapped_aux = policy._wrap_block(model.aux_block, base_fqn="aux.blocks.0")
    assert isinstance(wrapped_aux, CheckpointWrapper)
    assert wrapped_aux.checkpoint_fn.func is not _no_recompute_passthrough
