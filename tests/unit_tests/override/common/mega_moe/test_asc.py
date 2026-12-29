# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU contracts for the MegaMoE config override.

The fused kernel and its analytic backward are covered by
``tests/unit_tests/ops/ascendc/test_mega_moe.py``. These checks cover the
0.4.0 config transformation: the stock expert containers and their shardings
are kept, and the fused compute region drops the token counts.
"""

import importlib
from dataclasses import dataclass, fields, replace

import pytest
import torch
from torchtitan.config import OverrideConfig, apply_overrides
from torchtitan.config.loader import ConfigLoader
from torchtitan.models.common.activation import SwiGLU
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import ColumnParallelLinear, GroupedLinear

from torchtitan_npu.override.common.mega_moe import _asc

pytestmark = pytest.mark.cpu

_RECIPE_MODULE = "torchtitan_npu_recipes.tests.models.deepseek_v4"
_RECIPE = "deepseek_v4_flash_43layers_16experts_eager_bf16"
_NUM_LAYERS = 43
_CAPACITY = 4096

_OVERRIDE_ENTRY = (
    "torchtitan_npu.override.common.mega_moe.asc",
    {"num_max_tokens_per_rank": _CAPACITY},
)


@pytest.fixture(scope="module")
def mega():
    import torchtitan_npu.override.common.mega_moe as module

    return module


@pytest.fixture
def trainer_config():
    return ConfigLoader._load_config(_RECIPE_MODULE, _RECIPE)


def _apply_mega_override(config) -> None:
    apply_overrides(OverrideConfig(imports=[_OVERRIDE_ENTRY]), config)
    config.__post_init__()


def _moe_configs(config):
    return [layer.feed_forward for layer in config.model.layers]


def test_override_keeps_stock_experts_and_fuses_only_the_compute(mega, trainer_config):
    _apply_mega_override(trainer_config)

    moe_layers = _moe_configs(trainer_config)
    assert len(moe_layers) == _NUM_LAYERS
    assert all(isinstance(layer, mega.MegaMoE.Config) for layer in moe_layers)

    layer = moe_layers[0]
    # Stock GroupedLinear containers: w13 keeps the fused gate/up projection
    # axis and w2 keeps the stock (E, D, F) orientation.
    assert layer.routed_experts.w13.num_linears == 2
    assert layer.routed_experts.w13.group_size == 16
    assert layer.routed_experts.w2.num_linears == 1
    assert isinstance(layer.shared_experts, DenseFeedForward.Config)
    assert layer.num_max_tokens_per_rank == _CAPACITY

    # The MoE wrapper keeps its own sharding contract.
    assert layer.sharding_config is not None
    assert layer.expert_compute.sharding_config is not None


def test_compute_region_runs_locally_without_token_counts(mega, trainer_config):
    _apply_mega_override(trainer_config)

    layer = _moe_configs(trainer_config)[0]
    routed_sharding = layer.routed_experts.sharding_config
    assert routed_sharding is not None
    assert "num_local_tokens_per_expert_E" in routed_sharding.in_src_shardings

    compute = layer.expert_compute.sharding_config
    assert compute.local_spmd
    assert set(compute.in_src_shardings) == {"x_TD", "topk_scores_TK", "topk_expert_ids_TK"}
    assert compute.out_src_shardings == routed_sharding.out_src_shardings
    assert compute.out_dst_shardings == routed_sharding.out_dst_shardings
    assert compute.state_shardings == {}


class _WeightModule:
    """Minimal stand-in for a built expert module read by the fused compute."""

    def __init__(self, w13: torch.Tensor, w2: torch.Tensor):
        self.w13 = type("Projection", (), {"weight": w13})()
        self.w2 = type("Projection", (), {"weight": w2})()


def test_fused_forward_rejects_mismatched_token_shapes(mega):
    """The pre-flatten check reports the shapes that were passed."""
    import torchtitan_npu.ops.ascendc.mega_moe as ops

    num_experts, dim, hidden = 2, 4, 3
    routed = _WeightModule(torch.empty(num_experts, 2, hidden, dim), torch.empty(num_experts, dim, hidden))
    shared = _WeightModule(torch.empty(2, hidden, dim), torch.empty(dim, hidden))
    compute = mega.MegaMoECompute(mega.MegaMoECompute.Config(), weight_modules=(routed, shared))

    handle = ops.MegaMoeSymmBufferHandle(sym_buffer=object(), ep_group=object(), mega_group=object())
    with pytest.raises(ValueError, match=r"x=\(2, 3, 4\), scores=\(5, 1\)"):
        compute._fused_forward(
            torch.randn(2, 3, dim),
            torch.rand(5, 1),
            torch.zeros(5, 1, dtype=torch.int64),
            handle,
        )


def test_swiglu_limit_rejects_non_positive(mega):
    """A non-positive limit is not "no clamp"; only a missing limit maps to None."""

    @dataclass(kw_only=True, slots=True)
    class _CustomLimitSwiGLU(SwiGLU.Config):
        swiglu_limit: float

    assert _asc._swiglu_limit(SwiGLU.Config()) is None
    assert _asc._swiglu_limit(_CustomLimitSwiGLU(swiglu_limit=10.0)) == 10.0
    for limit in (0.0, -1.0):
        with pytest.raises(ValueError, match="positive swiglu_limit"):
            _asc._swiglu_limit(_CustomLimitSwiGLU(swiglu_limit=limit))
        with pytest.raises(ValueError, match="positive swiglu_limit"):
            mega.MegaMoECompute.Config(swiglu_limit=limit)
    assert mega.MegaMoECompute.Config().swiglu_limit is None


def test_build_propagates_the_limited_swiglu_clamp(mega, trainer_config):
    """The stock recipe builds and the routed clamp reaches the fused compute.

    By build time ``RoutedExperts`` holds built activation instances, so the
    clamp must be captured from the configs while ``asc`` runs.
    """
    _apply_mega_override(trainer_config)

    layer = _moe_configs(trainer_config)[0]
    routed_limit = layer.routed_experts.activation_fn.swiglu_limit
    assert routed_limit > 0
    assert layer.expert_compute.swiglu_limit == routed_limit

    with torch.device("meta"):
        moe = layer.build()

    assert isinstance(moe, mega.MegaMoE)
    assert moe.expert_compute.swiglu_limit == routed_limit


def test_build_with_plain_swiglu_has_no_clamp(mega, trainer_config):
    """A plain SwiGLU has no clamp; the fused op must see None, not 0.0."""
    for moe in _moe_configs(trainer_config):
        moe.routed_experts.activation_fn = SwiGLU.Config()
        if moe.shared_experts is not None:
            moe.shared_experts.activation_fn = SwiGLU.Config()
    _apply_mega_override(trainer_config)

    layer = _moe_configs(trainer_config)[0]
    assert layer.expert_compute.swiglu_limit is None

    with torch.device("meta"):
        moe = layer.build()

    assert isinstance(moe, mega.MegaMoE)
    assert moe.expert_compute.swiglu_limit is None


def test_fused_forward_restores_the_input_shape(mega):
    """A leading batch axis is flattened for the token-major op and restored on return."""
    import torchtitan_npu.ops.ascendc.mega_moe as ops

    num_experts, dim, hidden = 2, 4, 3
    routed = _WeightModule(torch.empty(num_experts, 2, hidden, dim), torch.empty(num_experts, dim, hidden))
    shared = _WeightModule(torch.empty(2, hidden, dim), torch.empty(dim, hidden))
    compute = mega.MegaMoECompute(mega.MegaMoECompute.Config(), weight_modules=(routed, shared))

    handle = ops.MegaMoeSymmBufferHandle(sym_buffer=object(), ep_group=object(), mega_group=object())
    x = torch.randn(2, 3, dim)
    out = compute._fused_forward(x, torch.rand(2, 3, 1), torch.zeros(2, 3, 1, dtype=torch.int64), handle)

    assert out.shape == x.shape


def test_rejects_destination_only_output_sharding(mega, trainer_config):
    """Upstream output redistribution requires an explicit source layout."""
    layer = _moe_configs(trainer_config)[0]
    routed_sharding = layer.routed_experts.sharding_config
    routed_sharding.out_dst_shardings = routed_sharding.out_src_shardings
    routed_sharding.out_src_shardings = None

    with pytest.raises(ValueError, match="output sharding"):
        mega.asc(layer, num_max_tokens_per_rank=_CAPACITY)


def test_compute_region_copies_source_and_destination_output_shardings(mega, trainer_config):
    """Both layouts are copied when the base declares a source and a destination."""
    layer = _moe_configs(trainer_config)[0]
    routed_sharding = layer.routed_experts.sharding_config
    routed_sharding.out_dst_shardings = routed_sharding.out_src_shardings
    shared_sharding = layer.shared_experts.sharding_config
    shared_sharding.out_dst_shardings = shared_sharding.out_src_shardings

    fused = mega.asc(layer, num_max_tokens_per_rank=_CAPACITY)

    compute = fused.expert_compute.sharding_config
    assert compute.out_src_shardings == routed_sharding.out_src_shardings
    assert compute.out_dst_shardings == routed_sharding.out_dst_shardings


def test_rejects_inconsistent_routed_ffn(mega, trainer_config):
    layer = _moe_configs(trainer_config)[0]
    routed = layer.routed_experts
    routed.w2 = replace(routed.w2, in_features=routed.w2.in_features + 1)

    with pytest.raises(ValueError, match="routed w13/w2"):
        mega.asc(layer, num_max_tokens_per_rank=_CAPACITY)


def test_rejects_mismatched_shared_model_size(mega, trainer_config):
    layer = _moe_configs(trainer_config)[0]
    shared = layer.shared_experts
    shared.w13 = replace(shared.w13, in_features=shared.w13.in_features + 4)
    shared.w2 = replace(shared.w2, out_features=shared.w2.out_features + 4)

    with pytest.raises(ValueError, match="model shape"):
        mega.asc(layer, num_max_tokens_per_rank=_CAPACITY)


def test_rejects_mismatched_shared_input_layout(mega, trainer_config):
    layer = _moe_configs(trainer_config)[0]
    routed = layer.routed_experts.sharding_config
    shared = layer.shared_experts.sharding_config
    shared.in_src_shardings["x"] = routed.in_src_shardings["num_local_tokens_per_expert_E"]

    with pytest.raises(ValueError, match="input layout"):
        mega.asc(layer, num_max_tokens_per_rank=_CAPACITY)


def test_rejects_mismatched_shared_output_layout(mega, trainer_config):
    layer = _moe_configs(trainer_config)[0]
    routed = layer.routed_experts.sharding_config
    shared = layer.shared_experts.sharding_config
    shared.out_src_shardings = routed.in_src_shardings["num_local_tokens_per_expert_E"]

    with pytest.raises(ValueError, match="output layout"):
        mega.asc(layer, num_max_tokens_per_rank=_CAPACITY)


def test_rejects_non_local_routed_region(mega, trainer_config):
    """The fused op operates on local tensors, so the base region must be local."""
    layer = _moe_configs(trainer_config)[0]
    layer.routed_experts.sharding_config.local_spmd = False

    with pytest.raises(ValueError, match="local"):
        mega.asc(layer, num_max_tokens_per_rank=_CAPACITY)


def test_rejects_missing_output_sharding(mega, trainer_config):
    layer = _moe_configs(trainer_config)[0]
    routed_sharding = layer.routed_experts.sharding_config
    routed_sharding.out_src_shardings = None
    routed_sharding.out_dst_shardings = None

    with pytest.raises(ValueError, match="output sharding"):
        mega.asc(layer, num_max_tokens_per_rank=_CAPACITY)


def test_rejects_non_positive_capacity(mega, trainer_config):
    layer = _moe_configs(trainer_config)[0]
    with pytest.raises(ValueError, match="num_max_tokens_per_rank"):
        mega.asc(layer, num_max_tokens_per_rank=0)


def test_rejects_mismatched_shared_clamp(mega, trainer_config):
    from torchtitan_npu.models.common.activation import LimitedSwiGLU

    layer = _moe_configs(trainer_config)[0]
    layer.shared_experts.activation_fn = LimitedSwiGLU.Config(swiglu_limit=5.0)
    with pytest.raises(ValueError, match="activation clamp"):
        mega.asc(layer, num_max_tokens_per_rank=_CAPACITY)


@dataclass(kw_only=True, slots=True)
class _QuantizedGroupedLinear(GroupedLinear.Config):
    """Stand-in for a converter-produced quantized routed projection config."""


@dataclass(kw_only=True, slots=True)
class _QuantizedColumnParallelLinear(ColumnParallelLinear.Config):
    """Stand-in for a converter-produced quantized shared projection config."""


def _copy_projection(projection, cls, **extra):
    return cls(**{field.name: getattr(projection, field.name) for field in fields(projection)}, **extra)


def _lora_projection_config(projection):
    """Build the LoRA subclass config the stock LoRA transform would install."""
    from torchtitan.models.common.lora import get_lora_grouped_linear, get_lora_linear

    factory = get_lora_grouped_linear if isinstance(projection, GroupedLinear.Config) else get_lora_linear
    return _copy_projection(projection, factory(type(projection)._owner).Config, rank=8, alpha=16)


@pytest.mark.parametrize("target", ["routed_w13", "routed_w2", "shared_w13", "shared_w2"])
def test_rejects_lora_expert_projections(mega, trainer_config, target):
    """The fused op never runs the projection forward, so the adapters would be skipped."""
    layer = _moe_configs(trainer_config)[0]
    owner, name = target.split("_")
    module = layer.routed_experts if owner == "routed" else layer.shared_experts
    setattr(module, name, _lora_projection_config(getattr(module, name)))

    with pytest.raises(ValueError, match="requires the stock"):
        mega.asc(layer, num_max_tokens_per_rank=_CAPACITY)


@pytest.mark.parametrize("owner", ["routed", "shared"])
def test_rejects_quantized_expert_projections(mega, trainer_config, owner):
    """A quantized subclass computes its quantization in forward, which the fused op bypasses."""
    layer = _moe_configs(trainer_config)[0]
    module = layer.routed_experts if owner == "routed" else layer.shared_experts
    quantized_cls = _QuantizedGroupedLinear if owner == "routed" else _QuantizedColumnParallelLinear
    module.w13 = _copy_projection(module.w13, quantized_cls)

    with pytest.raises(ValueError, match="requires the stock"):
        mega.asc(layer, num_max_tokens_per_rank=_CAPACITY)


def test_rejects_multiple_shared_experts(mega, trainer_config):
    """The shared FFN is passed as one expert, so its width must match the routed experts."""
    layer = _moe_configs(trainer_config)[0]
    shared_hidden = 2 * layer.routed_experts.w13.out_features
    layer.shared_experts.w13 = replace(layer.shared_experts.w13, out_features=shared_hidden)
    layer.shared_experts.w2 = replace(layer.shared_experts.w2, in_features=shared_hidden)

    with pytest.raises(ValueError, match="single shared expert"):
        mega.asc(layer, num_max_tokens_per_rank=_CAPACITY)


@pytest.mark.parametrize("name", ["w13", "w2"])
def test_rejects_shared_expert_bias(mega, trainer_config, name):
    layer = _moe_configs(trainer_config)[0]
    getattr(layer.shared_experts, name).bias = True

    with pytest.raises(ValueError, match="bias"):
        mega.asc(layer, num_max_tokens_per_rank=_CAPACITY)


class _FakeHcclBackend:
    def get_hccl_comm_name(self, rank: int) -> str:
        return f"fake-comm-{rank}"


class _FakeEpProcessGroup:
    group_name = "fake-ep"

    def _get_backend(self, device):
        return _FakeHcclBackend()


def _patch_init_environment(monkeypatch, *, kfc: bool, vendor_factory):
    """Fake distributed init and vendor buffer creation for ``init_mega_moe_context``."""
    monkeypatch.setattr(_asc, "_CONTEXT", None)
    monkeypatch.setattr(_asc, "_MEGA_MOE_INIT_SIGNATURE", None)
    monkeypatch.setattr(_asc.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(_asc.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(_asc.dist, "get_process_group_ranks", lambda group: [0, 1])
    monkeypatch.setattr(_asc, "is_ascend910", lambda: kfc)
    monkeypatch.setattr(_asc, "_hccl_buffer_size_mb", lambda **kwargs: 200)
    created_groups = []
    destroyed_groups = []

    def fake_new_group(**kwargs):
        group = _FakeEpProcessGroup()
        created_groups.append((group, kwargs))
        return group

    monkeypatch.setattr(_asc.dist, "new_group", fake_new_group)
    monkeypatch.setattr(_asc.dist, "destroy_process_group", destroyed_groups.append)
    vendor = importlib.import_module("cann_ops_transformer.ops.mc2.mega_moe")
    monkeypatch.setattr(vendor, "get_symm_buffer_for_mega_moe", vendor_factory)
    return created_groups, destroyed_groups


def _init_context(mega):
    return mega.init_mega_moe_context(
        _FakeEpProcessGroup(),
        num_experts=8,
        num_topk=2,
        hidden=16,
        intermediate_hidden=8,
        num_max_tokens_per_rank=32,
    )


def test_init_requires_ep_group(mega):
    with pytest.raises(ValueError, match="EP process group"):
        mega.init_mega_moe_context(
            None,
            num_experts=2,
            num_topk=1,
            hidden=4,
            intermediate_hidden=2,
            num_max_tokens_per_rank=8,
        )


def test_init_rejects_single_rank_ep_group(mega, monkeypatch):
    """The vendor rejects EP=1, so init refuses a one-rank group."""
    _patch_init_environment(monkeypatch, kfc=False, vendor_factory=lambda *args, **kwargs: "unused")
    monkeypatch.setattr(_asc.dist, "get_process_group_ranks", lambda group: [0])

    with pytest.raises(ValueError, match="at least 2 ranks"):
        _init_context(mega)


def test_init_rejects_experts_not_divisible_by_ep_size(mega, monkeypatch):
    """The backward splits routing counts by EP size; reject a bad count up front."""
    _patch_init_environment(monkeypatch, kfc=False, vendor_factory=lambda *args, **kwargs: "unused")

    with pytest.raises(ValueError, match="divisible by the EP group size"):
        mega.init_mega_moe_context(
            _FakeEpProcessGroup(),
            num_experts=7,
            num_topk=2,
            hidden=16,
            intermediate_hidden=8,
            num_max_tokens_per_rank=32,
        )


def test_init_mega_moe_context_creates_kfc_buffer_and_rejects_repeat(mega, monkeypatch):
    vendor_calls = []

    def vendor_factory(group, **kwargs):
        vendor_calls.append(kwargs)
        return "fake-symm-buffer"

    created_groups, destroyed_groups = _patch_init_environment(monkeypatch, kfc=True, vendor_factory=vendor_factory)

    handle = _init_context(mega)
    assert handle.sym_buffer == "fake-symm-buffer"
    assert isinstance(handle.ep_group, _FakeEpProcessGroup)
    assert len(created_groups) == 1
    _, group_kwargs = created_groups[0]
    # A2/A3 (KFC) borrow the HCCL communicator buffer, so the dedicated group
    # carries the explicit window size.
    assert group_kwargs["pg_options"].hccl_config == {"hccl_buffer_size": 200}
    assert vendor_calls[0]["num_experts"] == 8
    assert _asc.mega_moe_context_initialized()

    with pytest.raises(RuntimeError, match="already initialized"):
        _init_context(mega)
    assert not destroyed_groups


def test_destroy_mega_moe_context_releases_buffer_and_group(mega, monkeypatch):
    destroyed = []

    class _FakeBuffer:
        def destroy(self):
            destroyed.append(1)

    _, destroyed_groups = _patch_init_environment(
        monkeypatch, kfc=False, vendor_factory=lambda group, **kwargs: _FakeBuffer()
    )
    monkeypatch.setattr(_asc, "_MEGA_MOE_INIT_SIGNATURE", ("signature",))

    _init_context(mega)
    assert _asc.mega_moe_context_initialized()

    mega.destroy_mega_moe_context()
    assert destroyed == [1]
    assert len(destroyed_groups) == 1
    assert not _asc.mega_moe_context_initialized()
    assert _asc._MEGA_MOE_INIT_SIGNATURE is None

    # Idempotent: the buffer and group are not released twice.
    mega.destroy_mega_moe_context()
    assert destroyed == [1]
    assert len(destroyed_groups) == 1


def test_init_mega_moe_context_non_kfc_skips_buffer_options(mega, monkeypatch):
    created_groups, _ = _patch_init_environment(
        monkeypatch, kfc=False, vendor_factory=lambda group, **kwargs: "fake-symm-buffer"
    )

    _init_context(mega)
    _, group_kwargs = created_groups[0]
    assert "pg_options" not in group_kwargs


def test_init_mega_moe_context_destroys_group_on_failure(mega, monkeypatch):
    def vendor_factory(group, **kwargs):
        raise RuntimeError("vendor buffer failure")

    created_groups, destroyed_groups = _patch_init_environment(monkeypatch, kfc=True, vendor_factory=vendor_factory)

    with pytest.raises(RuntimeError, match="vendor buffer failure"):
        _init_context(mega)
    assert len(destroyed_groups) == 1
    assert destroyed_groups[0] is created_groups[0][0]
    assert not _asc.mega_moe_context_initialized()
