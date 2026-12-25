# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Resolve typed geometry overrides against registered native model configs."""

from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, cast

_DSA_FAMILIES = {"deepseek_v3_2", "glm5_2"}
_V4_ALIASES = {"o_groups": "n_groups", "hc_sinkhorn_iters": "sinkhorn_iters"}
_ARRAY_FIELDS = {"compress_ratios", "index_share_pattern"}


@dataclass(kw_only=True)
class MoEOverrides:
    num_experts: int | None = None
    num_shared_experts: int | None = None
    top_k: int | None = None
    n_hash_layers: int | None = None
    route_norm: bool | None = None
    route_scale: float | None = None


@dataclass(kw_only=True)
class ModelOverrides:
    dim: int | None = None
    n_layers: int | None = None
    vocab_size: int | None = None
    n_heads: int | None = None
    n_dense_layers: int | None = None
    inter_dim: int | None = None
    head_dim: int | None = None
    rope_head_dim: int | None = None
    q_lora_rank: int | None = None
    kv_lora_rank: int | None = None
    qk_nope_head_dim: int | None = None
    qk_rope_head_dim: int | None = None
    v_head_dim: int | None = None
    o_lora_rank: int | None = None
    o_groups: int | None = None
    window_size: int | None = None
    norm_eps: float | None = None
    index_n_heads: int | None = None
    index_head_dim: int | None = None
    index_topk: int | None = None
    moe_inter_dim: int | None = None
    table_padding_multiple: int | None = None
    hc_mult: int | None = None
    hc_sinkhorn_iters: int | None = None
    hc_eps: float | None = None
    compress_rope_theta: float | None = None
    original_seq_len: int | None = None
    rope_theta: float | None = None
    rope_factor: float | None = None
    load_balance_coeff: float | None = None
    compress_ratios: tuple[int, ...] | None = None
    index_share_pattern: tuple[int, ...] | None = None
    moe_args: MoEOverrides = field(default_factory=MoEOverrides)

    def validate(self):
        import math

        values = asdict(self)
        moe = values.pop("moe_args")
        for name, value in [*values.items(), *((f"moe_args.{key}", value) for key, value in moe.items())]:
            if value is None or name in _ARRAY_FIELDS:
                continue
            if name == "moe_args.route_norm":
                if not isinstance(value, bool):
                    raise ValueError("model_overrides.moe_args.route_norm must be a boolean")
                continue
            integer = name not in {
                "norm_eps",
                "hc_eps",
                "compress_rope_theta",
                "rope_theta",
                "rope_factor",
                "load_balance_coeff",
                "moe_args.route_scale",
            }
            if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
                raise ValueError(f"model_overrides.{name} has an invalid type")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"model_overrides.{name} must be finite")
            minimum = 0 if name in {"n_dense_layers", "moe_args.num_shared_experts", "moe_args.n_hash_layers"} else 1
            invalid = value < minimum if isinstance(value, int) else value <= 0
            if invalid:
                raise ValueError(f"model_overrides.{name} has an invalid value: {value}")
        if self.compress_ratios is not None and any(value not in {0, 1, 4, 128} for value in self.compress_ratios):
            raise ValueError(
                "model_overrides.compress_ratios supports native ratios 0, 4, 128 and legacy 1 (mapped to 0)"
            )
        pattern = self.index_share_pattern
        if pattern is not None and (
            not isinstance(pattern, (tuple, list)) or any(type(value) is not int for value in pattern)
        ):
            from torchtitan_simulator.config import ConfigurationCheckError

            raise ConfigurationCheckError(
                "model_geometry_field",
                "index_share_pattern must be an integer array",
                "model_overrides.index_share_pattern",
            )


def normalize_model_override_value(name: str, value: object) -> object:
    if name in _ARRAY_FIELDS and isinstance(value, list):
        return tuple(value)
    return value


def _model_override_defaults(geometry, aliases=None) -> dict:
    aliases = aliases or {}
    defaults = {
        item.name: geometry[aliases.get(item.name, item.name)]
        for item in fields(ModelOverrides)
        if item.name != "moe_args" and geometry.get(aliases.get(item.name, item.name)) is not None
    }
    defaults["moe_args"] = {item.name: geometry[item.name] for item in fields(MoEOverrides) if item.name in geometry}
    return defaults


def describe_model_override_defaults(trainer, *, num_mtp_modules: int) -> dict | None:
    """Return public field names and effective values from the native geometry."""
    model_spec = trainer.model_spec
    if model_spec.name == "deepseek_v4":
        return _model_override_defaults(
            asdict(describe_geometry(trainer, num_mtp_modules=num_mtp_modules)), _V4_ALIASES
        )
    if model_spec.name in _DSA_FAMILIES:
        geometry = getattr(model_spec.model, "geometry", None)
        return _model_override_defaults(asdict(geometry)) if geometry is not None else None
    if model_spec.name == "deepseek_v4_1":
        from torchtitan_npu.models.deepseek_v4_1 import describe_text_moe_geometry

        geometry = describe_text_moe_geometry(model_spec)
        if geometry is None:
            return None
        defaults = _model_override_defaults(asdict(geometry))
        if model_spec.flavor == "deepseek_v4_1_flash_text":
            defaults["table_padding_multiple"] = model_spec.model.table_padding_multiple
        return defaults
    return None


def _supported_changes(overrides: ModelOverrides, defaults: dict, *, model_name: str) -> tuple[dict, dict]:
    from torchtitan_simulator.config import ConfigurationCheckError

    top = asdict(overrides)
    moe = top.pop("moe_args")
    for changes, supported, path in (
        (top, defaults, "model_overrides"),
        (moe, defaults["moe_args"], "model_overrides.moe_args"),
    ):
        for key, value in changes.items():
            if value is not None and key not in supported:
                field_name = f"{path}.{key}"
                raise ConfigurationCheckError(
                    "model_geometry_field", f"{field_name} is unsupported for {model_name}", field_name
                )
    return (
        {key: normalize_model_override_value(key, value) for key, value in top.items() if value is not None},
        {key: value for key, value in moe.items() if value is not None},
    )


@dataclass(kw_only=True)
class _Geometry:
    dim: int
    n_layers: int
    vocab_size: int
    n_heads: int
    head_dim: int
    rope_head_dim: int
    q_lora_rank: int
    o_lora_rank: int
    n_groups: int
    compress_ratios: tuple[int, ...]
    window_size: int
    norm_eps: float
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    moe_inter_dim: int
    num_experts: int
    num_shared_experts: int
    top_k: int
    n_hash_layers: int
    route_norm: bool
    route_scale: float
    load_balance_coeff: float
    hc_mult: int
    sinkhorn_iters: int
    hc_eps: float
    max_seq_len: int
    compress_rope_theta: float
    original_seq_len: int
    rope_theta: float
    rope_factor: float
    num_mtp_layers: int


def describe_geometry(trainer, *, num_mtp_modules: int) -> _Geometry:
    """Read native DSV4 geometry without rebuilding or changing the config tree."""
    from inspect import signature

    from torchtitan_npu.models.deepseek_v4 import _make_v4_config
    from torchtitan_npu.models.deepseek_v4.model import DeepSeekV4Model

    model = trainer.model_spec.model
    if type(model) is not DeepSeekV4Model.Config:
        raise ValueError("Geometry overrides require an unconverted native DeepSeekV4Model.Config")
    if model.window_size is None:
        raise ValueError("Native V4 geometry requires a sliding window size")
    layer = model.layers[0]
    attention = layer.attention
    compressed = next((item.attention for item in model.layers if item.attention.compress_ratio > 1), None)
    plain = next(
        (item.attention for item in [*model.layers, *model.mtp_layers] if item.attention.compress_ratio == 0), None
    )
    indexer = next((item.attention.indexer for item in model.layers if item.attention.indexer is not None), None)
    if compressed is None or indexer is None:
        raise ValueError("Geometry override source must retain native compressed/indexer configuration defaults")
    moe = layer.moe
    router = moe.router
    inter_dim = moe.routed_experts.inner_experts.hidden_dim
    plain_theta = plain.rope.theta if plain is not None else signature(_make_v4_config).parameters["rope_theta"].default
    if not isinstance(plain_theta, (int, float)):
        raise RuntimeError("Native plain RoPE default requires review")
    return _Geometry(
        dim=model.dim,
        n_layers=model.n_layers,
        vocab_size=model.vocab_size,
        n_heads=attention.n_heads,
        head_dim=attention.head_dim,
        rope_head_dim=attention.rope_head_dim,
        q_lora_rank=attention.q_lora_rank,
        o_lora_rank=attention.wo_a.out_features,
        n_groups=attention.n_groups,
        compress_ratios=model.compress_ratios,
        window_size=model.window_size,
        norm_eps=attention.norm_eps,
        index_n_heads=indexer.num_index_heads,
        index_head_dim=indexer.index_head_dim,
        index_topk=compressed.inner_attention.index_topk,
        moe_inter_dim=inter_dim,
        num_experts=moe.num_experts,
        num_shared_experts=0 if moe.shared_experts is None else moe.shared_experts.w1.out_features // inter_dim,
        top_k=router.top_k,
        n_hash_layers=sum(bool(item.moe.router.hash) for item in model.layers),
        route_norm=router.route_norm,
        route_scale=router.route_scale,
        load_balance_coeff=moe.load_balance_coeff,
        hc_mult=model.hc_mult,
        sinkhorn_iters=layer.hc_attn_pre.sinkhorn_iters,
        hc_eps=layer.hc_attn_pre.eps,
        max_seq_len=attention.rope.max_seq_len,
        compress_rope_theta=compressed.rope.theta,
        original_seq_len=compressed.rope.original_seq_len,
        # Pro's main stack may contain only compressed layers, so its plain
        # RoPE can be absent when MTP=0. Use the native builder's own default.
        rope_theta=plain_theta,
        rope_factor=compressed.rope.rope_factor,
        num_mtp_layers=num_mtp_modules,
    )


def resolve_geometry_overrides(base: dict, overrides: ModelOverrides) -> dict:
    """Apply the same geometry and layer-schedule rules for both native and static consumers."""
    values = base.copy()
    overrides.validate()
    changes, moe_changes = _supported_changes(
        overrides, _model_override_defaults(base, _V4_ALIASES), model_name="DeepSeek-V4"
    )
    values.update({_V4_ALIASES.get(key, key): value for key, value in changes.items()})
    values.update(moe_changes)
    if len(values["compress_ratios"]) < values["n_layers"]:
        raise ValueError("model_overrides.compress_ratios must cover every main layer")
    values["compress_ratios"] = tuple(
        0 if ratio == 1 else ratio for ratio in values["compress_ratios"][: values["n_layers"]]
    )
    if values["n_heads"] % values["n_groups"]:
        raise ValueError("model_overrides.n_heads must be divisible by o_groups")
    if values["rope_head_dim"] > min(values["head_dim"], values["index_head_dim"]):
        raise ValueError("model_overrides.rope_head_dim exceeds head_dim or index_head_dim")
    index_dim = values["index_head_dim"]
    if index_dim & (index_dim - 1):
        raise ValueError("model_overrides.index_head_dim must be a power of two")
    if values["top_k"] > values["num_experts"]:
        raise ValueError("model_overrides.moe_args.top_k exceeds num_experts")
    return values


def dsa_geometry_changes(overrides: ModelOverrides, defaults: dict, *, model_name: str) -> dict:
    """Normalize native and static DSA overrides against the same supported fields."""
    changes, moe_changes = _supported_changes(overrides, _model_override_defaults(defaults), model_name=model_name)
    return {**changes, **moe_changes}


def apply_model_overrides(trainer, overrides: ModelOverrides, *, num_mtp_modules: int):
    model_spec = trainer.model_spec
    if model_spec.name in _DSA_FAMILIES:
        from torchtitan_npu.models.deepseek_v3_2.mtp import DsaMTPLoss

        changes = dsa_geometry_changes(overrides, asdict(model_spec.model.geometry), model_name=model_spec.name)
        rebuilt = model_spec.model.rebuild_geometry(**changes)
        trainer.model_spec = replace(model_spec, model=rebuilt)
        loss = trainer.loss if isinstance(trainer.loss, DsaMTPLoss.Config) else trainer.loss.loss_fn
        loss.global_vocab_size = rebuilt.vocab_size
        return

    if model_spec.name == "deepseek_v4_1":
        from torchtitan_npu.models.deepseek_v4_1 import describe_text_moe_geometry, model_registry
        from torchtitan_npu.models.deepseek_v4_1.config_registry import _v41_muon_profile

        geometry = describe_text_moe_geometry(model_spec)
        if geometry is not None:
            defaults = describe_model_override_defaults(trainer, num_mtp_modules=num_mtp_modules)
            assert defaults is not None
            changes, moe_changes = _supported_changes(overrides, defaults, model_name=model_spec.flavor)
            padding = changes.pop("table_padding_multiple", None)
            rebuilt = model_registry(
                model_spec.flavor,
                moe_geometry=replace(geometry, **changes, **moe_changes),
                table_padding_multiple=padding,
            )
            trainer.model_spec = replace(model_spec, model=rebuilt.model)
            trainer.optimizer._muon_profile = _v41_muon_profile(trainer.model_spec)
            return

    if model_spec.name != "deepseek_v4":
        from torchtitan_simulator.config import ConfigurationCheckError

        raise ConfigurationCheckError(
            "model_geometry_field", f"Flat model_overrides are unsupported for {model_spec.name}", "model_overrides"
        )

    from torchtitan_npu.models.deepseek_v4 import _make_v4_config
    from torchtitan_npu.models.deepseek_v4.config_registry import _dsv4_muon_profile

    geometry = describe_geometry(trainer, num_mtp_modules=num_mtp_modules)
    values = resolve_geometry_overrides(asdict(geometry), overrides)
    rebuilt = _make_v4_config(**values)
    trainer.model_spec = replace(trainer.model_spec, model=rebuilt)
    trainer.optimizer._muon_profile = _dsv4_muon_profile(trainer.model_spec)
    trainer.loss.loss_fn.global_vocab_size = rebuilt.vocab_size


def add_cli_arguments(parser):
    import argparse
    from dataclasses import fields
    from typing import get_args, get_type_hints

    for prefix, cls in (("", ModelOverrides), ("moe_args.", MoEOverrides)):
        hints = get_type_hints(cls)
        for item in fields(cls):
            if item.name == "moe_args":
                continue
            name = prefix + item.name
            annotation = next(kind for kind in get_args(hints[item.name]) if kind is not type(None))
            kwargs = {"dest": "model_override__" + name, "default": None}
            option = "--model-overrides." + name.replace("_", "-")
            if annotation is bool:
                parser.add_argument(option, action=argparse.BooleanOptionalAction, **kwargs)
                parent, _, leaf = option.rpartition(".")
                parser.add_argument(
                    f"{parent}.no-{leaf}", action="store_false", dest=kwargs["dest"], default=argparse.SUPPRESS
                )
            elif item.name in _ARRAY_FIELDS:
                parser.add_argument(option, type=int, nargs="+", **kwargs)
            else:
                parser.add_argument(option, type=annotation, **kwargs)


def take_cli_overrides(arguments):
    values = {
        name.removeprefix("model_override__"): arguments.pop(name)
        for name in list(arguments)
        if name.startswith("model_override__")
    }
    if all(value is None for value in values.values()):
        return None
    moe = {name.removeprefix("moe_args."): value for name, value in values.items() if name.startswith("moe_args.")}
    model = {
        name: normalize_model_override_value(name, value)
        for name, value in values.items()
        if not name.startswith("moe_args.")
    }
    # The dynamically registered argparse fields use the corresponding dataclass types.
    return ModelOverrides(**cast("dict[str, Any]", model), moe_args=MoEOverrides(**moe))
