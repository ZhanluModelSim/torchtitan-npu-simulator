# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Upstream-PR: https://github.com/pytorch/torchtitan/pull/5827
"""Backport named additive GraphTrainer passes to TorchTitan 0.4.0.

Remove this module after the TorchTitan dependency includes the PR.
"""

import dataclasses
import functools
import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torchtitan.experiments.graph_trainer.configs
import torchtitan.experiments.graph_trainer.graph_builder_utils
import torchtitan.experiments.graph_trainer.passes
import torchtitan.experiments.graph_trainer.precompile
import torchtitan.experiments.graph_trainer.registry
import torchtitan.experiments.graph_trainer.spmd_graph_builder
import torchtitan.experiments.graph_trainer.trainer

if TYPE_CHECKING:
    from torchtitan.distributed import ParallelismContext
    from torchtitan.experiments.graph_trainer.precompile import ConfigFingerprint

_GRAPH_PASS_REGISTRY: dict[str, Callable] = {}


@dataclass(kw_only=True, slots=True)
class CpOverlapConfig:
    enabled: bool = False
    """Schedule document-CP communication on the executable FX graph."""


@dataclass(kw_only=True, slots=True)
class GraphTrainerCompileConfig(torchtitan.experiments.graph_trainer.configs.GraphTrainerCompileConfig):
    """Rename the TorchTitan 0.4.0 pass selection field to match upstream."""

    passes: list[str] = field(init=False, repr=False, compare=False)

    cp_overlap: CpOverlapConfig = field(default_factory=CpOverlapConfig)
    extra_passes: list[str] = field(default_factory=list)
    """Names of graph passes to run in order before splitting or Inductor compilation."""


# Backport only: hide the v0.4.0 field from dataclass introspection, including when apply() is skipped.
del GraphTrainerCompileConfig.__dataclass_fields__["passes"]


def register_graph_pass(fn: Callable) -> Callable:
    """Register a graph pass using its function name."""
    name = fn.__name__
    existing = _GRAPH_PASS_REGISTRY.get(name)
    if existing is not None and (existing.__module__, existing.__qualname__) != (fn.__module__, fn.__qualname__):
        raise ValueError(
            f"Graph pass {name!r} from {fn.__module__} conflicts with the "
            f"pass of the same name registered by {existing.__module__}"
        )
    _GRAPH_PASS_REGISTRY[name] = fn
    return fn


def resolve_registered_graph_passes(pass_names: list[str]) -> list[Callable]:
    """Resolve the ordered extra pass names in the upstream registry."""
    repeated = sorted({name for name in pass_names if pass_names.count(name) > 1})
    if repeated:
        raise ValueError(f"compile.extra_passes lists {repeated} more than once")
    passes: list[Callable] = []
    for name in pass_names:
        pass_fn = _GRAPH_PASS_REGISTRY.get(name)
        if pass_fn is None:
            raise ValueError(
                f"compile.extra_passes entry {name!r} is not a registered graph pass. "
                "Import the module that registers it with @register_graph_pass "
                f"from the recipe. Registered: {sorted(_GRAPH_PASS_REGISTRY)}"
            )
        passes.append(pass_fn)
    return passes


def _extra_pass_names(
    compile_config: torchtitan.experiments.graph_trainer.configs.GraphTrainerCompileConfig,
) -> list[str]:
    # Backport only: callers can retain a v0.4.0 config imported before the patch.
    if isinstance(compile_config, GraphTrainerCompileConfig):
        return compile_config.extra_passes
    if compile_config.passes:
        raise ValueError("Review legacy compile.passes and select registered names in compile.extra_passes.")
    return []


def _wrap_graph_trainer_post_init(original):
    @functools.wraps(original)
    def initialize_config(self):
        # Backport only: the v0.4.0 dataclass constructor captured its original compile factory.
        compile_config = self.compile
        if compile_config is not None and not isinstance(compile_config, GraphTrainerCompileConfig):
            names = _extra_pass_names(compile_config)
            values = {
                field.name: getattr(compile_config, field.name)
                for field in dataclasses.fields(compile_config)
                if field.init and field.name != "passes"
            }
            self.compile = GraphTrainerCompileConfig(extra_passes=names, **values)
        original(self)

    return initialize_config


def _wrap_compile_time_passes(original):
    @functools.wraps(original)
    def compile_time_passes(
        traced_result,
        config,
        *,
        parallelism_context=None,
        include_inductor=True,
        include_mandatory_normalization=True,
    ):
        # Backport only: reuse the pinned pass list and insert extras before Inductor.
        names = _extra_pass_names(config.compile)
        passes = original(
            traced_result,
            config,
            parallelism_context=parallelism_context,
            include_inductor=include_inductor and not names,
            include_mandatory_normalization=include_mandatory_normalization,
        )
        passes.extend(resolve_registered_graph_passes(names))
        if names and include_inductor:
            passes.extend(
                torchtitan.experiments.graph_trainer.passes.final_inductor_compile_passes(
                    config.compile, use_cuda_graph=not config.training.disable_cuda_graphs
                )
            )
        return passes

    return compile_time_passes


def compute_config_fingerprint(
    model: torch.nn.Module,
    compile_config: torchtitan.experiments.graph_trainer.configs.GraphTrainerCompileConfig,
    parallelism_context: "ParallelismContext",
) -> "ConfigFingerprint":
    """
    Compute a fingerprint that captures everything affecting the compiled output:
    model parameter/buffer shapes and dtypes, parallelism dimensions, and
    compile configuration. Returns the first 16 chars of a SHA-256 hex digest.
    """
    digest = hashlib.sha256()

    for name, param in model.named_parameters():
        digest.update(f"param:{name}:{list(param.shape)}:{param.dtype}\n".encode())
    for name, buf in model.named_buffers():
        digest.update(f"buffer:{name}:{list(buf.shape)}:{buf.dtype}\n".encode())

    for config_field in dataclasses.fields(parallelism_context):
        name = config_field.name
        if not name.startswith("_"):
            digest.update(f"parallel:{name}:{getattr(parallelism_context, name)}\n".encode())

    extra_passes = list(_extra_pass_names(compile_config))
    digest.update(f"compile:extra_passes:{extra_passes}\n".encode())
    digest.update(f"compile:memory_policy:{compile_config.memory_policy}\n".encode())
    digest.update(f"compile:full_recompute_save_ops:{compile_config.full_recompute_save_ops}\n".encode())
    digest.update(f"compile:ep_overlap:enabled:{compile_config.ep_overlap.enabled}\n".encode())
    digest.update(f"compile:ep_overlap:chunk_dim:{compile_config.ep_overlap.chunk_dim}\n".encode())
    digest.update(f"compile:ep_overlap:module_fqn:{compile_config.ep_overlap.module_fqn}\n".encode())
    digest.update(f"torch_version:{torch.__version__}\n".encode())

    if torch.cuda.is_available():
        capability = torch.cuda.get_device_capability()
        digest.update(f"cuda_capability:{capability}\n".encode())

    return torchtitan.experiments.graph_trainer.precompile.ConfigFingerprint(digest.hexdigest()[:16])


def apply() -> None:
    """Expose the upstream API and refresh the already-bound GraphTrainer callers."""
    if hasattr(torchtitan.experiments.graph_trainer.registry, "register_graph_pass"):
        return

    compile_time_passes = _wrap_compile_time_passes(torchtitan.experiments.graph_trainer.passes.compile_time_passes)
    torchtitan.experiments.graph_trainer.configs.GraphTrainerCompileConfig = GraphTrainerCompileConfig
    torchtitan.experiments.graph_trainer.trainer.GraphTrainer.Config.__post_init__ = _wrap_graph_trainer_post_init(
        torchtitan.experiments.graph_trainer.trainer.GraphTrainer.Config.__post_init__
    )
    torchtitan.experiments.graph_trainer.registry.GRAPH_PASS_REGISTRY = (  # pyrefly: ignore [missing-attribute]
        _GRAPH_PASS_REGISTRY
    )
    torchtitan.experiments.graph_trainer.registry.register_graph_pass = (  # pyrefly: ignore [missing-attribute]
        register_graph_pass
    )
    torchtitan.experiments.graph_trainer.passes.resolve_registered_graph_passes = (  # type: ignore[missing-attribute]
        resolve_registered_graph_passes
    )
    torchtitan.experiments.graph_trainer.passes.compile_time_passes = compile_time_passes
    torchtitan.experiments.graph_trainer.graph_builder_utils.compile_time_passes = compile_time_passes
    torchtitan.experiments.graph_trainer.precompile.compute_config_fingerprint = compute_config_fingerprint
    torchtitan.experiments.graph_trainer.spmd_graph_builder.compute_config_fingerprint = compute_config_fingerprint


apply()
