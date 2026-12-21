# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3 dense decoder: repo-local metadata and CP protocol on upstream geometry.

The upstream ``torchtitan.models.qwen3`` implementation owns the model math.
This module rebinds the configuration onto a subclass that provides the
``build_attention_masks`` entry used by the training and simulation runners and
installs the explicitly selected dense CP attention implementation. Geometry
builders are reused from upstream instead of being copied.
"""

from dataclasses import dataclass, fields
from functools import wraps

from torchtitan.config import ParallelismConfig
from torchtitan.models.common.attention import VarlenMetadata
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.qwen3.model import Qwen3Model as _UpstreamQwen3Model
from torchtitan.models.qwen3.parallelize import parallelize_qwen3 as _parallelize_qwen3

__all__ = ["Qwen3Model", "as_npu_config", "parallelize_qwen3_npu"]


class Qwen3Model(_UpstreamQwen3Model):
    """Upstream Qwen3 dense decoder plus the repo-local mask-building protocol."""

    @dataclass(kw_only=True, slots=True)
    class Config(_UpstreamQwen3Model.Config):
        @property
        def n_layers(self) -> int:
            # Runner summary protocol (shared with the kimi_k3/deepseek_v4
            # configs); derived from the layer list so reduced-depth
            # presets cannot drift from the actual tree.
            return len(self.layers)

        def update_from_config(self, *, config, **kwargs) -> None:
            # Bypass only upstream Qwen3's pre-override blanket Varlen CP
            # rejection. The real capability check runs on the overridden
            # modules in parallelize_qwen3_npu below.
            Decoder.Config.update_from_config(self, config=config, **kwargs)
            from torchtitan.models.qwen3.sharding import set_qwen3_sharding_config

            parallelism = config.parallelism
            set_qwen3_sharding_config(
                self,
                enable_sp=parallelism.enable_sequence_parallel,
                enable_ep=parallelism.expert_parallel_degree > 1,
            )

    def build_attention_masks(
        self,
        inputs,
        labels,
        extra_kwargs,
        *,
        cp_mesh=None,
        load_balancer_type=None,
    ):
        """Derive per-batch varlen metadata on the host device.

        Dense Qwen3 keeps the upstream causal contract: document boundaries
        come from ``positions`` resets and every layer consumes the shared
        ``VarlenMetadata``. Contiguous CP shards tokens, labels and positions,
        while the fused full-context attention consumes global packed-document
        offsets unchanged.
        """
        if load_balancer_type is not None:
            raise ValueError("Qwen3 dense CP supports contiguous sequence shards only")
        positions = extra_kwargs.get("positions")
        if positions is None:
            raise ValueError("positions are required to build Qwen3 varlen metadata")
        masks = self.get_attention_masks(positions=positions)
        if not isinstance(masks, VarlenMetadata):
            raise TypeError(f"the varlen backend must produce VarlenMetadata for Qwen3, got {type(masks).__name__}")
        extra_kwargs = dict(extra_kwargs)
        extra_kwargs["attention_masks"] = masks
        if cp_mesh is not None:
            parallelism = ParallelismConfig(
                context_parallel_degree=cp_mesh.size(),
                context_parallel_load_balancer=None,
            )
            return self._cp_shard(  # pyrefly: ignore [not-callable] - installed by the Decoder patch
                inputs,
                labels,
                extra_kwargs,
                cp_mesh=cp_mesh,
                parallelism=parallelism,
            )
        return inputs, labels, extra_kwargs


def _install_dense_cp_shard(model) -> None:
    """Shard only batch tensors and keep global VarlenMetadata for dense CP."""
    if getattr(model, "_qwen3_dense_cp_shard_installed", False):
        return
    original = model._cp_shard

    @wraps(original)
    def shard(inputs, labels, extra_kwargs, *, cp_mesh, parallelism):
        if parallelism.context_parallel_load_balancer is not None:
            raise ValueError("Qwen3 dense CP supports contiguous sequence shards only")
        masks_present = "attention_masks" in extra_kwargs
        masks = extra_kwargs.get("attention_masks")
        if masks is not None and not isinstance(masks, VarlenMetadata):
            raise TypeError(f"Qwen3 dense CP requires VarlenMetadata, got {type(masks).__name__}")

        # The pinned generic CP shard only understands BlockMask. Remove the
        # global varlen object for that call, then restore the identical object
        # after the native contiguous token/label/position shard.
        forwarded = {key: value for key, value in extra_kwargs.items() if key != "attention_masks"}
        inputs, labels, forwarded = original(
            inputs,
            labels,
            forwarded,
            cp_mesh=cp_mesh,
            parallelism=parallelism,
        )
        if masks_present:
            forwarded["attention_masks"] = masks
        return inputs, labels, forwarded

    model._cp_shard = shard
    model._qwen3_dense_cp_shard_installed = True


def parallelize_qwen3_npu(model, *, parallel_dims, **kwargs):
    """Delegate CP1 unchanged and enable the selected dense CP implementation."""
    if not parallel_dims.cp_enabled:
        return _parallelize_qwen3(model, parallel_dims=parallel_dims, **kwargs)

    parallelism = kwargs["parallelism"]
    if parallelism.spmd_backend != "spmd_types":
        raise NotImplementedError("Qwen3 dense CP requires the spmd_types backend")
    if parallel_dims.tp_enabled:
        raise NotImplementedError("Qwen3 dense CP does not support tensor parallelism")
    if parallel_dims.ep_enabled:
        raise NotImplementedError("Qwen3 dense CP does not support expert parallelism")
    if parallelism.context_parallel_load_balancer is not None:
        raise NotImplementedError("Qwen3 dense CP supports contiguous sequence shards only")

    inner_attention = [block.attention.inner_attention for block in model.layers.values()]
    incompatible = [
        name
        for name, block in model.layers.items()
        if not getattr(block.attention.inner_attention, "supports_dense_context_parallel", False)
    ]
    if incompatible:
        raise NotImplementedError(
            "Qwen3 dense CP requires torchtitan_npu.override.common.varlen_attention.asc_cp "
            f"on every attention layer after overrides; incompatible layers: {incompatible}"
        )

    mesh = parallel_dims.get_mesh("cp")
    attention = model.config.first_attention
    n_kv_heads = attention.n_kv_heads or attention.n_heads
    if attention.n_heads % mesh.size() or n_kv_heads % mesh.size():
        raise NotImplementedError("Qwen3 dense CP requires Q and KV head counts divisible by the CP degree")
    model.context_parallel_mesh = mesh
    for module in inner_attention:
        module.context_parallel_mesh = mesh
    _install_dense_cp_shard(model)

    # Keep upstream AC, compile, FSDP and storage-mesh behavior unchanged.
    return _parallelize_qwen3(model, parallel_dims=parallel_dims, **kwargs)


def as_npu_config(upstream: _UpstreamQwen3Model.Config) -> "Qwen3Model.Config":
    """Rebind a fresh upstream Qwen3Model.Config onto the repo-local class.

    The upstream config tree is built inside the calling factory, so the
    shallow field copy still yields an independent tree per call while
    tracking any future upstream fields without duplicating geometry code.
    ``field.init=False`` fields are derived, not constructor inputs.
    """
    return Qwen3Model.Config(**{field.name: getattr(upstream, field.name) for field in fields(upstream) if field.init})
