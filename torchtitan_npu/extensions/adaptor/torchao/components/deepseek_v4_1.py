# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4.1 special-mechanism components.

Registers the V4.1-unique ``lightning_indexer``, ``compressor`` and
``sparse_attention`` plugins.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import partial
from typing import TYPE_CHECKING, Annotated, Any

import tyro
from torch.utils._pytree import SUPPORTED_NODES, register_dataclass
from torchtitan.tools.logging import logger

from torchtitan_npu.models.deepseek_v4_1.attention import (
    CompressedSparseInnerAttention2 as DeepSeekV41CompressedSparseInnerAttention2,
)
from torchtitan_npu.models.deepseek_v4_1.attention import (
    DeepSeekV41Metadata as _DeepSeekV41Metadata,
)

from ..configs import ModelType
from ..configs.deepseek_v4_1 import V41FilterKeys
from . import QuantComponent, component

if TYPE_CHECKING:
    import torch

    from ..recipes import RecipeContext

# The candidate kernel behind the merged QLI entry is built for the released pool, or for none;
# any other pair would only fail once the first microbatch's metadata is built.
_QUANTIZED_CANDIDATE_POOLS = frozenset({(-1, -1), (2048, 8)})


@component("lightning_indexer", models=(ModelType.DSV4_1,))
class DeepSeekV41QuantLightningIndexerComponent(QuantComponent):
    """DeepSeek-V4.1 Lightning-Indexer quantization (QLI/QSLI)."""

    def should_trigger(self, filters: dict, ctx: RecipeContext) -> bool:
        if ctx.li_quantization is None:
            return False
        if not ctx.enable_sparse_attention_quantization:
            # The quantized selector reads the metadata the quantized sparse attention builds:
            # its schedules are that backend's, and the unquantized attention's metadata carries
            # a different kernel's.  One without the other is a mismatch, not a degraded mode.
            raise ValueError(
                "DeepSeek-V4.1 QLI/QSLI quantization requires "
                "--extension.quantization.enable-sparse-attention-quantization: the quantized "
                "selector launches the quantized sparse attention's schedules."
            )
        if ctx.li_quantization != "mxfp4":
            raise ValueError("DeepSeek-V4.1 QLI/QSLI supports only li_quantization='mxfp4'")

        return True

    def build_converters(self, filters: dict, ctx: RecipeContext):
        from torchao_npu.configs import DeepSeekV41QuantLightningIndexerConfig

        from ..recipes import _quantization_converter

        logger.info("[Component] DeepSeekV41LightningIndexer: building QLI/QSLI converters")
        return [
            _quantization_converter(
                DeepSeekV41QuantLightningIndexerConfig(),
                filters[V41FilterKeys.LIGHTNING_INDEXER],
                model_compile_enabled=ctx.model_compile_enabled,
                unified_npu_quant_modules=ctx.unified_npu_quant_modules,
                specific_npu_quant_modules=ctx.specific_npu_quant_modules,
            )
        ]


def _sparse_attention_feature_enabled(ctx: RecipeContext, filters: dict, key: str, *, label: str) -> bool:
    """Whether the sparse-attention feature is enabled and its filter is present.

    Emits the shared "filter unavailable" warning when the configuration asks for
    sparse-attention quantization but the model has no matching filter.
    """
    if not ctx.enable_sparse_attention_quantization:
        return False
    if key not in filters:
        logger.warning(
            "Sparse attention quantization is enabled, but model type %s has no "
            "%s filter; skipping the %s replacement.",
            ctx.model_type.value,
            label,
            label,
        )
        return False
    return True


@component("compressor", models=(ModelType.DSV4_1,))
class DeepSeekV41QuantCompressorComponent(QuantComponent):
    """DeepSeek-V4.1 KV-source compressor quantization (fires only when present)."""

    def should_trigger(self, filters: dict, ctx: RecipeContext) -> bool:
        return _sparse_attention_feature_enabled(ctx, filters, V41FilterKeys.COMPRESSOR, label="compressor")

    def build_converters(self, filters: dict, ctx: RecipeContext):
        from torchao_npu.configs import DeepSeekV41QuantCompressorConfig

        from ..recipes import _quantization_converter

        logger.info("[Component] DeepSeekV41QuantCompressor: building compressor converter")
        return [
            _quantization_converter(
                DeepSeekV41QuantCompressorConfig(),
                filters[V41FilterKeys.COMPRESSOR],
                model_compile_enabled=ctx.model_compile_enabled,
                unified_npu_quant_modules=ctx.unified_npu_quant_modules,
                specific_npu_quant_modules=ctx.specific_npu_quant_modules,
            )
        ]


@component("sparse_attention", models=(ModelType.DSV4_1,))
class DeepSeekV41QuantSparseAttentionComponent(QuantComponent):
    """DeepSeek-V4.1 sparse-attention quantization (fires only when present)."""

    def should_trigger(self, filters: dict, ctx: RecipeContext) -> bool:
        return _sparse_attention_feature_enabled(ctx, filters, V41FilterKeys.SPARSE_ATTENTION, label="sparse_attention")

    def build_converters(self, filters: dict, ctx: RecipeContext):
        from torchao_npu.configs import DeepSeekV41QuantSparseAttentionConfig

        from ..recipes import _quantization_converter

        logger.info("[Component] DeepSeekV41QuantSparseAttention: building sparse-attention converter")
        # The quantized attention is its own backend: its config carries the numbers its
        # metadata is sized with and builds that metadata itself, so nothing here relies on
        # the unquantized override being installed.
        v41_geometry = _v41_attention_numbers(ctx.model_config)
        return [
            _quantization_converter(
                None,
                filters[V41FilterKeys.SPARSE_ATTENTION],
                model_compile_enabled=ctx.model_compile_enabled,
                replacement_config_type=QuantV41SparseAttention.Config,
                replacement_kwargs={
                    **v41_geometry,
                    "_torchao_npu_config": DeepSeekV41QuantSparseAttentionConfig(),
                },
                unified_npu_quant_modules=ctx.unified_npu_quant_modules,
                specific_npu_quant_modules=ctx.specific_npu_quant_modules,
            )
        ]


@dataclass(kw_only=True, slots=True)
class _V41QuantAttentionMetadata(_DeepSeekV41Metadata):
    """The model metadata, this geometry's frames, and the quantized kernels' AI_CPU metadata.

    Same interface as the unquantized stack's metadata (``aicpu_metadata.sparse_attn`` /
    ``.lightning_indexer``), built by this package because the quantized attention is its own
    backend: it is the fused attention's copy with the sliding-window KV fake-quantized.  The
    model metadata and its frames are V4.1's; this class adds only the operator outputs.
    """

    aicpu_metadata: Any
    quant_numbers: dict[str, int]
    """The numbers this backend's AI_CPU metadata is sized with, so a rank-local one can be rebuilt.

    They are the provider's keyword arguments as-is -- the provider is independent of this
    package, and its call takes widths rather than a geometry object.
    """

    @classmethod
    def build_aicpu_metadata(
        cls,
        metadata: _DeepSeekV41Metadata,
        *,
        quant_numbers: dict[str, int],
        zigzag: bool = False,
    ) -> _V41QuantAttentionMetadata:
        """This backend's entry, with its kernels' AI_CPU metadata for these frames.

        ``metadata`` is the model-dir row on the one-degree build and the re-cut entry on the
        context-parallel one; either carries the frames the operators are sized by.
        """
        from torchao_npu.quantized_modules.deepseek_v4_1.attention_metadata import (
            build_attention_metadata,
        )

        # Every base field, expanded rather than restated: a field added to the base later
        # carries over here instead of silently taking its default.
        base = {field.name: getattr(metadata, field.name) for field in fields(_DeepSeekV41Metadata)}
        return cls(
            **base,
            quant_numbers=quant_numbers,
            aicpu_metadata=build_attention_metadata(
                ratio=metadata.ratio,
                q=metadata.q,
                swa_k=metadata.swa_k,
                cmp_k=metadata.cmp_k,
                # The candidate length is this entry's query count.  ``position_k`` is the KV
                # producer's slice -- twice the query rows on a ZigZag kernel entry -- so the
                # shape states it without a device-to-host read of the frame.
                num_rows=metadata.position_k.numel() // (2 if zigzag else 1),
                **quant_numbers,
            ),
        )

    @staticmethod
    def prepare_cp_metadata(  # pyrefly: ignore [bad-override]
        attention_metadata: _V41QuantAttentionMetadata,
        *,
        permutation,
    ) -> _V41QuantAttentionMetadata:
        """This rank's frames and the AI_CPU metadata rebuilt for them."""
        from torchtitan_npu.patches.torchtitan.models.common.attention_metadata import cp_shard_context

        # A ZigZag kernel entry carries the rank's KV slice, twice its query rows; the layout the
        # shard applied states which it is, so the builder reads the shape instead of the frame.
        # The name is spelled here rather than imported: this package is an extension and must not
        # reach into the model package (architecture boundary); ``cp_layout`` registers the same
        # CLI-facing name.
        zigzag = cp_shard_context().load_balancer == "doc_zigzag"
        local = attention_metadata.rebuild_cp_metadata(
            permutation,
            window_size=attention_metadata.quant_numbers["window_size"],
            build=partial(
                _V41QuantAttentionMetadata.build_aicpu_metadata,
                quant_numbers=attention_metadata.quant_numbers,
                zigzag=zigzag,
            ),
        )
        # The provider's builder does not mark, so mark the entry the caller reads; on zigzag the
        # two kernel entries carry their own frames and selector records.
        local.mark_dynamic()
        if local.head is not None:
            assert local.tail is not None, "doc_zigzag builds head and tail together"
            local.head.mark_dynamic()
            local.tail.mark_dynamic()
        return local


class QuantV41SparseAttention(DeepSeekV41CompressedSparseInnerAttention2):
    """The quantized sparse attention: the reference attention's node, its forward swapped.

    This is the *node* a recipe's config ends up with; the forward it runs lives in
    ``torchao_npu.quantized_modules.deepseek_v4_1.sparse_attention``, which happens to give its
    class the same name and is swapped in by ``quantize_`` below.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV41CompressedSparseInnerAttention2.Config):
        """The reference attention plus the numbers this backend's metadata is sized with."""

        num_heads: int
        head_dim: int
        index_topk: int
        index_num_heads: int
        index_head_dim: int
        candidate_topk_blocks: int
        candidate_block_size: int
        _torchao_npu_config: Annotated[Any, tyro.conf.Suppress] = None

        @property
        def quant_numbers(self) -> dict[str, int]:
            """The numbers the AI_CPU operators are called with, in the provider's spelling."""
            return {
                "window_size": self.window_size,
                "num_heads": self.num_heads,
                "head_dim": self.head_dim,
                "index_topk": self.index_topk,
                "index_num_heads": self.index_num_heads,
                "index_head_dim": self.index_head_dim,
                "topk_blocks": self.candidate_topk_blocks,
                "block_size": self.candidate_block_size,
            }

        def build_attention_metadata(
            self,
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> _V41QuantAttentionMetadata:
            """The model metadata this backend already builds, plus its own kernels' AI_CPU metadata."""
            # ``slots=True`` recreates the dataclass, so the parent is named explicitly rather
            # than reached through a zero-argument ``super()``.
            metadata = DeepSeekV41CompressedSparseInnerAttention2.Config.build_attention_metadata(
                self,
                positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
                max_context_length=max_context_length,
            )
            return _V41QuantAttentionMetadata.build_aicpu_metadata(metadata, quant_numbers=self.quant_numbers)

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        if config._torchao_npu_config is None:
            raise ValueError(f"{type(self).__name__}.Config requires _torchao_npu_config")
        from torchao.quantization import quantize_

        quantize_(
            self,
            config._torchao_npu_config,
            filter_fn=lambda candidate, _fqn: candidate is self,
        )


def _v41_attention_numbers(model_config) -> dict[str, int]:
    """The numbers the quantized attention's metadata is sized with, off the model config.

    One config describes one geometry: ``test_fused_geometry`` pins the same five widths (plus the
    candidate pool) on every layer, so they are read once here rather than restated on the
    replacement node by each layer.  Mixed stacks, disagreeing pools and a pool the candidate
    kernel is not built for are refused instead.
    """
    layers = list(model_config.layers)
    attention = layers[0].attention
    indexer = attention.indexer
    first = (
        attention.n_heads,
        attention.head_dim,
        indexer.index_topk,
        indexer.num_index_heads,
        indexer.index_head_dim,
    )
    for layer in layers[1:]:
        other = (
            layer.attention.n_heads,
            layer.attention.head_dim,
            layer.attention.indexer.index_topk,
            layer.attention.indexer.num_index_heads,
            layer.attention.indexer.index_head_dim,
        )
        if other != first:
            raise ValueError(
                f"the stack mixes geometries ({first} vs {other}), which one quantized attention config cannot describe"
            )
    # The pool is declared per layer, on the selector that builds or searches it, so it is read
    # there; the model-level pair is the same statement and is checked against it rather than
    # silently preferred.  A missing field is an error, not a default: ``-1`` here would size the
    # metadata for no pool while the launches still pass one.
    pools = {
        (
            layer.attention.indexer.inner_indexer.candidate_topk_blocks,
            layer.attention.indexer.inner_indexer.candidate_block_size,
        )
        for layer in layers
    }
    positive = {(blocks, size) for blocks, size in pools if blocks > 0}
    if len(positive) > 1:
        raise ValueError(f"the stack declares more than one candidate pool: {sorted(positive)}")
    pool = positive.pop() if positive else (-1, -1)
    declared = (int(model_config.candidate_topk_blocks), int(model_config.candidate_block_size))
    if pool[0] > 0 and declared != pool:
        raise ValueError(
            f"the candidate pool the layers declare ({pool}) disagrees with the model config's "
            f"({declared}): state one value."
        )
    if pool not in _QUANTIZED_CANDIDATE_POOLS:
        raise ValueError(
            f"the quantized selector's candidate pool must be one of {sorted(_QUANTIZED_CANDIDATE_POOLS)}, "
            f"got {pool}: cann_ops_transformer's quant_lightning_indexer.candidate is built for that pair alone"
        )
    return {
        "num_heads": first[0],
        "head_dim": first[1],
        "index_topk": first[2],
        "index_num_heads": first[3],
        "index_head_dim": first[4],
        "candidate_topk_blocks": pool[0],
        "candidate_block_size": pool[1],
    }


if _V41QuantAttentionMetadata not in SUPPORTED_NODES:
    register_dataclass(
        _V41QuantAttentionMetadata,
        serialized_type_name=f"{_V41QuantAttentionMetadata.__module__}.{_V41QuantAttentionMetadata.__name__}",
    )
