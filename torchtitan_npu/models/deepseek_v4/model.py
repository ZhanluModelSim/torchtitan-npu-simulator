# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn
from torchtitan.distributed.context_parallel import cp_shard
from torchtitan.models.common.decoder import TransformerBlock
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.rope import RoPE
from torchtitan.models.utils import get_moe_model_nparams_and_flops

from .metadata import DeepSeekV4Metadata
from .mhc import HcPost, HcPre
from .mtp import DeepSeekV4MTPDecoder, MTPBatch, prepare_mtp_batch

if TYPE_CHECKING:
    from .mtp import DeepSeekV4MTPTransformerBlock


def _causal_pairs(document_lengths: list[int], ratio: int, *, limit: int | None = None) -> int:
    """Sum capped, causally complete KV blocks over the queries of each document."""
    pairs = 0
    for length in document_lengths:
        blocks = length // ratio
        if limit is not None:
            blocks = min(blocks, limit)
        # Block j first becomes visible at query position ratio * j (one-based).
        pairs += blocks * (length + 1) - ratio * blocks * (blocks + 1) // 2
    return pairs


class DeepSeekV4TransformerBlock(TransformerBlock):
    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        # DeepSeek-V4 has no non-MoE layer; ``moe`` is required (overrides the
        # inherited ``MoE.Config | None = None``).
        moe: MoE.Config  # pyrefly: ignore [bad-override]
        hc_attn_pre: HcPre.Config
        hc_ffn_pre: HcPre.Config
        hc_post: HcPost.Config

    def __init__(self, config: Config):
        super().__init__()
        cfg = config

        self.moe_enabled = True

        self.attention = cfg.attention.build()
        self.attention_norm = cfg.attention_norm.build()
        self.ffn_norm = cfg.ffn_norm.build()
        self.moe = cfg.moe.build()

        self.hc_attn_pre = cfg.hc_attn_pre.build()
        self.hc_ffn_pre = cfg.hc_ffn_pre.build()
        self.hc_post = cfg.hc_post.build()

    def forward(
        self,
        x: torch.Tensor,
        input_ids: torch.Tensor,
        attention_metadata: DeepSeekV4Metadata | None,
        positions: torch.Tensor | None = None,
    ):
        residual = x
        x, post, comb = self.hc_attn_pre(x)
        x = self.attention(self.attention_norm(x), attention_metadata, positions)
        x = self.hc_post(x, residual, post, comb)
        residual = x
        x, post, comb = self.hc_ffn_pre(x)
        x = self.moe(self.ffn_norm(x), input_ids=input_ids)
        x = self.hc_post(x, residual, post, comb)
        return x


def _check_indexer_teacher_pair(override) -> None:
    """Reject half of the SMLAG/SLIKG bridge before building any modules.

    Quantization replaces the BF16 config nodes before the override pass, but its
    recipe still declares these ports (and may legitimately leave exact BF16
    entries unmatched). Check the requested contract, rather than requiring a
    particular concrete BF16 config type.
    """
    requested = {(entry if isinstance(entry, str) else entry[0]).split("=", 1)[0] for entry in override.imports or ()}
    prefix = "torchtitan_npu.override.deepseek_v4."
    provider = prefix + "sparse_attn.asc" in requested
    consumers = {prefix + "lightning_indexer." + backend for backend in ("asc", "pypto", "pypto_pro")}
    consumer = bool(requested & consumers)
    if provider != consumer:
        raise ValueError(
            "DeepSeek V4 fused indexer teacher requires sparse_attn.asc and one of "
            "lightning_indexer.{asc,pypto,pypto_pro} together: SMLAG provides the teacher "
            "and SLIKG consumes it. Enable both or neither, including quantized recipes. "
            f"Requested teacher ports: {sorted(requested & (consumers | {prefix + 'sparse_attn.asc'}))}"
        )


class DeepSeekV4Model(DeepSeekV4MTPDecoder):
    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV4MTPDecoder.Config):
        vocab_size: int
        compress_ratios: tuple[int, ...]
        n_layers: int
        # Model-level DSA window mirror: the native geometry probes read it off
        # the config (upstream consolidates it here); derived from the layer
        # attention configs during update_from_config when unset.
        window_size: int | None = None

        def update_from_config(self, *, config, **kwargs):
            _check_indexer_teacher_pair(config.override)
            if hasattr(config, "training"):
                seq_len = config.training.seq_len
                for _, rope_cfg, _, _ in self.traverse(RoPE.Config):
                    setattr(rope_cfg, "max_seq_len", seq_len)  # noqa: B010

            DeepSeekV4MTPDecoder.Config.update_from_config(self, config=config, **kwargs)
            if self.window_size is None:
                for layer in [*self.layers, *getattr(self, "mtp_layers", ())]:
                    window = getattr(layer.attention, "window_size", None)
                    if window is not None:
                        self.window_size = window
                        break
            parallelism = config.parallelism
            training = getattr(config, "training", None)
            local_batch_size = getattr(training, "local_batch_size", 1)
            if parallelism.context_parallel_degree > 1 and local_batch_size != 1:
                # CP addresses one packed row per rank: the permutation, the routing tables and
                # the kernels' ragged layout are all defined on a single sequence, so a batched
                # row is refused here rather than per forward call.
                raise ValueError(
                    "DeepSeek V4 runs context parallelism on one packed row per rank "
                    f"(training.local_batch_size=1), got {local_batch_size}"
                )

            tp = parallelism.tensor_parallel_degree
            if tp > 1:
                for i in range(self.n_layers):
                    layer_cfg = self.layers[i]
                    n_heads = layer_cfg.attention.n_heads
                    if n_heads % tp != 0:
                        raise ValueError(f"n_heads ({n_heads}) must be divisible by tp ({tp})")
                    n_groups = layer_cfg.attention.n_groups
                    if n_groups % tp != 0:
                        raise ValueError(f"n_groups ({n_groups}) must be divisible by tp ({tp})")

            # Context parallel is supported on the AscendC fused path only: the
            # core's own metadata (its records depend on the frames) derives the
            # rank-local frames when the model's preprocessing hands the CP mesh
            # to the seam, and only the fused kernels take those frames through
            # their own metadata.  The compressor is CP-agnostic either way: its
            # carry is applied by ``ContextParallelCompressor`` outside it.
            from .sharding import set_deepseek_v4_sharding_config

            set_deepseek_v4_sharding_config(
                self,
                enable_sp=parallelism.enable_sequence_parallel,
                enable_ep=parallelism.expert_parallel_degree > 1,
            )
            if parallelism.context_parallel_degree > 1:
                from torchtitan_npu.models.deepseek_v4.context_parallel import ContextParallelConverter

                ContextParallelConverter.Config().build().convert(self)

        # Backport https://github.com/pytorch/torchtitan/pull/4441 and
        # https://github.com/pytorch/torchtitan/pull/6325 (causal/document pairs),
        # https://github.com/pytorch/torchtitan/pull/6372 (Indexer forward/backward).
        # Remove this estimator and the TrainerEx batch accounting after updating
        # the pinned TorchTitan to a version that provides batch FLOPs estimation.
        def attention_flops_for_documents(self, document_lengths: list[int]) -> int:
            flops = 0
            pair_counts: dict[tuple[int, int | None], int] = {}
            for layer in (*self.layers, *self.mtp_layers):
                attention = layer.attention
                inner = attention.inner_attention
                window_key = (1, inner.window_size)
                if window_key not in pair_counts:
                    pair_counts[window_key] = _causal_pairs(document_lengths, 1, limit=inner.window_size)
                attention_pairs = pair_counts[window_key]

                ratio = attention.compress_ratio
                if ratio > 1:
                    prefix_key = (ratio, None)
                    if prefix_key not in pair_counts:
                        pair_counts[prefix_key] = _causal_pairs(document_lengths, ratio)
                    prefix_pairs = pair_counts[prefix_key]

                    if attention.indexer is None:
                        attention_pairs += prefix_pairs
                    else:
                        selected_key = (ratio, inner.index_topk)
                        if selected_key not in pair_counts:
                            pair_counts[selected_key] = _causal_pairs(document_lengths, ratio, limit=inner.index_topk)
                        selected_pairs = pair_counts[selected_key]
                        attention_pairs += selected_pairs
                        indexer = attention.indexer
                        index_dim = indexer.num_index_heads * indexer.index_head_dim
                        flops += 2 * index_dim * prefix_pairs
                        if inner.aux_loss is not None:
                            flops += 4 * index_dim * selected_pairs

                flops += 12 * attention.n_heads * attention.head_dim * attention_pairs
            return flops

        def get_nparams_and_flops(self, model: nn.Module, seq_len: int) -> tuple[int, int]:
            deepseek_v4_model = cast("DeepSeekV4Model", model)
            first_attention = self.layers[0].attention
            head_dims = 2 * first_attention.head_dim
            nparams, num_flops_per_token = get_moe_model_nparams_and_flops(
                self,
                deepseek_v4_model,
                first_attention.n_heads,
                head_dims,
                seq_len,
            )

            num_flops_per_token -= 6 * len(self.layers) * first_attention.n_heads * head_dims * seq_len

            num_flops_per_token += self.attention_flops_for_documents([seq_len]) // seq_len

            model_mtp_layers = deepseek_v4_model.mtp_layers
            if model_mtp_layers is not None:
                lm_head = cast("nn.Module", deepseek_v4_model.lm_head)
                num_flops_per_token += 6 * len(model_mtp_layers) * sum(param.numel() for param in lm_head.parameters())
                num_flops_per_token += (
                    6
                    * (self.hc_mult - 1)
                    * sum(
                        param.numel()
                        for mtp_layer in model_mtp_layers
                        for param in cast("DeepSeekV4MTPTransformerBlock", mtp_layer).h_proj.parameters()
                    )
                )

            return nparams, num_flops_per_token

    def __init__(self, config: Config):
        super().__init__(config)

        self.lora_config = getattr(config, "lora", None)

    def preprocess_inputs(
        self,
        input_dict: dict[str, torch.Tensor],
        labels: torch.Tensor,
        *,
        parallel_dims: Any,
        device: torch.device,
        parallelism: Any,
        max_num_documents: int | None = None,
        max_context_length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Prepare the MTP batch on the global row, then shard both for context parallel.

        The base seam (upstream #4116) builds each attention backend's metadata
        once per microbatch and shards the inputs for context parallel.  The MTP
        depths' rolled tokens have to be derived from the *global* row — a shift
        across a shard boundary is not a shift — so they are prepared here,
        before the base call, and cut by the same ``cp_shard`` afterwards: the
        layout is the permutation that shard shards by, so the depths land on the
        rows that predict them (a local slice, no communication).

        The layout itself -- **a per-document token order**, named by
        ``--parallelism.context-parallel-load-balancer`` (``doc_chunk`` or ``doc_zigzag``) -- is
        the seam's: the shard builds its balancer from the row and permutes the replicated row
        before slicing, so no rank moves anything.  The depths ride the same shard,
        handed the same row's positions, so the two agree row for row by
        construction.  Without context parallel or without MTP depths nothing changes.
        """
        cp_mesh = parallel_dims.get_mesh("cp") if parallel_dims.cp_enabled else None
        positions = input_dict.get("positions")
        mtp_batch = None
        if cp_mesh is not None and self.mtp_layers is not None:
            mtp_batch = prepare_mtp_batch(
                input_dict["input"],
                labels,
                positions,
                len(self.mtp_layers),
            )

        inputs, labels, extra_kwargs = super().preprocess_inputs(  # pyrefly: ignore [not-callable]
            input_dict,
            labels,
            parallel_dims=parallel_dims,
            device=device,
            parallelism=parallelism,
            max_num_documents=max_num_documents,
            max_context_length=max_context_length,
        )
        if mtp_batch is not None:
            # Narrowing for the type checker: the branch above only builds the batch with a mesh.
            assert cp_mesh is not None, "the MTP batch is only prepared under context parallel"
            # The batch rides the same shard the inputs did: the permutation ``_cp_shard`` built for
            # this batch is the layout, and re-deriving it here would risk a second, different one.
            tensors, _ = cp_shard(
                cp_mesh,
                tuple(mtp_batch),
                None,
                parallelism.context_parallel_load_balancer,
                1,
                permutation=getattr(self, "_cp_permutation", None),  # pyrefly: ignore [unexpected-keyword]
            )
            extra_kwargs["mtp_batch"] = MTPBatch(*tensors)
        return inputs, labels, extra_kwargs


class GraphTrainerDeepSeekV4Model(DeepSeekV4Model):
    """DeepSeek V4 model variant for the GraphTrainer compilation path.

    Wraps ``init_states`` with ``disable_active_parametrization`` so that
    lazy-init parametrizations (e.g., RoPE freq buffers) are materialized
    before the FX tracer records the graph.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV4Model.Config):
        pass

    def prepare_aclgraph(self, **kwargs) -> None:
        """Prepare this instance only when the ACLGraph pass is enabled."""
        from .aclgraph import prepare_aclgraph_model

        prepare_aclgraph_model(self, **kwargs)

    def init_states(
        self,
        *,
        buffer_device: torch.device | None = None,
    ) -> None:
        from torchtitan.experiments.graph_trainer.simple_fsdp import (
            disable_active_parametrization,
        )

        with disable_active_parametrization():
            super().init_states(buffer_device=buffer_device)
