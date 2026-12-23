# Pending upstream PR: https://github.com/pytorch/torchtitan/pull/3634
# Pending upstream PR: https://github.com/pytorch/torchtitan/pull/4095

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Hash routing and SwiGLU clamping for the common MoE (DeepSeek-V4).

Adds ``hash`` / ``vocab_size`` to ``TokenChoiceTopKRouter.Config``, an
``input_ids`` argument to ``MoE.forward``, and the ``"sqrtsoftplus"`` score
function; adds an optional ``swiglu_limit`` to ``GroupedExperts`` (routed
experts) and ``FeedForward`` (shared experts) with the DeepSeek-V4 clamp
(``up`` in ``[-limit, limit]``, ``gate`` capped at ``limit`` — the same
clamp as transformers / the inference repo; 0 disables).  The config
factories gain a ``swiglu_limit`` passthrough.  Swaps the originals at
import time so downstream code keeps using the upstream names; non-hash
configs and the default 0.0 clamp take the byte-identical upstream path.
The multimodal V4.1 router keeps two extensions of its own (upstream V4.1 is
text-only, so neither has an upstream counterpart): ``vision_enabled`` adds the
``bias_vl`` choice bias, which replaces the load-balancing bias on image-masked
tokens and is a plain parameter the MoE balancing hook never updates, and
``MoE.forward`` threads the ``image_mask`` down to it.  ``sorted_topk`` restores
the reference's descending selection order, since the pinned router selects
unsorted.

Dispatchers exposing ``prefetch_expert_weights`` receive the current expert
weights through ``dispatch`` and return staged weights in their metadata.
This keeps dispatcher and expert overrides independent; other dispatchers
keep the direct expert call.

``config_utils`` is deliberately imported inside ``apply()``, after the
class swaps, so its module-level imports bind the patched classes — keep
the swap-then-import order.
"""

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import spmd_types as spmd
import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor
from torch.func import functional_call
from torchtitan.distributed.spmd_types import maybe_set_sparse_mesh, spmd_mesh_size
from torchtitan.distributed.utils import get_spmd_backend
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.moe import (
    GroupedExperts,
    MoE,
    RoutedExperts,
    TokenChoiceTopKRouter,
)

__all__ = ["HashMoE", "HashRouter"]


def _build_hash_routing_table(vocab_size, num_experts, top_k, device=None, chunk_size=8192):
    if top_k > num_experts:
        raise ValueError(f"top_k ({top_k}) must be <= num_experts ({num_experts})")
    tid2eid = torch.empty((vocab_size, top_k), dtype=torch.long, device=device)
    for start in range(0, vocab_size, chunk_size):
        end = min(start + chunk_size, vocab_size)
        tid2eid[start:end] = torch.rand((end - start, num_experts), device=device).topk(top_k, dim=-1).indices
    return tid2eid


class HashRouter(TokenChoiceTopKRouter):
    """TokenChoiceTopKRouter with optional DSV4 hash routing.

    When ``hash`` is set, tokens are routed by a fixed tid->expert table
    (``tid2eid``) instead of score top-k; ``expert_bias_E`` is not applied on
    hash layers.  ``vocab_size`` is required iff ``hash``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(TokenChoiceTopKRouter.Config):
        hash: bool = False
        vocab_size: int | None = None
        # Multimodal extension: add the ``bias_vl`` image-masked choice bias.
        vision_enabled: bool = False
        # Select the top-k in descending score order (the reference's order, which the
        # routed-index digests depend on) instead of the pinned unsorted selection.
        sorted_topk: bool = False
        score_func: Literal[  # pyrefly: ignore [bad-override]
            "softmax", "sigmoid", "sqrtsoftplus"
        ] = "sigmoid"

    def __init__(self, config: Config):
        super().__init__(config)
        self.hash = config.hash
        self.vocab_size = config.vocab_size
        self.sorted_topk = config.sorted_topk
        self.bias_vl = (
            torch.nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32)) if config.vision_enabled else None
        )
        if self.hash:
            if config.vocab_size is None:
                raise ValueError("hash routing requires vocab_size.")
            self.register_buffer(
                "tid2eid",
                _build_hash_routing_table(self.vocab_size, self.num_experts, self.top_k),
                persistent=True,
            )

    def _init_self_buffers(self, *, buffer_device=None):
        if self.hash:
            if buffer_device is None:
                buffer_device = self.tid2eid.device
            with torch.device(buffer_device):  # pyrefly: ignore [no-matching-overload]
                self.tid2eid = _build_hash_routing_table(
                    self.vocab_size,
                    self.num_experts,
                    self.top_k,
                    device=buffer_device,
                )

    def reset_parameters(self) -> None:
        # ``bias_vl`` starts at zero; it is not part of the score gate, so no gate
        # initialization applies to it.
        bias_vl = getattr(self, "bias_vl", None)
        if bias_vl is not None:
            torch.nn.init.zeros_(bias_vl)

    def _select_experts(self, scores_for_choice: torch.Tensor) -> torch.Tensor:
        return scores_for_choice.topk(self.top_k, dim=-1, sorted=self.sorted_topk)[1]

    def forward(self, x_BLD, expert_bias_E=None, *, input_ids=None, image_mask=None):
        # Compute gate in float32 to help stability of expert load balancing
        # (torchtitan TokenChoiceTopKRouter pattern).
        with torch.autocast(device_type=x_BLD.device.type, dtype=torch.float32):
            scores = self.gate(x_BLD)
        if isinstance(scores, DTensor):
            scores = scores.to_local()
        if isinstance(expert_bias_E, DTensor):
            expert_bias_E = expert_bias_E.to_local()

        # scores is already float32 from the autocast above.
        if self.score_func == "sigmoid":
            scores = torch.sigmoid(scores)
        elif self.score_func == "softmax":
            scores = F.softmax(scores, dim=-1)
        elif self.score_func == "sqrtsoftplus":
            # Use the baseline's ``F.softplus`` expression directly. Equivalent
            # formulas can round differently near top-k decision boundaries.
            scores = F.softplus(scores).sqrt()
        else:
            raise NotImplementedError(f"Unknown score function {self.score_func}")

        if self.hash:
            if input_ids is None:
                raise ValueError("input_ids is required for DSV4 hash routing.")
            selected_experts_indices = self.tid2eid[input_ids]
        else:
            choice_bias = scores.new_zeros(self.num_experts) if expert_bias_E is None else expert_bias_E
            # Multimodal extension: on image-masked tokens the vision bias replaces the
            # load-balancing bias in the choice.  ``bias_vl`` is a plain parameter, so
            # the balancing hook (which updates ``expert_bias_E``) never touches it.
            if image_mask is not None and self.bias_vl is not None:
                choice_bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl, choice_bias)
            scores_for_choice = scores + choice_bias
            # Apply node-limited routing if configured (upstream behavior).
            if self.num_expert_groups is not None:
                scores_for_choice = self._get_node_limited_routing_scores(scores_for_choice)
            selected_experts_indices = self._select_experts(scores_for_choice)

        top_scores = scores.gather(dim=-1, index=selected_experts_indices)

        if self._debug_force_load_balance:
            selected_experts_indices, top_scores = self._debug_force_load_balance_routing(scores)

        if self.route_norm:
            denominator = top_scores.sum(dim=-1, keepdim=True) + 1e-20
            top_scores = top_scores / denominator
        top_scores = top_scores * self.route_scale

        return top_scores, selected_experts_indices, scores


class HashMoE(MoE):
    """MoE whose forward threads an optional ``input_ids`` to the router.

    ``Config`` is redefined so ``build()`` instantiates this class rather than
    the upstream ``MoE`` (the inherited alias would construct the base).
    """

    @dataclass(kw_only=True, slots=True)
    class Config(MoE.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)
        # [TODO] need to add https://github.com/pytorch/torchtitan/pull/3634
        if getattr(self.router, "hash", False):
            self.expert_bias_E = None

    def forward(
        self,
        x_BLD: torch.Tensor,
        *,
        input_ids: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward through the router and experts.

        The body mirrors upstream ``MoE.forward``.  Both keywords are optional and
        belong to the two models that extend the shared stack, so a model that has
        neither passes neither: ``input_ids`` is read only by the router's hash path
        (DSV4, whose every hash layer needs it) and ``image_mask`` only by its
        multimodal vision bias (DSV4.1's multimodal flavor).  The router holds both
        requirements itself -- it rejects a hash layer without ``input_ids`` -- so a
        caller cannot silently drop an argument its configuration depends on.
        """
        _B, L, _D = x_BLD.shape
        sp_size = getattr(self.routed_experts.token_dispatcher, "sp_size", 1)
        # Older TorchTitan dispatchers reconstruct the sequence after SP. Keep
        # the padded local length explicit so the combine operation can restore
        # the same shape; newer dispatchers ignore these optional arguments.
        legacy_seq_padding = hasattr(self, "seq_dim_tp_sharded")
        num_local_tokens_after_seq_dim_padding = None
        if not isinstance(x_BLD, DTensor) and getattr(self, "seq_dim_tp_sharded", False):
            seq_pad = 0
            seq_dim_pad_tokens = 0
            if legacy_seq_padding:
                num_local_tokens_after_seq_dim_padding = _B * L
        else:
            seq_pad = sp_size - L if sp_size > L else 0
            if seq_pad:
                x_BLD = F.pad(x_BLD, (0, 0, 0, seq_pad))
                L = L + seq_pad
            seq_dim_pad_tokens = (-L) % sp_size
            if legacy_seq_padding:
                local_batch_size = x_BLD._local_tensor.shape[0] if isinstance(x_BLD, DTensor) else _B
                if local_batch_size != _B:
                    raise NotImplementedError(
                        "Legacy sequence-dimension padding requires an unsharded batch; "
                        "DP-sharded DTensor batches are not supported."
                    )
                num_local_tokens_after_seq_dim_padding = local_batch_size * (L + seq_dim_pad_tokens) // sp_size

        (
            topk_scores_BLK,
            topk_expert_ids_BLK,
            scores_BLE,
        ) = self.router(
            x_BLD,
            getattr(self, "expert_bias_E", None),
            input_ids=input_ids,
            image_mask=image_mask,
        )

        routing_map_BLE = torch.zeros_like(scores_BLE, dtype=torch.bool).scatter_(
            -1,
            topk_expert_ids_BLK,
            True,
        )
        num_local_tokens_per_expert_E = routing_map_BLE.sum(dim=(0, 1))

        if self.training:
            with torch.no_grad():
                token_count = num_local_tokens_per_expert_E
                if isinstance(self.tokens_per_expert_E, DTensor) and not isinstance(token_count, DTensor):
                    token_count = DTensor.from_local(
                        token_count,
                        self.tokens_per_expert_E.device_mesh,
                        self.tokens_per_expert_E.placements,
                        run_check=False,
                    )
                self.tokens_per_expert_E.add_(token_count)

        routed_expert_kwargs = {}
        if num_local_tokens_after_seq_dim_padding is not None:
            routed_expert_kwargs["num_local_tokens_after_seq_dim_padding"] = num_local_tokens_after_seq_dim_padding
        out_BLD = self.routed_experts(
            x_BLD,
            topk_scores_BLK,
            topk_expert_ids_BLK,
            num_local_tokens_per_expert_E,
            **routed_expert_kwargs,
        )

        shared_out_BLD = self.shared_experts(x_BLD) if self.shared_experts is not None else None

        if shared_out_BLD is not None:
            out_BLD = out_BLD + shared_out_BLD

        if seq_dim_pad_tokens:
            out_BLD = out_BLD[:, :L, :]

        if seq_pad:
            out_BLD = out_BLD[:, : L - seq_pad, :]

        return out_BLD


class _RouterScoreAbsorbingRoutedExperts(RoutedExperts):
    """RoutedExperts that absorbs dispatcher-aligned router scores before w2."""

    @dataclass(kw_only=True, slots=True)
    class Config(RoutedExperts.Config):
        pass

    def forward(
        self,
        x_BLD: torch.Tensor,
        topk_scores_BLK: torch.Tensor,
        topk_expert_ids_BLK: torch.Tensor,
        num_local_tokens_per_expert_E: torch.Tensor,
        *,
        num_local_tokens_after_seq_dim_padding: int | None = None,
    ) -> torch.Tensor:
        B, L, D = x_BLD.shape
        K = topk_scores_BLK.size(-1)
        T = B * L
        # CP + sequence-parallel redistribution may leave gaps between batch rows.
        x_TD = x_BLD.reshape(T, D)

        topk_scores_TK = topk_scores_BLK.view(T, K)
        topk_expert_ids_TK = topk_expert_ids_BLK.view(T, K)
        dispatcher = self.token_dispatcher
        # Pass weights so dispatcher and expert overrides remain independent.
        dispatch_kwargs = {}
        if hasattr(dispatcher, "prefetch_expert_weights"):
            dispatch_kwargs["expert_weights"] = (
                self.inner_experts.w1_EFD,
                self.inner_experts.w3_EFD,
                self.inner_experts.w2_EDF,
            )
        (
            routed_input_RD,
            num_global_tokens_per_local_expert_e,
            metadata,
        ) = dispatcher.dispatch(
            x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            num_local_tokens_per_expert_E,
            **dispatch_kwargs,
        )
        # Patch override: consume scores carried by dispatcher metadata and pass
        # them into grouped experts before the down projection.
        routed_scores_R = getattr(metadata, "routed_scores_R", None)
        staged_weights = getattr(metadata, "staged_weights", None)

        with maybe_set_sparse_mesh():
            if staged_weights is None:
                routed_output_RD = self.inner_experts(
                    routed_input_RD,
                    num_global_tokens_per_local_expert_e,
                    routed_scores_R=routed_scores_R,
                )
            else:
                # functional_call(module, substitutions, args, kwargs)
                staged_weights = dict(zip(("w1_EFD", "w3_EFD", "w2_EDF"), staged_weights, strict=True))
                routed_output_RD = functional_call(
                    self.inner_experts,
                    staged_weights,
                    (routed_input_RD, num_global_tokens_per_local_expert_e),
                    {"routed_scores_R": routed_scores_R},
                    strict=False,
                )

        combine_kwargs = {}
        if num_local_tokens_after_seq_dim_padding is not None:
            combine_kwargs = {
                "num_local_tokens_after_padding": num_local_tokens_after_seq_dim_padding,
                "local_seq_len_after_padding": num_local_tokens_after_seq_dim_padding // B,
            }
        out_TD = dispatcher.combine(routed_output_RD, metadata, x_TD, **combine_kwargs)
        return out_TD.view(B, -1, D)


class _ClampGroupedExperts(GroupedExperts):
    """GroupedExperts with the optional DeepSeek-V4 SwiGLU clamp."""

    @dataclass(kw_only=True, slots=True)
    class Config(GroupedExperts.Config):
        # SwiGLU limit on the gate/up activations; 0 disables the clamp.
        # DeepSeek-V4 uses 10.0 (transformers config default).
        swiglu_limit: float = 0.0

    def __init__(self, config: Config):
        super().__init__(config)
        self.swiglu_limit = config.swiglu_limit

    def forward(
        self,
        x_RD: torch.Tensor,
        num_tokens_per_expert_E: torch.Tensor,
        *,
        routed_scores_R: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Raw expert computation; the gate/up grouped-mms are clamped
        before the SiLU when ``swiglu_limit > 0``."""
        if isinstance(self.w1_EFD, DTensor):
            # Convert parameters from DTensors to plain Tensors, to work with
            # dynamic-shape inputs in EP which cannot be easily expressed as DTensors.
            w1_EFD = self.w1_EFD.to_local()
            assert isinstance(self.w2_EDF, DTensor)
            w2_EDF = self.w2_EDF.to_local()
            assert isinstance(self.w3_EFD, DTensor)
            w3_EFD = self.w3_EFD.to_local()
        else:
            w1_EFD = self.w1_EFD
            w2_EDF = self.w2_EDF
            w3_EFD = self.w3_EFD

        offsets_E = torch.cumsum(num_tokens_per_expert_E, dim=0, dtype=torch.int32)
        if get_spmd_backend() == "spmd_types" and spmd.is_type_checking() and spmd_mesh_size("ep") == 1:
            for axis in ("dp", "cp"):
                spmd.mutate_type(offsets_E, axis, src=spmd.P, dst=spmd.V)

        g_RF = self._grouped_mm(
            A=x_RD.bfloat16(),
            B_t=w1_EFD.bfloat16().transpose(-2, -1),
            offs=offsets_E,
        )
        u_RF = self._grouped_mm(
            A=x_RD.bfloat16(),
            B_t=w3_EFD.bfloat16().transpose(-2, -1),
            offs=offsets_E,
        )
        if self.swiglu_limit > 0:
            u_RF = torch.clamp(u_RF, min=-self.swiglu_limit, max=self.swiglu_limit)
            g_RF = torch.clamp(g_RF, max=self.swiglu_limit)
        h_RF = F.silu(g_RF) * u_RF
        if routed_scores_R is not None:
            h_RF = (h_RF.float() * routed_scores_R.float().reshape(-1, 1)).to(h_RF.dtype)
        return self._grouped_mm(
            A=h_RF,
            B_t=w2_EDF.bfloat16().transpose(-2, -1),
            offs=offsets_E,
        ).type_as(x_RD)


class _ClampFeedForward(FeedForward):
    """FeedForward (shared expert) with the optional SwiGLU clamp."""

    @dataclass(kw_only=True, slots=True)
    class Config(FeedForward.Config):
        swiglu_limit: float = 0.0

    def __init__(self, config: Config):
        super().__init__(config)
        self.swiglu_limit = config.swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.w1(x)
        up = self.w3(x)
        if self.swiglu_limit > 0:
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)
        return self.w2(F.silu(gate) * up)


def _as_config(config, config_type, **overrides):
    """Rebuild a config while retaining fields shared across upstream schemas."""
    field_names = {config_field.name for config_field in dataclasses.fields(config_type)}
    values = {name: getattr(config, name) for name in field_names if hasattr(config, name)}
    values.update(overrides)
    return config_type(**values)


def _clamp_make_routed_experts_config(
    *,
    swiglu_limit: float = 0.0,
    absorb_router_scores: bool = True,
    **kwargs,
):
    """``make_routed_experts_config`` with the clamp passthrough."""
    cfg = _original_make_routed_experts_config(**kwargs)
    dispatcher_config = cfg.token_dispatcher
    # Only the dispatcher configs extended by the NPU patch understand this
    # option.  HybridEP and MinimalAsyncEP intentionally retain upstream
    # schemas, so passing the field to them would fail during config
    # construction before a model can report which backend is unsupported.
    dispatcher_fields = {field.name for field in dataclasses.fields(dispatcher_config)}
    if "absorb_router_scores" in dispatcher_fields:
        dispatcher_config = dataclasses.replace(
            dispatcher_config,
            absorb_router_scores=absorb_router_scores,
        )
    if "expert_hidden_dim" in dispatcher_fields:
        # Weight-transport dispatchers size their heap from the expert FFN width.
        dispatcher_config = dataclasses.replace(
            dispatcher_config,
            expert_hidden_dim=cfg.inner_experts.hidden_dim,
        )
    inner_experts = cfg.inner_experts
    if isinstance(inner_experts, _ClampGroupedExperts.Config):
        inner_experts = dataclasses.replace(inner_experts, swiglu_limit=swiglu_limit)
    else:
        inner_experts = _as_config(inner_experts, _ClampGroupedExperts.Config, swiglu_limit=swiglu_limit)
    return dataclasses.replace(cfg, inner_experts=inner_experts, token_dispatcher=dispatcher_config)


def _clamp_make_ffn_config(*, swiglu_limit: float = 0.0, **kwargs):
    """``make_ffn_config`` with the clamp passthrough."""
    cfg = _original_make_ffn_config(**kwargs)
    if isinstance(cfg, _ClampFeedForward.Config):
        return dataclasses.replace(cfg, swiglu_limit=swiglu_limit)
    return _as_config(cfg, _ClampFeedForward.Config, swiglu_limit=swiglu_limit)


# Assigned in ``apply()`` before the clamp factories are ever called; declared
# at module scope so type checkers see the names.
_original_make_routed_experts_config: Callable[..., Any] = lambda **kwargs: None
_original_make_ffn_config: Callable[..., Any] = lambda **kwargs: None


# Swap the originals so ``torchtitan.models.common.moe`` resolves to the
# extended classes (see the module docstring).  Modules imported after this
# patch binds the new classes; ``hash=False`` and the default 0.0 clamp keep
# the upstream behavior.


def apply() -> None:
    import torchtitan.models.common.feed_forward
    import torchtitan.models.common.moe

    # Swap the classes BEFORE ``config_utils`` is imported: its module-level
    # ``from torchtitan.models.common.moe import GroupedExperts`` (and
    # ``from ...feed_forward import FeedForward``) then binds the patched
    # classes, so the factories build the clamped configs.  Importing it
    # earlier would freeze the originals into its namespace and the
    # factories would keep building unpatched configs.
    torchtitan.models.common.moe.TokenChoiceTopKRouter = HashRouter
    torchtitan.models.common.moe.MoE = HashMoE
    torchtitan.models.common.moe.GroupedExperts = _ClampGroupedExperts
    torchtitan.models.common.moe.RoutedExperts = _RouterScoreAbsorbingRoutedExperts
    torchtitan.models.common.feed_forward.FeedForward = _ClampFeedForward

    import torchtitan.models.common.config_utils

    # The swaps above are import-time attributes of the patched modules, so a
    # ``config_utils`` that was already imported earlier in the process (any
    # prior test or model registry import) keeps its own module-level bindings
    # frozen on the originals. Rebind the swapped names there too, or the
    # factories keep building unpatched router/MoE configs and multimodal
    # extensions (``vision_enabled`` / ``sorted_topk``) fail their replace().
    torchtitan.models.common.config_utils.GroupedExperts = _ClampGroupedExperts
    torchtitan.models.common.config_utils.RoutedExperts = _RouterScoreAbsorbingRoutedExperts
    torchtitan.models.common.config_utils.MoE = HashMoE
    torchtitan.models.common.config_utils.TokenChoiceTopKRouter = HashRouter

    global _original_make_routed_experts_config, _original_make_ffn_config
    _original_make_routed_experts_config = torchtitan.models.common.config_utils.make_routed_experts_config
    _original_make_ffn_config = torchtitan.models.common.config_utils.make_ffn_config
    torchtitan.models.common.config_utils.make_routed_experts_config = _clamp_make_routed_experts_config
    torchtitan.models.common.config_utils.make_ffn_config = _clamp_make_ffn_config


apply()
