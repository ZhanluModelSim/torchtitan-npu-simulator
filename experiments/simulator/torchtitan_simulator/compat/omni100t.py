# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Closed-document labels and optional capture boundaries for Omni100T DSA."""

import torch
from torchtitan.components.loss import IGNORE_INDEX


def document_labels(tokens: torch.Tensor) -> torch.Tensor:
    """Shift within the document. Never supervise the next synthetic sample."""
    labels = torch.full_like(tokens, IGNORE_INDEX)
    labels[:, :-1] = tokens[:, 1:]
    return labels


def _rotary_factors(pos: torch.Tensor, half: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    from torchtitan_npu.models.omni100t.layers import rotary_tables

    cos, sin = rotary_tables(pos, half, theta)
    # npu_rotary_mul "half" rotates cat(-x2, x1). Both halves use the
    # same coefficients, with factors broadcast over batch and heads.
    return torch.cat((cos, cos), -1)[None, None], torch.cat((sin, sin), -1)[None, None]


def install_vocab_routing(scope):
    """Meta cannot read peer counts. Rotate the remainder to balance request and reply totals."""
    from torchtitan_npu.models.omni100t import vocabulary
    from torchtitan_simulator.capture.collective_facts import uniform_split_rows
    from torchtitan_simulator.capture.comm_events import collective_dependencies, explicit_gradient_reduction
    from torchtitan_simulator.compat.system3_engram import _exchange_engram_rows

    route_ids = vocabulary._route_ids
    exchange = vocabulary._exchange

    def gradient_reduction(fn):
        def wrapped(grad, mesh):
            with explicit_gradient_reduction():
                return fn(grad, mesh)

        return wrapped

    def balanced_exchange(tensor, mesh, sends, receives):
        if not tensor.is_meta:
            return exchange(tensor, mesh, sends, receives)
        return _exchange_engram_rows(tensor, mesh, sends, receives, source="omni_vocab_balanced_lookup_v1")

    def balanced_route(flat, destinations, mesh, valid_owners):
        if not destinations.is_meta:
            return route_ids(flat, destinations, mesh, valid_owners)
        size = mesh.size()
        counts = torch.zeros(size, dtype=torch.int64, device=destinations.device)
        counts.scatter_add_(0, destinations, torch.ones_like(destinations))
        ones = uniform_split_rows(size, 1)
        incoming = balanced_exchange(counts, mesh, ones, ones)
        order = torch.argsort(destinations)
        # Contiguous Shard(0) assigns no rows to some trailing ranks.
        # These ranks can request rows but cannot service any lookups.
        if valid_owners == 0 and destinations.numel():
            raise ValueError("Non-empty vocabulary exchange without a row owner")
        active = max(1, valid_owners)
        base, remainder = divmod(destinations.numel(), active)
        if valid_owners == size and not remainder:
            sends = receives = uniform_split_rows(size, base)
        else:
            sends = [
                [base + int((dst - src) % active < remainder) if dst < valid_owners else 0 for dst in range(size)]
                for src in range(size)
            ]
            receives = [list(col) for col in zip(*sends, strict=True)]
        requests = flat.index_select(0, order)
        with collective_dependencies(incoming):
            ids = balanced_exchange(requests, mesh, sends, receives)
        return ids, sends, receives, order

    for name in ("_reduce_weight_grad", "_reduce_replica_grad"):
        scope.replace(vocabulary, name, gradient_reduction(getattr(vocabulary, name)))
    scope.replace(vocabulary, "_exchange", balanced_exchange)
    scope.replace(vocabulary, "_route_ids", balanced_route)


def install_omni_fusions(scope) -> dict[str, str]:
    import torch_npu

    from torchtitan_npu.models.omni100t import layers
    from torchtitan_npu.override.common.token_dispatcher import AscAllToAllTokenDispatcher
    from torchtitan_simulator.compat.attention import causal_fusion_attention_v3, masked_fusion_attention_v3
    from torchtitan_simulator.compat.norm import install_meta_norm_autograd
    from torchtitan_simulator.compat.omni_fast_weights import install_fast_weights
    from torchtitan_simulator.compat.omni_mhc import fused_pre
    from torchtitan_simulator.compat.permute import install_meta_permute_autograd
    from torchtitan_simulator.compat.sys2mot_mhc import mhc_expand
    from torchtitan_simulator.compat.virt_swiglu import swiglu_clamp

    class AscChannelDispatcher(AscAllToAllTokenDispatcher):
        def _permute_input(self, tokens, expert_ids):
            # One copy of each token per route, but only one width per
            # assignment. Apply the same stable expert order to both.
            features, widths = tokens.split([tokens.size(1) - self.top_k, self.top_k], dim=1)
            rows, restore = super()._permute_input(features.contiguous(), expert_ids)
            ordered, _ = super()._permute_input(widths.detach().reshape(-1, 1), expert_ids.reshape(-1, 1))
            return torch.cat((rows, ordered), dim=1), restore

    sequential_ep = layers.MoE._ep_experts

    exchange_stream = None

    def ep_experts(self, x, packed, weights, ids, counts):
        nonlocal exchange_stream
        dispatcher = self.token_dispatcher
        if len(self.shared) != 1 or dispatcher.ep_mesh is None:
            return sequential_ep(self, x, packed, weights, ids, counts)

        # Both shared projections depend only on local tokens. Feed EP
        # from the main stream, then join before consuming each result.
        # One exchange stream per capture prevents cross-layer reordering.
        device = torch.get_device_module(x.device)
        if exchange_stream is None:
            exchange_stream = device.Stream()
        main = device.current_stream()
        shared = self.shared[0]
        gate = shared_output = None

        # Order the two independent submissions around the EP launches.
        # In reverse, unpermute_grad can then issue before the shared
        # down/up gradients, and dispatch's inverse before the gate gradient.
        def project_gate():
            nonlocal gate
            with device.stream(main):
                gate = shared.w1(x)

        def finish_shared():
            nonlocal shared_output
            with device.stream(main):
                shared_output = shared.w2(layers.gated_activation(shared.w3(x), gate))

        exchange_stream.wait_stream(main)
        with device.stream(exchange_stream):
            payload, local_counts, metadata = dispatcher.dispatch(
                packed, weights, ids, counts, before_dispatch=project_gate
            )
            device.retain_backward_stream(payload, packed, weights)
            if metadata.routed_scores_R is not None:
                device.retain_backward_stream(metadata.routed_scores_R, packed, weights)
        main.wait_stream(exchange_stream)
        routed = self._grouped_experts(payload, local_counts, routed_scores=metadata.routed_scores_R)
        exchange_stream.wait_stream(main)
        with device.stream(exchange_stream):
            output = dispatcher.combine(routed, metadata, x, after_combine_launch=finish_shared)
            device.retain_backward_stream(output, routed, weights, x)
        main.wait_stream(exchange_stream)
        if shared_output is None:
            raise RuntimeError("Omni EP did not execute its shared expert")
        return output, shared_output

    def expand(stream, matrix, post, y):
        # The shared expansion takes [source, destination]. Omni stores
        # [destination, source]. A transpose preserves both gradient paths.
        return mhc_expand(stream, matrix.transpose(-1, -2), post, y)

    def activation(up, gate):
        return swiglu_clamp(up, gate, None)

    def rms_norm(self, x):
        return torch_npu.npu_rms_norm(x, self.weight.to(x.dtype), self.eps)[0]

    def rotate(self, x, theta):
        # All layers share positions in a single document. A fresh
        # SequenceState on each forward prevents warmup graph reuse.
        tables = self.cache.rotary_tables
        half = x.shape[-1] // 2
        key = (half, theta)
        if key not in tables:
            tables[key] = _rotary_factors(self.pos, half, theta)
        return torch_npu.npu_rotary_mul(x, *tables[key], rotary_mode="half")

    install_fast_weights(scope)
    status = install_meta_norm_autograd(scope)
    permute = install_meta_permute_autograd(scope)
    scope.replace(layers, "ChannelDispatcher", AscChannelDispatcher)
    scope.replace(layers.MoE, "_ep_experts", ep_experts)
    scope.replace(layers, "gated_activation", activation)
    scope.replace(layers.StreamMix, "_pre", fused_pre)
    scope.replace(layers, "expand_streams", expand)
    scope.replace(layers, "masked_gqa", masked_fusion_attention_v3)
    scope.replace(layers.RMSNorm, "forward", rms_norm)
    scope.replace(layers.StepCtx, "rotate", rotate)
    scope.replace(layers, "causal_gqa", causal_fusion_attention_v3)
    return {
        "omni100t_masked_attention": "npu_fusion_attention_v3 BNSD full exclusion mask",
        "omni100t_causal_attention": "npu_fusion_attention_v3 BNSD",
        "rms_norm_meta_autograd": status,
        "omni100t_ep_schedule": "native forward and backward EP streams with shared expert overlap",
        "omni100t_rotary": "npu_rotary_mul half-mode",
        "token_permute_meta_autograd": permute,
        "omni100t_fast_weights": "virtual chunked delta rule for complete chunks with fresh state",
        "omni100t_virtual_boundaries": "Omni mHC pre with unclamped Sinkhorn, stream expansion, unclamped SwiGLU",
    }
