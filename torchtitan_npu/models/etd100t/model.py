"""ETD-100T model using A8 reference geometry.

The implementation keeps the reference block composition small and reuses the
existing TorchTitan MoE machinery for routed/shared experts. KDA and DSA remain
at their A8 reference boundaries; no new fused operator is introduced here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torchtitan.models.common.embedding import Embedding
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.moe import MoE, TokenChoiceTopKRouter
from torchtitan.protocols.model import BaseModel
from torchtitan.protocols.module import Module, ModuleDict, ModuleList

from torchtitan_npu.models.omni100t.host_engram import OmniHostTable

MODALITY_ORDER = ("text", "image", "audio", "video", "3d", "physics")


class EtdEngramHostTable(OmniHostTable):
    """Shared A8 Engram table with device rows and owner-local sparse grads.

    Row sharding comes from ``shard_meta_rows`` over the sparse mesh, so the
    inherited EP-shard ``parallelize`` path is intentionally inert: running
    both would shard the shared table twice.
    """

    def parallelize(self, parallel_dims) -> None:
        del parallel_dims

    def shard_meta_rows(self, dims) -> None:
        """spmd_types variant: the storage mesh is dp_shard, not fsdp."""
        if not self.weight.is_meta:
            raise ValueError("ETD distributed host tables require Meta capture")
        self._ep_mesh = dims.get_mesh("dp_shard")
        axes = ["ep", "efsdp"]
        if dims.dp_replicate_enabled:
            axes.append("dp_replicate")
        self.routing_meshes = tuple(mesh for name in axes if (mesh := dims.get_mesh(name)).size() > 1)
        # Sparse mesh order is [dp_replicate, efsdp, ep]. Owner = id % world,
        # local row = id // world. The first remainder ranks own one extra row.
        self._ep_size = self._ep_mesh.size()
        self._ep_rank = self._ep_mesh.get_local_rank()
        on_device = getattr(self.weight, "_engram_device_sparse", False)
        rows, width = self.weight.shape
        quotient, remainder = divmod(rows, self._ep_size)
        local_rows = quotient + int(self._ep_rank < remainder)
        self.weight = nn.Parameter(
            self.weight.new_empty((local_rows, width)), requires_grad=self.weight.requires_grad
        )
        self._mark_host_weight()
        if on_device:
            self.use_device_rows()


class RMSNorm(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        eps: float = 1e-6

    def __init__(self, config: Config):
        super().__init__()
        self.eps = config.eps
        self.weight = nn.Parameter(torch.ones(config.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class ETDMoERouter(TokenChoiceTopKRouter):
    """Common MoE router without the CPU-only autocast guard.

    The upstream router uses ``torch.autocast(device_type=x.device.type)`` and
    therefore rejects the Meta device used by capture. ETD keeps the same
    float32 gate/softmax/top-k math, but performs the explicit upcast itself.
    """

    def forward(self, x_BLD, expert_bias_E=None, *, input_ids=None, image_mask=None):
        scores_BLE = self.gate(x_BLD).float()
        scores_BLE = torch.softmax(scores_BLE, dim=-1) if self.score_func == "softmax" else torch.sigmoid(scores_BLE)
        scores_for_choice_BLE = (
            scores_BLE if expert_bias_E is None else scores_BLE + expert_bias_E
        )
        if self.num_expert_groups is not None:
            scores_for_choice_BLE = self._get_node_limited_routing_scores(
                scores_for_choice_BLE
            )
        _, topk_expert_ids_BLK = torch.topk(
            scores_for_choice_BLE, k=self.top_k, dim=-1, sorted=False
        )
        topk_scores_BLK = scores_BLE.gather(dim=-1, index=topk_expert_ids_BLK)
        if x_BLD.is_meta and self._debug_force_load_balance:
            topk_expert_ids_BLK, topk_scores_BLK = self._debug_force_load_balance_routing(
                scores_BLE
            )
        if self.route_norm:
            denominator = topk_scores_BLK.sum(dim=-1, keepdim=True) + 1e-20
            topk_scores_BLK = topk_scores_BLK / denominator
        topk_scores_BLK = topk_scores_BLK * self.route_scale
        return topk_scores_BLK, topk_expert_ids_BLK, scores_BLE


class ETDMoE(MoE):
    """Common MoE with a Meta-compatible router."""

    def __init__(self, config: MoE.Config):
        super().__init__(config)
        self.router = ETDMoERouter(config.router)


class ETDSharedExperts(FeedForward):
    """Average multiple independent shared experts, matching the A8 reference."""

    @dataclass(kw_only=True, slots=True)
    class Config(FeedForward.Config):
        experts: list[FeedForward.Config]

    def __init__(self, config: Config):
        nn.Module.__init__(self)
        if not config.experts:
            raise ValueError("ETD shared experts require at least one expert")
        self.experts = ModuleList(expert.build() for expert in config.experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sum(expert(x) for expert in self.experts) / len(self.experts)


class KDAAttention(Module):
    """A8 KDA recurrence: bounded decay, normalized q/k, delta-rule write."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        num_heads: int
        head_dim: int
        rank: int
        lower_bound: float = -5.0

    def __init__(self, config: Config):
        super().__init__()
        if config.dim != config.num_heads * config.head_dim:
            raise ValueError("ETD KDA uses the A8 full-width q/k/v/o projection")
        width = config.num_heads * config.head_dim
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.lower_bound = config.lower_bound
        self.q_proj = Linear.Config(in_features=config.dim, out_features=width, bias=False).build()
        self.k_proj = Linear.Config(in_features=config.dim, out_features=width, bias=False).build()
        self.v_proj = Linear.Config(in_features=config.dim, out_features=width, bias=False).build()
        self.o_proj = Linear.Config(in_features=width, out_features=config.dim, bias=False).build()
        self.out_gate = Linear.Config(in_features=config.dim, out_features=width, bias=False).build()
        self.decay_down = Linear.Config(in_features=config.dim, out_features=config.rank, bias=False).build()
        self.decay_up = Linear.Config(in_features=config.rank, out_features=width, bias=False).build()
        self.beta = Linear.Config(in_features=config.dim, out_features=config.num_heads, bias=True).build()
        self.write = Linear.Config(in_features=config.dim, out_features=config.num_heads, bias=True).build()

    def forward(self, x: torch.Tensor, attention_masks=None, positions=None) -> torch.Tensor:
        del positions
        bsz, seq, _ = x.shape
        q = self.q_proj(x).view(bsz, seq, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq, self.num_heads, self.head_dim)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        decay_logit = self.decay_up(self.decay_down(x)).view(bsz, seq, self.num_heads, self.head_dim)
        beta = torch.sigmoid(self.beta(x))
        write = torch.sigmoid(self.write(x))
        gate = torch.sigmoid(self.out_gate(x))
        mask = (
            torch.ones((bsz, seq), dtype=x.dtype, device=x.device)
            if attention_masks is None
            else attention_masks.to(x.dtype)
        )
        recurrent = self._recurrent(q, k, v, decay_logit, beta, write, mask)
        return self.o_proj(gate * recurrent)

    def _recurrent(self, q, k, v, decay_logit, beta, write, mask):
        """Stepwise A8 delta-rule recurrence; capture replaces this seam with
        the chunked virtual fusion boundary."""
        bsz, seq, num_heads, head_dim = q.shape
        dim = num_heads * head_dim

        outputs = []
        state = q.new_zeros(bsz, num_heads, head_dim, head_dim)
        for step in range(seq):
            valid = mask[:, step].bool().view(bsz, 1, 1, 1)
            alpha = torch.exp(self.lower_bound * torch.sigmoid(decay_logit[:, step]))
            beta_t = beta[:, step].unsqueeze(-1)
            write_t = write[:, step].unsqueeze(-1)
            key_t, value_t, query_t = k[:, step], v[:, step], q[:, step]
            decayed = alpha.unsqueeze(-1) * state
            prediction = torch.einsum("bhk,bhkv->bhv", key_t, decayed)
            delta = value_t - prediction
            updated = decayed + (beta_t * write_t).unsqueeze(-1) * key_t.unsqueeze(-1) * delta.unsqueeze(-2)
            state = torch.where(valid, updated, state)
            out = torch.einsum("bhk,bhkv->bhv", query_t, state)
            outputs.append(out.reshape(bsz, dim) * mask[:, step, None])
        return torch.stack(outputs, dim=1)


class DSAAttention(Module):
    """A8 DSA: wide q/k/v/gate, wide output projection, causal top-k core."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        num_heads: int
        head_dim: int
        index_dim: int
        top_k: int

    def __init__(self, config: Config):
        super().__init__()
        inner = config.num_heads * config.head_dim
        self.inner_dim = inner
        self.index_dim = config.index_dim
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.top_k = config.top_k
        self.q_proj = Linear.Config(in_features=config.dim, out_features=inner, bias=False).build()
        self.k_proj = Linear.Config(in_features=config.dim, out_features=inner, bias=False).build()
        self.v_proj = Linear.Config(in_features=config.dim, out_features=inner, bias=False).build()
        self.o_proj = Linear.Config(in_features=inner, out_features=config.dim, bias=False).build()
        self.out_gate = Linear.Config(in_features=config.dim, out_features=inner, bias=False).build()
        self.index_q = Linear.Config(in_features=config.dim, out_features=config.index_dim, bias=False).build()
        self.index_k = Linear.Config(in_features=config.dim, out_features=config.index_dim, bias=False).build()
        # The A8 reference uses hard top-k indices only and has no indexer loss;
        # these projections are shape carriers, not gradient-trained weights.
        self.index_q.weight.requires_grad_(False)
        self.index_k.weight.requires_grad_(False)

    def forward(self, x: torch.Tensor, attention_masks=None, positions=None) -> torch.Tensor:
        bsz, seq, _dim = x.shape
        if positions is None:
            positions = torch.arange(seq, device=x.device).expand(bsz, -1)
        q = self.q_proj(x).view(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        index_scores = torch.einsum("bsi,bti->bst", self.index_q(x), self.index_k(x))
        index_scores = index_scores / math.sqrt(self.index_dim)
        valid_pair = torch.ones_like(index_scores, dtype=torch.bool)
        if attention_masks is not None:
            valid_pair = attention_masks[:, :, None].bool() & attention_masks[:, None, :].bool()
        causal = positions[:, :, None] >= positions[:, None, :]
        base_mask = causal & valid_pair
        masked_index = index_scores.masked_fill(~base_mask, torch.finfo(index_scores.dtype).min)
        selected = masked_index.topk(min(self.top_k, seq), dim=-1).indices
        allowed = torch.zeros_like(base_mask).scatter_(-1, selected, True)
        allowed = (allowed & base_mask) | torch.eye(seq, dtype=torch.bool, device=x.device).unsqueeze(0)

        scores = torch.einsum("bhsd,bhtd->bhst", q, k) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~allowed.unsqueeze(1), torch.finfo(scores.dtype).min)
        probs = F.softmax(scores.float(), dim=-1).to(x.dtype)
        attended = torch.einsum("bhst,bhtd->bhsd", probs, v)
        attended = attended.transpose(1, 2).reshape(bsz, seq, self.inner_dim)
        if attention_masks is not None:
            attended = attended * attention_masks[:, :, None].to(x.dtype)
        return self.o_proj(torch.sigmoid(self.out_gate(x)) * attended)


class EngramMemory(Module):
    """Shared n-gram hash table with per-layer projection, salt and gate."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        rows: int
        dim: int
        output_dim: int
        heads: int
        orders: tuple[int, ...]
        layer_id: int

    def __init__(self, config: Config):
        super().__init__()
        self.rows = config.rows
        self.orders = config.orders
        self.heads = config.heads
        self.layer_id = config.layer_id
        # The A8 Engram trains with owner-local sparse gradients (the
        # DeepSeek-V4.1/system3 host-table recipe); a dense embedding
        # backward would materialize a 21.5B-row gradient tensor.
        self.table = EtdEngramHostTable(
            EtdEngramHostTable.Config(
                capacity=config.rows, num_heads=1, head_dim=config.dim, layer_idx=config.layer_id
            )
        )
        self.proj = Linear.Config(in_features=config.dim, out_features=config.output_dim, bias=True).build()
        self.gate = nn.Parameter(torch.full((config.output_dim,), -2.0))

    def hash_ids(self, token_ids: torch.Tensor, order: int, head: int) -> torch.Tensor:
        ids = token_ids.to(torch.int64)
        prime = 1_000_003 + 2_114 * (head + 1) + 97 * order + 31 * self.layer_id
        seed = 7_919 + 1_009 * head + 131 * order + 1_009 * self.layer_id
        result = torch.full_like(ids, seed)
        for back in range(order):
            shifted = torch.zeros_like(ids)
            if back < ids.shape[1]:
                shifted[:, back:] = ids[:, : ids.shape[1] - back]
            result = self._mod_add(self._mod_mul(result, prime), shifted, 17)
        return result

    def _mod_mul(self, value: torch.Tensor, multiplier: int, modulus: int | None = None) -> torch.Tensor:
        modulus = self.rows if modulus is None else modulus
        product = torch.zeros_like(value)
        base = value.clone()
        factor = multiplier
        while factor:
            if factor & 1:
                product = (product + base) % modulus
            base = (base + base) % modulus
            factor >>= 1
        return product

    def _mod_add(self, left: torch.Tensor, right: torch.Tensor, extra: int = 0) -> torch.Tensor:
        return (left + right + extra) % self.rows

    def _hash_keys(self, token_ids: torch.Tensor) -> torch.Tensor:
        """All (order, head) hash probes for one layer invocation.

        Capture replaces this seam with the retained integer-mix fusion
        boundary; the eager path keeps the reference Horner recurrence.
        """
        keys = []
        for oi, order in enumerate(self.orders):
            for head in range(self.heads):
                keys.append(self.hash_ids(token_ids, order, head))
        return torch.stack(keys, dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        token_ids: torch.Tensor,
        attention_masks=None,
        loop_scale: float = 1.0,
    ) -> torch.Tensor:
        rows = x.new_zeros(x.shape[0], x.shape[1], self.table.per_head_dim)
        keys = self._hash_keys(token_ids)
        count = 0
        for order in self.orders:
            for head in range(self.heads):
                oi = self.orders.index(order)
                indices = keys[:, :, oi * self.heads + head].contiguous()
                # Call the lookup helper directly: a module __call__ would
                # attribute every sharing layer's lookups to the registered
                # owner (layers.8) and fragment the other layers'
                # activation-offload windows.
                rows = rows + self.table._lookup_rows(indices).to(x.dtype)
                count += 1
        memory = self.proj(rows / max(count, 1))
        memory = memory * torch.sigmoid(self.gate) * loop_scale
        if attention_masks is not None:
            memory = memory * attention_masks[:, :, None].to(x.dtype)
        return x + memory


class ETDBlock(Module):
    """ETD block: optional Engram, KDA/DSA, and routed/shared MoE."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        layer_id: int
        attention: KDAAttention.Config | DSAAttention.Config
        moe: MoE.Config
        attention_norm: RMSNorm.Config
        moe_norm: RMSNorm.Config
        engram: EngramMemory.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        self.layer_id = config.layer_id
        self.attention_kind = "kda" if isinstance(config.attention, KDAAttention.Config) else "dsa"
        self.attention_norm = config.attention_norm.build()
        self.moe_norm = config.moe_norm.build()
        self.attention = config.attention.build()
        self.moe = ETDMoE(config.moe)
        self.engram = config.engram.build() if config.engram is not None else None

    def forward(
        self,
        x: torch.Tensor,
        token_ids: torch.Tensor | None = None,
        attention_masks: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        loop_scale: float = 1.0,
        *,
        apply_engram: bool = True,
    ) -> torch.Tensor:
        if apply_engram and self.engram is not None:
            if token_ids is None:
                raise ValueError(f"Engram layer {self.layer_id} requires token_ids")
            x = self.engram(x, token_ids, attention_masks, loop_scale)
        x = x + self.attention(self.attention_norm(x), attention_masks, positions)
        x = x + self.moe(self.moe_norm(x))
        return x


class MoDLayer(Module):
    """Token-level MoD wrapper around one ETD block."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        block: ETDBlock.Config
        dim: int
        capacity: float = 0.5

    def __init__(self, config: Config):
        super().__init__()
        self.block = config.block.build()
        self.capacity = config.capacity
        self.scorer = Linear.Config(in_features=config.dim, out_features=1, bias=True).build()

    def forward(
        self,
        x: torch.Tensor,
        token_ids: torch.Tensor,
        attention_masks: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        loop_scale: float = 1.0,
    ) -> torch.Tensor:
        # Hash contiguous n-grams before top-C changes sequence adjacency.
        if self.block.engram is not None:
            x = self.block.engram(x, token_ids, attention_masks, loop_scale)
        scores = torch.sigmoid(self.scorer(x).squeeze(-1))
        if positions is None:
            positions = torch.arange(x.shape[1], device=x.device).unsqueeze(0).expand(x.shape[0], -1)
        if attention_masks is not None:
            scores = scores.masked_fill(~attention_masks.bool(), 0.0)
        if x.is_meta:
            # The standard text capture supplies a fully valid sequence. Preserve
            # score-dependent selection and restore token order without .item().
            width = max(1, math.ceil(x.size(1) * self.capacity))
            selected = scores.topk(width, dim=1).indices.sort(dim=1).values
            rows = selected.unsqueeze(-1).expand(-1, -1, x.size(-1))
            processed = self.block(
                x.gather(1, rows),
                None,
                None,
                positions.gather(1, selected),
                loop_scale,
                apply_engram=False,
            )
            updates = processed * scores.gather(1, selected).unsqueeze(-1)
            return x + torch.zeros_like(x).scatter_add_(1, rows, updates)
        outputs = torch.zeros_like(x)
        batch_size = x.shape[0]
        for batch in range(batch_size):
            valid_count = attention_masks[batch].sum().item() if attention_masks is not None else x.shape[1]
            if valid_count == 0:
                continue
            width = max(1, min(int(valid_count), math.ceil(int(valid_count) * self.capacity)))
            scores_b = scores[batch].clone()
            if attention_masks is not None:
                scores_b = scores_b.masked_fill(~attention_masks[batch].bool(), -1.0)
            indices = scores_b.topk(width).indices.sort().values
            processed = self.block(
                x[batch : batch + 1, indices],
                None,
                None,
                positions[batch : batch + 1, indices] if positions is not None else None,
                loop_scale,
                apply_engram=False,
            )
            processed = processed.squeeze(0) * scores[batch, indices].unsqueeze(-1)
            outputs[batch].index_add_(0, indices, processed)
        return x + outputs


class ETD100TModel(BaseModel):
    """ETD-100T with text-first interface and Think Loop/MoD."""

    _skip_lm_head: bool = False
    enable_weight_tying: bool = True

    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        tok_embeddings: Embedding.Config
        layers: list[MoDLayer.Config]
        norm: RMSNorm.Config
        lm_head: Linear.Config
        think_start: int
        think_end: int
        max_loops: int = 2
        mod_capacity: float = 0.5
        dim: int = 0
        vocab_size: int = 0
        modality_dims: dict[str, int] | None = None

        @property
        def n_layers(self) -> int:
            return len(self.layers)

        def update_from_config(self, *, config, **kwargs) -> None:
            if config.parallelism.expert_parallel_degree <= 1:
                return
            import spmd_types as spmd
            from torchtitan.models.common.moe_sharding import set_moe_sharding_config

            expert_param_layout = {
                "w1_EFD": spmd.S(1),
                "w2_EDF": spmd.S(2),
                "w3_EFD": spmd.S(1),
            }
            for layer_cfg in self.layers:
                block_cfg = layer_cfg.block if hasattr(layer_cfg, "block") else layer_cfg
                set_moe_sharding_config(
                    block_cfg.moe,
                    enable_ep=True,
                    enable_sp=False,
                    expert_param_layout=expert_param_layout,
                )

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self._active_modalities: set[str] = set()
        self.tok_embeddings = config.tok_embeddings.build()
        self.layers = ModuleList(layer.build() for layer in config.layers)
        self.norm = config.norm.build()
        self.lm_head = config.lm_head.build()
        self.lm_head.weight = self.tok_embeddings.weight
        self.loop_embedding = Embedding.Config(num_embeddings=config.max_loops, embedding_dim=config.dim).build()
        self.halt_head = Linear.Config(in_features=config.dim, out_features=1, bias=True).build()
        modality_dims = config.modality_dims or {}
        self.modality_dims = dict(modality_dims)
        self.modality_projectors = ModuleDict(
            {
                name: Linear.Config(in_features=feature_dim, out_features=config.dim, bias=True).build()
                for name, feature_dim in modality_dims.items()
            }
        )
        self.modality_embedding = Embedding.Config(
            num_embeddings=len(MODALITY_ORDER), embedding_dim=config.dim
        ).build()
        if not 1 <= config.max_loops <= 3:
            raise ValueError("ETD100T supports 1/2/3 Think loops")
        if not 0 < config.mod_capacity <= 1:
            raise ValueError("ETD100T MoD capacity must be in (0, 1]")
        if config.think_start < 0 or config.think_end <= config.think_start or config.think_end > len(config.layers):
            raise ValueError("Invalid Think region")
        engram_modules = [
            layer.block.engram
            for layer in self.layers
            if isinstance(layer, MoDLayer) and layer.block.engram is not None
        ]
        if len({module.table for module in engram_modules}) > 1:
            shared_table = engram_modules[0].table
            for module in engram_modules[1:]:
                module.table = shared_table
                # Keep one registered owner so Module.parallelize() visits the
                # shared Embedding exactly once; the rest reference it without
                # re-registering the same child instance.
                module._modules.pop("table", None)
                object.__setattr__(module, "table", shared_table)

    @torch.no_grad()
    def init_states(self, *, buffer_device: torch.device | None = None) -> None:
        del buffer_device

    def get_nparams_and_flops(self, model: Module, seq_len: int) -> tuple[int, int]:
        del seq_len
        return sum(parameter.numel() for parameter in model.parameters()), 0

    def inactive_gradient_parameters(self, seq_len: int) -> set[str]:
        # The standard capture entry point is text-only. Multimodal projectors
        # are real parameters, but they only receive gradients when the caller
        # supplies modality features and spans.
        del seq_len
        return {
            f"modality_projectors.{name}"
            for name, _ in self.modality_projectors.named_parameters()
            if name.partition(".")[0] not in self._active_modalities
        }

    def build_attention_masks(self, tokens, labels, extra_kwargs, *, cp_mesh=None, load_balancer_type=None):
        if cp_mesh is not None or load_balancer_type is not None:
            raise ValueError("ETD100T capture currently supports single logical rank only")
        return tokens, labels, dict(extra_kwargs, attention_masks=torch.ones_like(tokens, dtype=torch.bool))

    def _run_stage(self, layers, x, token_ids, attention_masks, positions, loop_scale: float = 1.0):
        for layer in layers:
            if isinstance(layer, MoDLayer):
                x = layer(x, token_ids, attention_masks, positions, loop_scale)
            else:
                x = layer(x, token_ids, attention_masks, positions, loop_scale)
        return x

    def _embed_modalities(
        self,
        token_embeddings: torch.Tensor,
        modality_features: dict[str, torch.Tensor] | None,
        modality_spans: dict[str, torch.Tensor] | None,
    ) -> torch.Tensor:
        x = token_embeddings + self.modality_embedding.weight[0].view(1, 1, -1)
        if not modality_spans:
            return x
        assigned = torch.zeros_like(modality_spans[next(iter(modality_spans))], dtype=torch.bool)
        for modality_id, name in enumerate(MODALITY_ORDER[1:], start=1):
            span = modality_spans.get(name)
            if span is None:
                continue
            if name not in self.modality_projectors:
                raise ValueError(f"Unsupported modality: {name}")
            if span.shape != token_embeddings.shape[:2]:
                raise ValueError(f"{name} span shape must match token shape")
            feature = modality_features.get(name) if modality_features else None
            if feature is None:
                raise ValueError(f"Missing {name} features for provided span")
            if feature.shape[:2] != token_embeddings.shape[:2] or feature.shape[-1] != self.modality_dims[name]:
                raise ValueError(f"Invalid {name} feature shape")
            projected = self.modality_projectors[name](feature)
            overlap = assigned & span.bool()
            if not overlap.is_meta and bool(overlap.any()):
                raise ValueError("Modality spans overlap")
            x = torch.where(span[:, :, None].bool(), projected.to(x.dtype), x)
            x = x + span[:, :, None].to(x.dtype) * self.modality_embedding.weight[modality_id]
            assigned = assigned | span.bool()
        return x

    def forward(
        self,
        tokens,
        *,
        positions=None,
        attention_masks=None,
        modality_features: dict[str, torch.Tensor] | None = None,
        modality_spans: dict[str, torch.Tensor] | None = None,
        **kwargs,
    ):
        del kwargs
        self._active_modalities = {name for name, span in (modality_spans or {}).items() if span is not None}
        batch, seq = tokens.shape
        if positions is None:
            positions = torch.arange(seq, device=tokens.device).expand(batch, -1)
        if attention_masks is None:
            attention_masks = torch.ones_like(tokens, dtype=torch.bool)
        x = self._embed_modalities(self.tok_embeddings(tokens), modality_features, modality_spans)
        mask = attention_masks.unsqueeze(-1).to(x.dtype)
        x = x * mask
        x = self._run_stage(self.layers[: self.config.think_start], x, tokens, attention_masks, positions)
        think_layers = self.layers[self.config.think_start : self.config.think_end]
        states = []
        halt_probabilities = []
        for loop in range(self.config.max_loops):
            loop_x = (x + self.loop_embedding.weight[loop].view(1, 1, -1)) * mask
            loop_x = self._run_stage(
                think_layers,
                loop_x,
                tokens,
                attention_masks,
                positions,
                1.0 / math.sqrt(loop + 1),
            )
            x = loop_x  # The next pass consumes this state, not the encoder output.
            states.append(loop_x)
            if loop < self.config.max_loops - 1:
                pooled = (loop_x * attention_masks[:, :, None]).sum(1)
                pooled = pooled / attention_masks.sum(1, keepdim=True).clamp_min(1)
                halt_probabilities.append(torch.sigmoid(self.halt_head(pooled).squeeze(-1)))
        weights = torch.ones(batch, self.config.max_loops, device=x.device, dtype=x.dtype)
        if halt_probabilities:
            h1 = halt_probabilities[0]
            weights[:, 0] = h1
            if len(halt_probabilities) >= 2:
                h2 = halt_probabilities[1]
                weights[:, 1] = (1 - h1) * h2
                weights[:, 2] = (1 - h1) * (1 - h2)
            else:
                weights[:, 1] = 1 - h1
        output = sum(state * weights[:, index].view(batch, 1, 1) for index, state in enumerate(states))
        x = self._run_stage(self.layers[self.config.think_end :], output, tokens, attention_masks, positions)
        hidden = self.norm(x)
        if self._skip_lm_head:
            return hidden
        return self.lm_head(hidden)
