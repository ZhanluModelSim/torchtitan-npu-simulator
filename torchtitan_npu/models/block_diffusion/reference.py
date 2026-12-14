# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Block-diffusion LLM: model structure, model parameters, and the forwards that drive them.

One backbone and one `Transformer.forward`. Inference and training differ only in which tokens,
positions, prefix KV and visibility mask they hand to it:

    inference   prefill(prompt) -> [ denoise(canvas) x steps -> commit(block) ] per block
    training    one pass over the doubled sequence [xt | x0] under `block_diffusion_mask`

The training mask is the inference chain laid out in a single pass: the x0 half is what
prefill/commit encode, and each xt block is the canvas that denoise sees. See `forward_training`.

Operators are kept as separate logical steps (projection, norm, RoPE, KV concatenation, SDPA).
The one settled grouping is written in: routed experts follow the fused-MoE operator chain
(gating top-k -> init routing -> grouped matmul -> SwiGLU -> grouped matmul -> finalize routing)
over stacked expert weights with gate and up merged. Which of those steps a backend runs as one
kernel, and all quantization and distribution, stay the adapter's job.

Parameter names match src/dllm_sim/reference/model.py except for the routed experts, which that
file keeps as one module per expert: there `experts.{e}.gate_proj/up_proj/down_proj.weight`, here
`gate_up_proj[e]` (gate rows first, then up) and `down_proj[e]`.
"""

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal, Protocol

import torch
import torch.nn.functional as F
from torch import nn


class PrefixSummary(Protocol):
    """Non-GQA layers track the committed prefix independently of retained tensors."""

    @property
    def length(self) -> int: ...


LayerCache = tuple[torch.Tensor, torch.Tensor] | PrefixSummary
KVCache = list[LayerCache]


def _prefix_length(cache: KVCache | None) -> int:
    if cache is None:
        return 0
    first = cache[0]
    return first[0].size(2) if isinstance(first, tuple) else first.length


@dataclass
class ModelArgs:
    """Field names are exactly the config JSON keys. The defaults are a small model that
    `python model.py` can run, not a released shape."""

    vocab_size: int = 256
    hidden_size: int = 64
    num_hidden_layers: int = 2
    tie_word_embeddings: bool = False
    rms_norm_eps: float = 1e-5
    # attention: GQA, num_attention_heads query heads over num_key_value_heads KV heads.
    # hidden_size and num_attention_heads * head_dim are independent.
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 16
    qk_norm: bool = False  # RMSNorm over each Q/K head before RoPE
    rope_theta: float = 1_000_000.0
    # feed-forward: a dense SwiGLU when num_experts == 0, otherwise a routed MoE
    intermediate_size: int = 128
    num_experts: int = 0
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 64
    num_shared_experts: int = 0  # dense experts every token goes through, at intermediate_size
    # precision: weights/activations, and the dtype KV is stored in (None = same as dtype)
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    kv_dtype: Literal["float32", "float16", "bfloat16"] | None = None
    # block diffusion: tokens are generated block_size at a time, starting from mask_token_id
    block_size: int = 4
    mask_token_id: int = 255
    # Optional local/global ablation: every Nth layer is global; intervening layers
    # see up to window_size-1 earlier positions and all otherwise-visible positions ahead.
    window_size: int | None = None
    global_every: int = 4
    layer_types: tuple[str, ...] | None = None
    linear_feature_dim: int = 128
    retrieval_top_k: int = 512
    retrieval_index_dim: int = 64
    sliding_window: int = 4096
    diffusion_steps: int = 4
    batch_training_retrieval: bool = False

    def __post_init__(self):
        if self.layer_types is not None:
            if self.sliding_window < 1 or self.retrieval_top_k < 1:
                raise ValueError("sliding window and retrieval top-k must be positive")
            if len(self.layer_types) != self.num_hidden_layers or not set(self.layer_types) <= {
                "full",
                "linear",
                "topk_linear",
            }:
                raise ValueError("expected one supported layer type per physical layer")
            if self.window_size is not None:
                raise ValueError("legacy window_size and explicit layer_types are mutually exclusive")
            if min(self.linear_feature_dim, self.retrieval_index_dim, self.block_size, self.diffusion_steps) < 1:
                raise ValueError("feature dimensions, block size and diffusion steps must be positive")
            if self.num_attention_heads % self.num_key_value_heads:
                raise ValueError("query heads must be divisible by KV heads")

    def cache_bytes(self, prefix_length: int) -> int:
        """Bytes of persistent tensors per sequence for the specified committed prefix."""
        if prefix_length < 0:
            raise ValueError("prefix_length must be nonnegative")
        if prefix_length == 0:
            return 0
        kinds = self.layer_types or ("full",) * self.num_hidden_layers
        value_bytes = torch.empty((), dtype=getattr(torch, self.kv_dtype or self.dtype)).element_size()
        total = kinds.count("full") * 2 * self.num_key_value_heads * self.head_dim * prefix_length * value_bytes
        total += kinds.count("linear") * 4 * self.num_key_value_heads * self.linear_feature_dim * (self.head_dim + 1)
        if "topk_linear" in kinds:
            from .retrieval_attention import RetrievalAttention

            total += kinds.count("topk_linear") * RetrievalAttention.cache_bytes(self, prefix_length)
        return total

    @classmethod
    def moe_10t(cls) -> "ModelArgs":
        """2030 research geometry. Instantiate on the meta device for inspection."""
        return cls(
            vocab_size=262144,
            hidden_size=8192,
            num_hidden_layers=97,
            num_attention_heads=64,
            num_key_value_heads=8,
            head_dim=128,
            intermediate_size=14336,
            num_experts=1024,
            num_experts_per_tok=8,
            moe_intermediate_size=4096,
            num_shared_experts=1,
            dtype="bfloat16",
            block_size=32,
            mask_token_id=100,
        )

    def parameter_budget(self) -> dict[str, int]:
        """Logical counts; active_with_head includes one full vocabulary projection,
        omits the input embedding lookup and counts just the selected routed experts.
        kv_bytes_per_prefix_token counts retained token K/V alone; use cache_bytes(length)
        for exact persistent bytes including summaries, block indexes and a partial block.
        """
        h, layers = self.hidden_size, self.num_hidden_layers
        attention = 2 * h * self.head_dim * (self.num_attention_heads + self.num_key_value_heads)
        norms = 2 * h + (2 * self.head_dim if self.qk_norm else 0)
        expert = 3 * h * self.moe_intermediate_size
        if self.num_experts:
            common = attention + norms + h * self.num_experts + 3 * h * self.intermediate_size * self.num_shared_experts
            total_layer = common + self.num_experts * expert
            active_layer = common + self.num_experts_per_tok * expert
        else:
            total_layer = active_layer = attention + norms + 3 * h * self.intermediate_size
        head = self.vocab_size * h
        kv_element_bytes = torch.empty((), dtype=getattr(torch, self.kv_dtype or self.dtype)).element_size()
        kinds = self.layer_types or ("full",) * layers
        linear_extra = 0 if self.linear_feature_dim == self.head_dim else 2 * self.head_dim * self.linear_feature_dim
        extra = kinds.count("linear") * linear_extra
        if "topk_linear" in kinds:
            from .retrieval_attention import RetrievalAttention

            extra += kinds.count("topk_linear") * RetrievalAttention.extra_parameters(self)
        return {
            "total_parameters": extra + layers * total_layer + h + (1 if self.tie_word_embeddings else 2) * head,
            "active_with_head": extra + layers * active_layer + h + head,
            "kv_bytes_per_prefix_token": 2
            * (kinds.count("full") + kinds.count("topk_linear"))
            * self.num_key_value_heads
            * self.head_dim
            * kv_element_bytes,
        }


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # the reduction runs in fp32 whatever the activation dtype
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


def precompute_rope(args: ModelArgs, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables [s, head_dim] for the given logical positions [s].

    Split-half pairing: element i rotates with element i + head_dim/2. Positions are passed in
    rather than assumed to be 0..s-1, because a block sits after its prefix at inference and the
    two halves of the training sequence share the same positions.
    """
    half = torch.arange(0, args.head_dim, 2, dtype=torch.float32, device=positions.device)
    freqs = 1.0 / (args.rope_theta ** (half / args.head_dim))
    angles = positions.float()[:, None] * freqs[None, :]
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [b, heads, s, head_dim]. Rotated in fp32, returned in x's dtype."""
    y = x.float()
    y1, y2 = y.chunk(2, dim=-1)
    return (y * cos + torch.cat((-y2, y1), dim=-1) * sin).to(x.dtype)


def run_block_attention(q, k, v, mask, scale, enable_gqa, block_size):
    """Seam for the full-attention SDPA boundary; the simulator may fuse this.

    ``block_size`` is the Block Diffusion token-block size. It does not change
    the eager SDPA math; it lets the fused boundary price the structured
    visibility analytically instead of reading the dense mask.
    """
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, enable_gqa=enable_gqa)


class Attention(nn.Module):
    """Grouped-query attention over [cached prefix | current tokens]."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        dtype = getattr(torch, args.dtype)
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.q_proj = nn.Linear(args.hidden_size, self.n_heads * self.head_dim, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(args.hidden_size, self.n_kv_heads * self.head_dim, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(args.hidden_size, self.n_kv_heads * self.head_dim, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, args.hidden_size, bias=False, dtype=dtype)
        self.q_norm = RMSNorm(self.head_dim, args.rms_norm_eps, dtype) if args.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, args.rms_norm_eps, dtype) if args.qk_norm else nn.Identity()
        self.block_size = args.block_size

    def forward(        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        kv: tuple[torch.Tensor, torch.Tensor] | None,
        mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """x: [b, s, hidden]; kv: this layer's prefix (key, value) or None; mask: bool [s, p + s],
        True = may attend, None = everything visible.

        Also returns the (key, value) of the current tokens alone -- post-RoPE, which is the form a
        cache stores -- so the caller decides whether this pass extends the prefix.
        """
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        new_kv = (k, v)
        if kv is not None:
            # the cache may be stored in another dtype; convert on read
            k = torch.cat((kv[0].to(x.dtype), k), dim=2)
            v = torch.cat((kv[1].to(x.dtype), v), dim=2)
        o = run_block_attention(
            q, k, v, mask, self.head_dim**-0.5, self.n_heads != self.n_kv_heads, self.block_size
        )
        return self.o_proj(o.transpose(1, 2).reshape(bsz, seqlen, -1)), new_kv


class SwiGLU(nn.Module):
    def __init__(self, dim: int, inter_dim: int, dtype: torch.dtype):
        super().__init__()
        self.gate_proj = nn.Linear(dim, inter_dim, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(dim, inter_dim, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(inter_dim, dim, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def grouped_matmul(x: torch.Tensor, weight: torch.Tensor, counts: list[int]) -> torch.Tensor:
    """One grouped GEMM. x: [rows, in], rows sorted by group; weight: [groups, out, in];
    counts: rows per group, summing to rows. Each group's rows meet only that group's weight.

    The loop is this reference's spelling of a single grouped-matmul operator: no row is copied
    per group and no weight is read for a group that has no rows.
    """
    return torch.cat([F.linear(rows, w) for rows, w in zip(x.split(counts), weight, strict=True)])


class MoE(nn.Module):
    """Top-k routed SwiGLU experts, plus optional shared experts every token goes through.

    Routed experts are two stacked weights rather than a module each, gate and up merged into one
    projection, and they run as the fused-MoE operator chain. It computes exactly what a
    per-token sum over the selected experts would.
    """

    def __init__(self, args: ModelArgs):
        super().__init__()
        dtype = getattr(torch, args.dtype)
        dim, inter = args.hidden_size, args.moe_intermediate_size
        self.dim = dim
        self.n_experts = args.num_experts
        self.topk = args.num_experts_per_tok
        # the router stays fp32: which experts a token picks must not depend on the activation dtype
        self.router = nn.Linear(dim, args.num_experts, bias=False, dtype=torch.float32)
        # [experts, 2 * inter, dim]: gate rows first, then up
        self.gate_up_proj = nn.Parameter(torch.empty(args.num_experts, 2 * inter, dim, dtype=dtype))
        self.down_proj = nn.Parameter(torch.empty(args.num_experts, dim, inter, dtype=dtype))
        nn.init.uniform_(self.gate_up_proj, -(dim**-0.5), dim**-0.5)
        nn.init.uniform_(self.down_proj, -(inter**-0.5), inter**-0.5)
        self.shared_experts = nn.ModuleList(
            [SwiGLU(dim, args.intermediate_size, dtype) for _ in range(args.num_shared_experts)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(-1, self.dim)
        on_meta = x.device.type == "meta"

        # gating top-k: fp32 scores, pick k experts, softmax over the picked scores only
        with nullcontext() if on_meta else torch.autocast(x.device.type, enabled=False):
            scores = self.router(x.float())
        indices = scores.topk(self.topk, dim=-1).indices  # [n, k]
        weights = scores.gather(1, indices).softmax(dim=-1)

        # init routing: one row per (token, expert) pair, sorted so each expert's rows are contiguous
        expert_of_pair = indices.flatten()
        order = expert_of_pair.argsort(stable=True)
        token_of_pair = order // self.topk
        if on_meta:
            # no values to count on meta; assume the pairs spread evenly over the experts
            base, extra = divmod(expert_of_pair.numel(), self.n_experts)
            counts = [base + (e < extra) for e in range(self.n_experts)]
        else:
            counts = torch.bincount(expert_of_pair, minlength=self.n_experts).tolist()
        routed = x[token_of_pair]  # [n * k, dim]

        # grouped matmul -> SwiGLU -> grouped matmul
        gate, up = grouped_matmul(routed, self.gate_up_proj, counts).chunk(2, dim=-1)
        routed = grouped_matmul(F.silu(gate) * up, self.down_proj, counts)

        # finalize routing: weight each pair, then sum a token's k pairs back into its row
        routed = routed * weights.flatten()[order].to(x.dtype).unsqueeze(-1)
        y = torch.zeros_like(x).index_add(0, token_of_pair, routed)
        for expert in self.shared_experts:
            y = y + expert(x)
        return y.view(shape)


class Block(nn.Module):
    """Pre-norm attention and pre-norm feed-forward, each with a plain residual."""

    def __init__(self, args: ModelArgs, kind="full"):
        super().__init__()
        self.kind = kind
        dtype = getattr(torch, args.dtype)
        self.input_layernorm = RMSNorm(args.hidden_size, args.rms_norm_eps, dtype)
        if kind == "linear":
            from .linear_attention import LinearAttention

            self.self_attn = LinearAttention(args)
        elif kind == "topk_linear":
            from .retrieval_attention import RetrievalAttention

            self.self_attn = RetrievalAttention(args)
        else:
            self.self_attn = Attention(args)
        self.post_attention_layernorm = RMSNorm(args.hidden_size, args.rms_norm_eps, dtype)
        self.mlp = MoE(args) if args.num_experts else SwiGLU(args.hidden_size, args.intermediate_size, dtype)

    def forward(self, x, rope, kv, mask, phase=None):
        attn, new_kv = self.self_attn(self.input_layernorm(x), rope, kv, mask if self.kind == "full" else phase)
        x = x + attn
        mlp = getattr(self, "moe", self.mlp if hasattr(self, "mlp") else None)
        assert isinstance(mlp, nn.Module)
        x = x + mlp(self.post_attention_layernorm(x))
        return x, new_kv


def block_diffusion_mask(seqlen: int, block_size: int, device=None) -> torch.Tensor:
    """Training visibility over the doubled sequence [xt | x0], bool [2n, 2n], True = may attend.

                      key in xt             key in x0
        query in xt   same block  (M_BD)    earlier blocks  (M_OBC)
        query in x0   nothing               token-causal    (M_FC)

    xt is the noised copy and x0 the clean one, n = seqlen tokens each. A noised block sees itself
    in full plus the clean tokens of every earlier block -- never the noised version of the past,
    and never the clean version of itself. The clean half is an ordinary causal sequence.
    """
    idx = torch.arange(2 * seqlen, device=device)
    is_x0 = idx >= seqlen
    pos = idx % seqlen  # both halves cover positions 0..n-1
    block = pos // block_size
    q_x0, k_x0 = is_x0[:, None], is_x0[None, :]
    block_diagonal = ~q_x0 & ~k_x0 & (block[:, None] == block[None, :])
    offset_block_causal = ~q_x0 & k_x0 & (block[:, None] > block[None, :])
    fully_causal = q_x0 & k_x0 & (pos[:, None] >= pos[None, :])
    return block_diagonal | offset_block_causal | fully_causal


def add_noise(tokens: torch.Tensor, mask_token_id: int, eps: float = 1e-3, generator=None):
    """The forward (noising) process of masked diffusion.

    Each sequence draws one rate p in [eps, 1) and masks every token independently with it.
    Returns xt [b, n], the bool positions that were masked [b, n], and p [b, 1].
    """
    bsz, seqlen = tokens.shape
    t = torch.rand(bsz, 1, device=tokens.device, generator=generator)
    p_mask = (1 - eps) * t + eps
    masked = torch.rand(bsz, seqlen, device=tokens.device, generator=generator) < p_mask
    return torch.where(masked, mask_token_id, tokens), masked, p_mask


def sample(logits: torch.Tensor, temperature: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick a token per position and report how confident the model was in it.

    temperature 0 is argmax; otherwise the Gumbel-max trick, equivalent to multinomial sampling.
    """
    logits = logits.float()
    if temperature == 0:
        ids = logits.argmax(dim=-1)
    else:
        probs = (logits / temperature).softmax(dim=-1)
        ids = probs.div_(torch.empty_like(probs).exponential_(1)).argmax(dim=-1)
    confidence = logits.softmax(dim=-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    return ids, confidence


class Transformer(nn.Module):
    """embed -> blocks -> norm -> head. `forward` is the single pass; everything below it only
    chooses that pass's inputs."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        dtype = getattr(torch, args.dtype)
        self.args = args
        if args.window_size is not None and (args.window_size < args.block_size or args.global_every < 1):
            raise ValueError("window_size must cover a block and global_every must be positive")
        self.kv_dtype = getattr(torch, args.kv_dtype or args.dtype)
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size, dtype=dtype)
        self.layers = nn.ModuleList(
            [Block(args, kind) for kind in (args.layer_types or ("full",) * args.num_hidden_layers)]
        )
        self.norm = RMSNorm(args.hidden_size, args.rms_norm_eps, dtype)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False, dtype=dtype)
        if args.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        cache: KVCache | None = None,
        mask: torch.Tensor | None = None,
        *,
        phase: Literal["causal", "denoise", "training"] | None = None,
    ) -> tuple[torch.Tensor, list[LayerCache | None]]:
        """tokens: [b, s]; positions: [s] RoPE positions; cache: prefix KV of length p, or None;
        mask: bool [s, p + s], True = may attend, None = everything visible.

        Returns hidden before the final norm. Full attention yields current-token K/V.
        With an explicit layer schedule, phase controls visibility: causal consumes
        clean input, denoise consumes one noisy canvas, training consumes [xt | x0].
        Summary/retrieval layers return their complete updated state only for causal.
        All operations leave the input cache unmodified.
        """
        if self.args.layer_types is not None:
            if mask is not None:
                raise ValueError(
                    "explicit layer schedule uses phase-defined visibility; pass phase without a custom mask"
                )
            phase = phase or "denoise"
            if phase not in ("causal", "denoise", "training") or tokens.size(1) == 0:
                raise ValueError("expected a nonempty sequence and a supported phase")
            if phase == "training" and (cache is not None or tokens.size(1) % 2):
                raise ValueError("training needs the doubled [xt | x0] sequence and empty prefix")
            if "full" in self.args.layer_types:
                if phase == "training":
                    mask = block_diffusion_mask(tokens.size(1) // 2, self.args.block_size, tokens.device)
                elif phase == "causal":
                    prefix = _prefix_length(cache)
                    mask = (
                        torch.arange(prefix + tokens.size(1), device=tokens.device)[None, :]
                        <= (prefix + torch.arange(tokens.size(1), device=tokens.device))[:, None]
                    )
        h = self.embed_tokens(tokens)
        rope = precompute_rope(self.args, positions)  # one table per pass, shared by all layers
        new_kv = []
        local_mask = mask
        if self.args.window_size is not None:
            # In doubled training, both halves share logical positions. During
            # cached inference only the committed prefix is prepended as keys.
            key_positions = positions
            if cache is not None:
                prefix_len = _prefix_length(cache)
                key_positions = torch.cat((torch.arange(prefix_len, device=tokens.device), positions))
            within_history = key_positions[None, :] > positions[:, None] - self.args.window_size
            local_mask = within_history if mask is None else mask & within_history
        for i, layer in enumerate(self.layers):
            use_local = self.args.window_size is not None and (i + 1) % self.args.global_every != 0
            h, kv = layer(h, rope, None if cache is None else cache[i], local_mask if use_local else mask, phase)
            new_kv.append(kv)
        return h, new_kv

    def head(self, h: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.norm(h))

    # ---- inference: prefill -> (denoise x steps -> commit) per block ----

    @torch.no_grad()
    def prefill(self, tokens: torch.Tensor, cache: KVCache | None = None) -> KVCache:
        """Encode clean tokens [b, s] token-causally after the prefix and return the longer cache.

        No output head: this pass exists for its KV. `cache` itself is left unmodified.
        """
        prefix = _prefix_length(cache)
        positions = torch.arange(prefix, prefix + tokens.size(1), device=tokens.device)
        # the whole prefix, plus the current tokens up to and including oneself
        if self.args.layer_types is None:
            mask = torch.arange(prefix + tokens.size(1), device=tokens.device)[None, :] <= positions[:, None]
            _, entries = self.forward(tokens, positions, cache, mask)
        else:
            _, entries = self.forward(tokens, positions, cache, phase="causal")
        result: KVCache = []
        for i, entry in enumerate(entries):
            if isinstance(entry, tuple):
                k, v = (tensor.to(self.kv_dtype) for tensor in entry)
                if cache is not None:
                    previous = cache[i]
                    assert isinstance(previous, tuple)
                    ck, cv = previous
                    k, v = torch.cat((ck, k), dim=2), torch.cat((cv, v), dim=2)
                result.append((k, v))
            elif entry is not None:
                result.append(entry)
            else:
                raise RuntimeError("Causal attention did not produce a cache entry")
        return result

    # A finished block joins the prefix exactly the way prompt text does: clean and token-causal.
    commit = prefill

    @torch.no_grad()
    def denoise(
        self, canvas: torch.Tensor, cache: KVCache | None = None, positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        """One denoising pass over the current block [b, block], partly masked.

        The block sees the whole prefix and all of itself, and the cache is only read -- the canvas
        still changes between passes, so its KV is not worth keeping. `positions` (int64 [b, k])
        restricts the output head to those block positions, selected before the final norm; logits
        come back [b, k, vocab], or [b, block, vocab] without it.
        """
        prefix = _prefix_length(cache)
        h, _ = self.forward(canvas, torch.arange(prefix, prefix + canvas.size(1), device=canvas.device), cache)
        if positions is not None:
            h = h.gather(1, positions.unsqueeze(-1).expand(-1, -1, h.size(-1)))
        return self.head(h)

    @torch.no_grad()
    def generate(
        self, prompt: torch.Tensor, num_blocks: int, steps: int | None = None, temperature: float = 0.0
    ) -> torch.Tensor:
        """prompt: [b, p] -> [b, p + num_blocks * block_size], chaining the three passes above.

        `steps` is the number of denoising passes per block. Each pass predicts every still-masked
        position and keeps the most confident ones, spreading the block evenly over the passes.
        How many positions a pass sees and keeps depends only on Python ints, never on tensor
        values, so every shape in the loop is static.
        """
        args = self.args
        steps = args.diffusion_steps if steps is None else steps
        if steps < 1 or num_blocks < 0:
            raise ValueError("steps must be positive and num_blocks must be nonnegative")
        bsz, block = prompt.size(0), args.block_size
        cache = self.prefill(prompt)
        blocks = [prompt]
        for _ in range(num_blocks):
            canvas = prompt.new_full((bsz, block), args.mask_token_id)
            masked = torch.ones_like(canvas, dtype=torch.bool)
            done = 0  # positions resolved so far; ceil(block * step / steps) after each pass
            for step in range(1, steps + 1):
                n_keep = math.ceil(block * step / steps) - done
                if n_keep == 0:  # more passes than positions: nothing left for this one
                    continue
                # the still-masked positions, in order, as a fixed-size [b, block - done] index
                positions = masked.int().argsort(dim=1, descending=True, stable=True)[:, : block - done]
                logits = self.denoise(canvas, cache, positions)
                logits[..., args.mask_token_id] = -torch.inf  # a prediction is always a real token
                ids, confidence = sample(logits, temperature)
                keep = confidence.topk(n_keep, dim=-1).indices
                kept = positions.gather(1, keep)
                canvas = canvas.scatter(1, kept, ids.gather(1, keep))
                masked = masked.scatter(1, kept, torch.zeros_like(kept, dtype=torch.bool))
                done += n_keep
            cache = self.commit(canvas, cache)
            blocks.append(canvas)
        return torch.cat(blocks, dim=1)

    # ---- training: one pass over [xt | x0] ----

    def forward_training(
        self,
        tokens: torch.Tensor,
        dlm_loss_weight: float = 0.3,
        ar_loss_weight: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """tokens: clean x0 [b, n]. Returns (loss, dlm_loss, ar_loss), gradients enabled.

        The input is doubled to [xt | x0] (2n tokens, both halves at positions 0..n-1) and run once
        under `block_diffusion_mask`. That single pass reproduces the whole inference chain:

            x0 half, token-causal            == prefill / commit of the clean text
            xt block b, seeing x0 blocks < b == denoise of block b over that prefix's cache

        so every block is trained at once, under exactly the visibility it will have at inference.

        dlm_loss: xt half, same-position targets (no shift), masked positions only, each weighted
                  by 1 / its masking rate, averaged over the masked count.
        ar_loss:  x0 half, ordinary next-token cross-entropy.
        The default weights follow the Nemotron-Labs-Diffusion recipe.
        """
        args = self.args
        seqlen = tokens.size(1)
        xt, masked, p_mask = add_noise(tokens, args.mask_token_id, generator=generator)
        positions = torch.arange(seqlen, device=tokens.device).repeat(2)
        doubled = torch.cat((xt, tokens), dim=1)
        if args.layer_types is None:
            mask = block_diffusion_mask(seqlen, args.block_size, tokens.device)
            h, _ = self.forward(doubled, positions, mask=mask)
        else:
            h, _ = self.forward(doubled, positions, phase="training")
        logits = self.head(h).float()  # [b, 2n, vocab]: the head runs on both halves

        ce = F.cross_entropy(logits[:, :seqlen].transpose(1, 2), tokens, reduction="none")  # [b, n]
        dlm_loss = (ce * masked / p_mask).sum() / masked.sum().clamp_min(1)
        ar_loss = (
            F.cross_entropy(logits[:, seqlen:-1].transpose(1, 2), tokens[:, 1:])
            if seqlen > 1
            else logits[:, seqlen:].sum() * 0
        )
        return dlm_loss_weight * dlm_loss + ar_loss_weight * ar_loss, dlm_loss, ar_loss
