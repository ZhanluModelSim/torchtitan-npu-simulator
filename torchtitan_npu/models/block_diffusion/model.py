from contextlib import nullcontext
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from torchtitan.models.common.token_dispatcher import AllToAllTokenDispatcher, LocalTokenDispatcher
from torchtitan.protocols.model import BaseModel

from torchtitan_npu.extensions.torchtitan.distributed.fsdp import apply_fsdp_to_decoder

from .reference import ModelArgs, MoE, Transformer, grouped_matmul


class Layers(nn.ModuleList):
    """Expose decoder traversal while maintaining source iteration and indexing."""

    def items(self):
        return ((str(i), layer) for i, layer in enumerate(self))

    def values(self):
        return self

    def __setitem__(self, idx, module):
        super().__setitem__(int(idx), module)


class MergedExperts(nn.Module):
    def __init__(self, moe):
        super().__init__()
        self.num_experts = moe.n_experts
        self.gate_up_proj = moe.gate_up_proj
        self.down_proj = moe.down_proj

    def forward(self, routed, counts):
        gate_up, down = self.gate_up_proj, self.down_proj
        if isinstance(gate_up, DTensor):
            gate_up, down = gate_up.to_local(), down.to_local()
        if routed.device.type == "cpu":
            lengths = counts.tolist()
            gate, up = grouped_matmul(routed, gate_up, lengths).chunk(2, dim=-1)
            return grouped_matmul(F.silu(gate) * up, down, lengths)
        offsets = counts.cumsum(0, dtype=torch.int32)
        gate, up = torch._grouped_mm(routed, gate_up.transpose(-2, -1), offs=offsets).chunk(2, dim=-1)
        return torch._grouped_mm(F.silu(gate) * up, down.transpose(-2, -1), offs=offsets)


def _combine_source_outputs(routed, metadata, tokens):
    weights = metadata.topk_scores_experts_sorted_N.to(tokens.dtype).unsqueeze(-1)
    return torch.zeros_like(tokens).index_add(0, metadata.token_indices_experts_sorted_N, routed * weights)


class BlockLocalDispatcher(LocalTokenDispatcher):
    def combine(self, routed_output_RD, metadata, x_TD):
        return _combine_source_outputs(routed_output_RD, metadata, x_TD)


class BlockEPDispatcher(AllToAllTokenDispatcher):
    def combine(self, routed_output_RD, metadata, x_TD):
        # Reverse the native permutation and perform its native A2A. The last
        # step keeps the reference's cast-before-multiply and index_add.
        assert self.ep_mesh is not None
        routed = self._unpermute(routed_output_RD, metadata.input_shape, metadata.permuted_indices)
        routed = self._combine_token_exchange(
            routed, self.ep_mesh.get_group(), metadata.input_splits, metadata.output_splits
        )
        return _combine_source_outputs(routed, metadata, x_TD)


class RoutedExperts(nn.Module):
    def __init__(self, moe):
        super().__init__()
        self.inner_experts = MergedExperts(moe)
        self.token_dispatcher: LocalTokenDispatcher = BlockLocalDispatcher(
            LocalTokenDispatcher.Config(num_experts=moe.n_experts, top_k=moe.topk)
        )

    def apply_expert_parallel(self, mesh):
        if mesh is None:
            return
        self.token_dispatcher = BlockEPDispatcher(
            AllToAllTokenDispatcher.Config(
                num_experts=self.token_dispatcher.num_experts,
                top_k=self.token_dispatcher.top_k,
            )
        )
        self.token_dispatcher.wire_meshes(ep_mesh=mesh)
        for name, param in self.inner_experts.named_parameters():
            setattr(self.inner_experts, name, nn.Parameter(distribute_tensor(param, mesh, [Shard(0)])))

    def forward(self, tokens, weights, indices, counts):
        routed, local_counts, metadata = self.token_dispatcher.dispatch(tokens, weights, indices, counts)
        output = self.inner_experts(routed, local_counts)
        return self.token_dispatcher.combine(output, metadata, tokens)


class NativeMoE(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.router = source.router
        self.shared_experts = source.shared_experts
        self.routed_experts = RoutedExperts(source)
        self.top_k = source.topk
        self.num_experts = source.n_experts
        self._debug_force_load_balance = source.router.weight.is_meta

    def forward(self, x):
        tokens = x.flatten(0, 1)
        with nullcontext() if tokens.is_meta else torch.autocast(tokens.device.type, enabled=False):
            scores = self.router(tokens.float())
        indices = scores.topk(self.top_k, dim=-1).indices
        if self._debug_force_load_balance:
            indices = torch.arange(indices.numel(), device=tokens.device).view_as(indices) % self.num_experts
        counts = indices.new_zeros(self.num_experts).scatter_add(
            0, indices.flatten(), torch.ones_like(indices).flatten()
        )
        y = self.routed_experts(tokens, scores.gather(1, indices).softmax(dim=-1), indices, counts)
        for expert in self.shared_experts:
            y = y + expert(tokens)
        return y.view_as(x)


class BlockDiffusionTrainingModel(Transformer, BaseModel):
    """Run both source losses under the root FSDP forward hooks."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        args: ModelArgs

        @property
        def dim(self):
            return self.args.hidden_size

        @property
        def vocab_size(self):
            return self.args.vocab_size

        @property
        def n_layers(self):
            return self.args.num_hidden_layers

        def update_from_config(self, *, config, **kwargs):
            parallelism = config.parallelism
            if parallelism.tensor_parallel_degree > 1 or parallelism.context_parallel_degree > 1:
                raise NotImplementedError("Block Diffusion supports FSDP and EP; TP and CP are unsupported")
            if self.args.num_experts and self.args.num_experts % parallelism.expert_parallel_degree:
                raise ValueError("Block Diffusion EP must divide the expert count")
            if parallelism.expert_parallel_degree > 1 and not self.args.num_experts:
                raise ValueError("EP requires routed experts")
            if parallelism.spmd_backend != "partial_dtensor":
                raise NotImplementedError("Block Diffusion requires the partial_dtensor backend")
            if config.training.dtype != "float32":
                raise ValueError("Block Diffusion requires FP32 master weights")
            if self.args.kv_dtype is None:
                self.args = replace(self.args, kv_dtype=config.training.mixed_precision_param)

        def get_nparams_and_flops(self, model, seq_len):
            budget = self.args.parameter_budget()
            return budget["total_parameters"], 12 * budget["active_with_head"] * seq_len

    def __init__(self, config: Config):
        super().__init__(replace(config.args, dtype="float32"))
        self.layers = Layers(self.layers)
        self.enable_weight_tying = self.args.tie_word_embeddings
        for layer in self.layers:
            if isinstance(layer.mlp, MoE):
                layer.moe = NativeMoE(layer.mlp)
                del layer.mlp
                layer.moe_enabled = True  # pyrefly: ignore [bad-argument-type]

    @property
    def tok_embeddings(self):
        return self.embed_tokens

    def init_states(self, *, buffer_device=None):
        # The source constructors initialize parameters. There are no buffers.
        pass

    def conditionally_unused_gradient_parameters(self, seq_len: int) -> frozenset[str]:
        # Source RetrievalAttention._read sees at most seq_len clean rows.
        # Neither index projection reaches the loss until one complete remote
        # block falls outside the local window.
        if seq_len >= self.args.sliding_window + self.args.block_size:
            return frozenset()
        return frozenset(
            f"layers.{layer_id}.self_attn.{name}.weight"
            for layer_id, kind in enumerate(self.args.layer_types or ())
            if kind == "topk_linear"
            for name in ("index_q", "index_k")
        )

    def build_attention_masks(self, tokens, labels, extra_inputs, *, cp_mesh=None, load_balancer_type=None):
        if cp_mesh is not None:
            raise NotImplementedError("Block Diffusion does not implement CP")
        return tokens, labels, dict(extra_inputs)

    def forward(self, tokens, positions=None, cache=None, mask=None, *, phase=None):  # pyrefly: ignore [bad-override]
        if cache is not None or mask is not None or phase is not None:
            if positions is None:
                raise ValueError("Reference attention needs RoPE positions")
            return super().forward(tokens, positions, cache, mask, phase=phase)
        return self.forward_training(tokens)[0]


def parallelize_block_diffusion(model, *, parallel_dims, training, parallelism, compile_config, ac_config, dump_folder):
    from torchtitan.config import TORCH_DTYPE_MAP

    mesh = parallel_dims.get_optional_mesh("ep")
    dp_names = ["dp_replicate", "fsdp"] if parallel_dims.dp_replicate_enabled else ["fsdp"]
    dp_mesh = parallel_dims.get_mesh(dp_names)
    for layer in model.layers:
        if getattr(layer, "moe_enabled", False):
            layer.moe.routed_experts.apply_expert_parallel(mesh)
            # Do not convert the FP32 reference router weights through BF16.
            # The row probabilities and top-k selections use FP32 parameters.
            fully_shard(
                layer.moe.router,
                mesh=dp_mesh,
                mp_policy=MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32),
            )
    if ac_config is not None:
        ac_config.build(dump_folder=dump_folder).apply(model)
    edp_names = ["dp_replicate", "efsdp"] if parallel_dims.dp_replicate_enabled else ["efsdp"]
    apply_fsdp_to_decoder(
        model,
        dp_mesh,
        param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
        reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
        pp_enabled=False,
        cpu_offload=training.enable_cpu_offload,
        reshard_after_forward_policy=parallelism.fsdp_reshard_after_forward,
        ep_degree=parallel_dims.ep,
        edp_mesh=parallel_dims.get_optional_mesh(edp_names) if mesh is not None else None,
    )
    return model
