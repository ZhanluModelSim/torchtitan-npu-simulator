"""Numerical contract for Block Diffusion's short-window retrieval gradients."""

import torch

from torchtitan_npu.models.block_diffusion.model import BlockDiffusionTrainingModel
from torchtitan_npu.models.block_diffusion.reference import ModelArgs


def _tiny_model() -> BlockDiffusionTrainingModel:
    args = ModelArgs(
        vocab_size=32,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        intermediate_size=16,
        block_size=2,
        mask_token_id=31,
        sliding_window=4,
        retrieval_top_k=2,
        retrieval_index_dim=4,
        linear_feature_dim=4,
        diffusion_steps=2,
        layer_types=("topk_linear",),
        dtype="float32",
    )
    return BlockDiffusionTrainingModel(BlockDiffusionTrainingModel.Config(args=args))


def test_short_sequence_retrieval_parameters_are_only_declared_when_unused():
    model = _tiny_model()
    for seq_len in (3, 8):
        model.zero_grad(set_to_none=True)
        tokens = torch.randint(0, model.args.vocab_size - 1, (1, seq_len))
        loss, _, _ = model.forward_training(
            tokens, generator=torch.Generator().manual_seed(11)
        )
        loss.backward()

        declared = model.conditionally_unused_gradient_parameters(seq_len)
        names = {
            f"layers.0.self_attn.{name}.weight" for name in ("index_q", "index_k")
        }
        if seq_len < model.args.sliding_window + model.args.block_size:
            assert declared == names
            assert all(model.get_parameter(name).grad is None for name in names)
        else:
            assert declared == frozenset()
