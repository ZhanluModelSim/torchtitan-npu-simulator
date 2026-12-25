"""Build the uploaded 10T design scenario; defaults for omitted fields are explicit."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from .reference import ModelArgs, Transformer

CONFIG = Path(__file__).with_name("dlm_config.json")


def hybrid_10t():
    with CONFIG.open() as handle:
        c = json.load(handle)
    layers = tuple(c["layer_types"])
    if len(layers) != c["num_unique_layers"] or c["hidden_size"] % c["num_attention_heads"]:
        raise ValueError("inconsistent layer count or head geometry")
    if c["looped_transformer"]["num_looped_layers"] or c["conditional_memory_fraction"]:
        raise ValueError("this scenario assumes independent physical layers and no conditional tables")
    return ModelArgs(
        vocab_size=262144,
        tie_word_embeddings=False,
        mask_token_id=100,
        hidden_size=c["hidden_size"],
        num_hidden_layers=len(layers),
        num_attention_heads=c["num_attention_heads"],
        num_key_value_heads=c["num_kv_heads"],
        head_dim=c["hidden_size"] // c["num_attention_heads"],
        num_experts=c["num_experts"],
        num_experts_per_tok=c["experts_per_token"],
        moe_intermediate_size=c["expert_intermediate_size"],
        num_shared_experts=0,
        layer_types=layers,
        linear_feature_dim=c["linear_feature_dim"],
        retrieval_top_k=c["retrieval_top_k"],
        retrieval_index_dim=c["retrieval_index_dim"],
        sliding_window=c["sliding_window"],
        block_size=c["block_size"],
        diffusion_steps=c["diffusion_steps"],
        dtype="bfloat16",
    )


def slide_range_10t():
    """Illustrative top-16 routing geometry (16 selected out of 768).

    A shared FFN closes the slide's active-parameter budget. It is our proposed
    experiment, not a disclosed vendor architecture or a field in the JSON.
    """
    return replace(
        hybrid_10t(),
        num_experts_per_tok=16,
        num_shared_experts=1,
        intermediate_size=32768,
    )


if __name__ == "__main__":
    for label, args in (
        ("attachment", hybrid_10t()),
        ("slide range", slide_range_10t()),
    ):
        with torch.device("meta"):
            model = Transformer(args)
        physical = sum(p.numel() for p in model.parameters())
        budget = args.parameter_budget()
        assert physical == budget["total_parameters"], (physical, budget)
        print(
            label,
            dict(Counter(args.layer_types)),
            "total",
            physical,
            "active incl. head",
            budget["active_with_head"],
        )
