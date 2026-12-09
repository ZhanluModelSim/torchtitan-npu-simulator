from dataclasses import dataclass

from torchtitan.components.loss import BaseLoss
from torchtitan.components.optimizer import default_adamw
from torchtitan.config import ParallelismConfig, TrainingConfig
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from .gemini_scenario import hybrid_10t
from .model import BlockDiffusionTrainingModel, parallelize_block_diffusion
from .reference import ModelArgs


class BlockDiffusionLoss(BaseLoss):
    """The root forward owns diffusion targets, the head, and the two source means."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseLoss.Config):
        pass

    def __init__(self, config, *, compile_config=None):
        pass

    def set_lm_head(self, head):
        pass

    def __call__(self, pred, labels, global_valid_tokens=None, **kwargs):
        if global_valid_tokens is None:
            return pred, {}
        return pred * (labels.numel() / global_valid_tokens), {}


def _config(args, flavor, num_mtp_layers):
    if num_mtp_layers:
        raise ValueError("Block Diffusion has no MTP modules")
    return Trainer.Config(
        model_spec=ModelSpec(
            name="block_diffusion",
            flavor=flavor,
            model=BlockDiffusionTrainingModel.Config(args=args),
            parallelize_fn=parallelize_block_diffusion,
            pipelining_fn=None,
            post_optimizer_build_fn=None,
            state_dict_adapter=None,
        ),
        parallelism=ParallelismConfig(spmd_backend="partial_dtensor"),
        training=TrainingConfig(local_batch_size=1, seq_len=128, steps=10, mixed_precision_param="bfloat16"),
        loss=BlockDiffusionLoss.Config(),
        optimizer=default_adamw(lr=8e-4),
    )


def block_diffusion_debugmodel(*, num_mtp_layers=0):
    return _config(
        ModelArgs(
            num_hidden_layers=3,
            layer_types=("linear", "full", "topk_linear"),
            num_experts=4,
            sliding_window=4,
            retrieval_top_k=2,
            retrieval_index_dim=8,
            linear_feature_dim=16,
        ),
        "debugmodel",
        num_mtp_layers,
    )


def block_diffusion_hybrid_10t(*, num_mtp_layers=0):
    return _config(hybrid_10t(), "hybrid-10t", num_mtp_layers)


def block_diffusion_hybrid_10t_batched(*, num_mtp_layers=0):
    """Explicit experimental workload with source-equivalent tiled retrieval."""
    from dataclasses import replace

    return _config(replace(hybrid_10t(), batch_training_retrieval=True), "hybrid-10t-batched", num_mtp_layers)
