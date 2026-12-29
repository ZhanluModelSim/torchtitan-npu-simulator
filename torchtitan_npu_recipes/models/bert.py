# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""BERT SQuAD fine-tuning recipes for TorchTitan 0.4."""

import os
from dataclasses import dataclass
from functools import partial
from typing import Literal, cast

from torch.utils.checkpoint import checkpoint
from torchtitan.config import DebugConfig, OverrideConfig, ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.common import Linear

from torchtitan_npu.config import OptimConfig, OptimizerConfig, QuantizationRecipe, TrainingConfig
from torchtitan_npu.extensions.torchtitan.trainer import TrainerEx
from torchtitan_npu.models.bert import model_registry
from torchtitan_npu.models.bert.checkpoint import BertCheckpointManager
from torchtitan_npu.models.bert.dataloader import (
    BertQuestionAnsweringDataLoader,
    BertQuestionAnsweringMicrobatchLoader,
)
from torchtitan_npu.models.bert.loss import BertQuestionAnsweringLoss
from torchtitan_npu.models.bert.metrics import BertQAMetricsProcessor
from torchtitan_npu.models.bert.optimization import BertLRSchedulerConfig, GoogleBertAdam
from torchtitan_npu.models.bert.tokenizer import BertTokenizer
from torchtitan_npu.models.bert.validate import BertQuestionAnsweringValidator


class _BertQATrainer(TrainerEx):
    @dataclass(kw_only=True, slots=True)
    class Config(TrainerEx.Config):
        pass

    def step_batches(self, batches):
        batches = super().step_batches(batches)
        if self.engine.parallelism_context.dp_enabled and isinstance(self.metrics_processor, BertQAMetricsProcessor):
            return self.metrics_processor.track_training_batches(self.engine, batches)
        return batches


class _BertFullActivationRemat(FullActivationRematConfig):
    def apply(self, model, **kwargs):
        for layer in model.bert.encoder.layer:
            layer.forward = partial(checkpoint, layer.forward, use_reentrant=False, preserve_rng_state=True)


def _checkpointer_config(assets: str, interval: int):
    env = os.environ
    mode = env.get("BERT_LOAD_MODE", "hf")
    if mode not in {"hf", "dcp", "resume"}:
        raise ValueError(f"Unknown BERT_LOAD_MODE={mode!r}. Choose hf, dcp or resume")

    initial_load_path = env.get("BERT_INITIAL_LOAD_PATH")
    if initial_load_path and mode not in {"hf", "dcp"}:
        raise ValueError("BERT_INITIAL_LOAD_PATH requires BERT_LOAD_MODE=hf or dcp")
    load_hf = mode == "hf"
    path = initial_load_path or (assets if load_hf else None)
    if mode == "dcp" and not path:
        raise ValueError("BERT_LOAD_MODE=dcp requires BERT_INITIAL_LOAD_PATH")

    resume_path = env.get("BERT_RESUME_PATH")
    if resume_path and mode != "resume":
        raise ValueError("BERT_RESUME_PATH requires BERT_LOAD_MODE=resume")
    return BertCheckpointManager.Config(
        load_mode=mode,
        resume_path=os.path.abspath(resume_path) if resume_path else None,
        interval=int(env.get("BERT_CHECKPOINT_INTERVAL", interval)),
        keep_latest_k=int(env.get("BERT_KEEP_LATEST_K", 2)),
        load_only=env.get("BERT_LOAD_ONLY") == "1",
        last_save_model_only=False,
        initial_load_model_only=bool(path),
        initial_load_in_hf=load_hf,
        initial_load_path=os.path.abspath(path) if path else None,
    )


def _validator_config(loader: BertQuestionAnsweringDataLoader.Config, steps: int):
    env = os.environ
    validation_path = env.get("BERT_VALIDATION_PATH")
    if not _env_flag("BERT_VALIDATION_ENABLED", default=bool(validation_path)):
        return None
    if not validation_path:
        raise ValueError("SQuAD validation requires BERT_VALIDATION_PATH")
    return BertQuestionAnsweringValidator.Config(
        freq=int(env.get("BERT_VALIDATION_FREQ", steps)),
        steps=int(env.get("BERT_VALIDATION_STEPS", -1)),
        n_best_size=int(env.get("BERT_N_BEST_SIZE", 20)),
        null_score_diff_threshold=float(env.get("BERT_NULL_SCORE_DIFF_THRESHOLD", 0.0)),
        dataloader=BertQuestionAnsweringDataLoader.Config(
            dataset_path=validation_path,
            max_query_length=loader.max_query_length,
            doc_stride=loader.doc_stride,
            max_answer_length=loader.max_answer_length,
            version_2_with_negative=loader.version_2_with_negative,
            infinite=False,
            shuffle=False,
            drop_last=False,
            include_metadata=True,
        ),
    )


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    if value not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


def _recipe(flavor: str, task: str):
    if task not in {"squad_v1", "squad_v2"}:
        raise ValueError(f"Unknown BERT task {task!r}; only SQuAD v1/v2 recipes are available")

    env = os.environ
    npu_count = int(env.get("NGPU", 1))
    steps = int(env.get("BERT_STEPS", 10_000))
    global_batch = int(env.get("BERT_GLOBAL_BATCH_SIZE", 12 * npu_count))
    local_batch = int(env.get("BERT_LOCAL_BATCH_SIZE", 12))
    seq_len = int(env.get("BERT_SEQ_LEN", 384))
    lr = float(env.get("BERT_LR", 3e-5))
    assets = env.get("HF_ASSETS_PATH", f"./assets/hf/bert-{flavor}-uncased")
    seed = int(env.get("BERT_SEED", 42))
    deterministic = _env_flag("BERT_DETERMINISTIC", default=False)
    activation_remat = _BertFullActivationRemat() if env.get("BERT_ACTIVATION_REMAT", "0") == "1" else None

    model = model_registry(flavor, task="question_answering")
    model.local_compile_regions = [] if _env_flag("BERT_EAGER", default=True) else ["bert_encoder_layer"]
    for _, linear, _, _ in model.traverse(Linear.Config):
        linear.inplace_wgrad_accum = False

    dataset_path = env.get("DATASET_PATH")
    if not dataset_path:
        raise ValueError("SQuAD training requires DATASET_PATH")
    loader = BertQuestionAnsweringMicrobatchLoader.Config(
        dataset_path=dataset_path,
        max_query_length=int(env.get("BERT_MAX_QUERY_LENGTH", 64)),
        doc_stride=int(env.get("BERT_DOC_STRIDE", 128)),
        max_answer_length=int(env.get("BERT_MAX_ANSWER_LENGTH", 30)),
        version_2_with_negative=task == "squad_v2",
        seed=seed,
        drop_last=False,
    )
    quantized = env.get("BERT_QUANTIZED_TRAINING") == "1"
    precision = "w8a8_int" if quantized else "bf16"
    training_dtype = cast("Literal['float32', 'bfloat16']", env.get("BERT_TRAINING_DTYPE", "float32"))
    mixed_precision_param = cast("Literal['float32', 'bfloat16']", env.get("BERT_MIXED_PRECISION_PARAM", "bfloat16"))
    config = _BertQATrainer.Config(
        model=model,
        hf_assets_path=assets,
        dump_folder=env.get("BERT_OUTPUT_DIR", f"./outputs/bert_{flavor}_{task}_{precision}"),
        tokenizer=BertTokenizer.Config(),
        dataloader=loader,
        validator=_validator_config(loader, steps),
        loss=BertQuestionAnsweringLoss.Config(),
        training=TrainingConfig(
            max_context_length=seq_len,
            num_tokens_per_microbatch_per_dp_rank=local_batch * seq_len,
            num_tokens_per_train_step=global_batch * seq_len,
            steps=steps,
            dtype=training_dtype,
            mixed_precision_param=mixed_precision_param,
            mixed_precision_reduce="float32",
            disable_cuda_graphs=True,
        ),
        parallelism=ParallelismConfig(enable_sequence_parallel=False),
        activation_remat=activation_remat,
        optim=OptimConfig(
            optimizer=OptimizerConfig(
                optimizers=[
                    GoogleBertAdam.Config(pattern=r".*(?:\.bias|\.layer_norm\.weight)$", lr=lr, weight_decay=0.0),
                    GoogleBertAdam.Config(pattern=r".*", lr=lr, weight_decay=0.01),
                ]
            ),
            lr_scheduler=BertLRSchedulerConfig(
                warmup_steps=int(env.get("BERT_WARMUP_STEPS", steps // 10)),
                total_steps=steps,
                decay_type="linear",
                decay_ratio=1.0,
                min_lr_factor=0.0,
            ),
            max_norm=float(env.get("BERT_MAX_NORM", 1.0)),
        ),
        checkpointer=_checkpointer_config(assets, int(env.get("BERT_CHECKPOINT_INTERVAL", 1000))),
        metrics=BertQAMetricsProcessor.Config(log_freq=int(env.get("BERT_LOG_FREQ", 1)), enable_tensorboard=True),
        debug=DebugConfig(seed=seed, deterministic=deterministic),
        override=OverrideConfig(
            imports=[]
            if env.get("BERT_DISABLE_FUSED_ATTENTION") == "1"
            else ["torchtitan_npu.override.bert.attention.fused_attention"]
        ),
    )
    if env.get("BERT_QUANTIZATION_RECIPE"):
        config.extension.quantization.recipe = cast("QuantizationRecipe", env["BERT_QUANTIZATION_RECIPE"])
    config.extension.quantization.enable_quantized_training = quantized
    model.update_from_config(config=config)
    return config


def bert_base_squad_v1():
    return _recipe("base", "squad_v1")


def bert_large_squad_v1():
    return _recipe("large", "squad_v1")


def bert_base_squad_v2():
    return _recipe("base", "squad_v2")


def bert_large_squad_v2():
    return _recipe("large", "squad_v2")
