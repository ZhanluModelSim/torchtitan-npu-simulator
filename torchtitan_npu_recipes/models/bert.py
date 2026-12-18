# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""BERT pretraining and SST-2 fine-tuning on TorchTitan 0.4."""

import os
from dataclasses import dataclass
from functools import partial
from typing import cast

from torch.utils.checkpoint import checkpoint
from torchtitan.components.optim import AdamW, LRSchedulersContainer
from torchtitan.config import DebugConfig, OverrideConfig, ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.common import Linear
from torchtitan.observability.metrics import MetricsProcessor

from torchtitan_npu.config import OptimConfig, OptimizerConfig, QuantizationRecipe, TrainingConfig
from torchtitan_npu.extensions.torchtitan.trainer import TrainerEx
from torchtitan_npu.models.bert import model_registry
from torchtitan_npu.models.bert.checkpoint import BertCheckpointManager
from torchtitan_npu.models.bert.dataloader import (
    BertClassificationDataLoader,
    BertClassificationMicrobatchLoader,
    BertPretrainingDataLoader,
    BertPretrainingMicrobatchLoader,
)
from torchtitan_npu.models.bert.loss import BertClassificationLoss, BertPreTrainingLoss
from torchtitan_npu.models.bert.metrics import BertPretrainingMetrics
from torchtitan_npu.models.bert.optimization import BertLRSchedulerConfig, GoogleBertAdam
from torchtitan_npu.models.bert.tokenizer import BertTokenizer
from torchtitan_npu.models.bert.validate import BertPretrainingValidator, BertValidator


class _BertPretrainingTrainer(TrainerEx):
    @dataclass(kw_only=True, slots=True)
    class Config(TrainerEx.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)
        assert isinstance(self.metrics_processor, BertPretrainingMetrics)
        assert isinstance(self.engine.loss_fn, BertPreTrainingLoss)
        self.metrics_processor.loss_fn = self.engine.loss_fn


class _BertFullActivationRemat(FullActivationRematConfig):
    def apply(self, model, **kwargs):
        for layer in model.bert.encoder.layer:
            layer.forward = partial(checkpoint, layer.forward, use_reentrant=False, preserve_rng_state=True)


def _checkpointer_config(task: str, assets: str, interval: int):
    env = os.environ
    mode = env.get("BERT_LOAD_MODE", "auto")
    if mode != "auto" and task != "sst2":
        raise ValueError("Explicit BERT_LOAD_MODE is supported for SST-2 fine-tuning")
    if mode not in {"auto", "hf", "dcp", "resume"}:
        raise ValueError(f"Unknown BERT_LOAD_MODE={mode!r}. Choose auto, hf, dcp or resume")
    legacy_format = env.get("BERT_INITIAL_LOAD_IN_HF")
    if mode == "auto":
        load_hf = task != "pretraining" if legacy_format is None else legacy_format == "1"
    else:
        load_hf = mode == "hf"
        if legacy_format is not None and (mode == "resume" or legacy_format != str(int(load_hf))):
            raise ValueError("BERT_INITIAL_LOAD_IN_HF conflicts with BERT_LOAD_MODE")
    path = env.get("BERT_INITIAL_LOAD_PATH", assets if load_hf else None)
    if mode == "resume" and path:
        raise ValueError("BERT_LOAD_MODE=resume reads the output directory. Unset BERT_INITIAL_LOAD_PATH")
    if task != "pretraining" and mode != "resume" and not path:
        raise ValueError("Set BERT_INITIAL_LOAD_PATH to the initial checkpoint directory")
    return BertCheckpointManager.Config(
        load_mode=mode,
        phase_transition_path=env.get("BERT_PHASE_TRANSITION_PATH"),
        interval=int(env.get("BERT_CHECKPOINT_INTERVAL", interval)),
        load_only=env.get("BERT_LOAD_ONLY") == "1",
        last_save_model_only=False,
        initial_load_model_only=bool(path),
        initial_load_in_hf=load_hf,
        initial_load_path=os.path.abspath(path) if path else None,
    )


def _recipe(flavor: str, task: str):
    env = os.environ
    pretraining = task == "pretraining"
    sst2 = task == "sst2"
    if pretraining:
        default_steps, default_global_batch, default_local_batch = 1_000_000, 256, 32
    elif sst2:
        default_steps, default_global_batch, default_local_batch = 6313, 32, 32 // int(env.get("NGPU", 1))
    else:
        default_steps, default_global_batch, default_local_batch = 1000, -1, 8
    seq_len = int(env.get("BERT_SEQ_LEN", 128))
    steps = int(env.get("BERT_STEPS", default_steps))
    global_batch = int(env.get("BERT_GLOBAL_BATCH_SIZE", default_global_batch))
    local_batch = int(env.get("BERT_LOCAL_BATCH_SIZE", default_local_batch))
    lr = float(env.get("BERT_LR", 1e-4 if pretraining else 2e-5))
    assets = env.get("HF_ASSETS_PATH", f"./assets/hf/bert-{flavor}-uncased")
    model = model_registry(flavor, task="pretraining" if pretraining else "classification")
    if env.get("BERT_EAGER") != "1":
        model.local_compile_regions = ["bert_encoder_layer"]
    if not pretraining:
        model.truncate_classifier_init = sst2  # pyrefly: ignore [missing-attribute]
    if model.local_compile_regions or not pretraining:
        linear_scope = model.bert.encoder if pretraining else model
        for _, linear, _, _ in linear_scope.traverse(Linear.Config):
            linear.inplace_wgrad_accum = False

    seed = int(env.get("BERT_SEED", 42))
    validation_path = env.get("BERT_VALIDATION_PATH")
    if env.get("BERT_VALIDATION_ENABLED") == "1" and not validation_path:
        raise ValueError("Supply the validation dataset via --validator.dataloader.dataset-path")
    validator = None
    validation_settings = {
        "freq": int(env.get("BERT_VALIDATION_FREQ", steps)),
        "steps": int(env.get("BERT_VALIDATION_STEPS", -1)),
    }
    if pretraining:
        loader = BertPretrainingMicrobatchLoader.Config(
            dataset_path=env.get("DATASET_PATH", "./datasets/bert_pretraining/book-wikipedia/manifest.json"),
            text_key=env.get("BERT_TEXT_KEY", "text"),
            text_pair_key=env.get("BERT_TEXT_PAIR_KEY", "text_pair"),
            seed=seed,
            mlm_projection_slots=int(env.get("BERT_MLM_PROJECTION_SLOTS", 0)),
            shuffle_buffer_size=int(env.get("BERT_SHUFFLE_BUFFER_SIZE", 4096)),
        )
        if validation_path:
            validator = BertPretrainingValidator.Config(
                **validation_settings,
                dataloader=BertPretrainingDataLoader.Config(
                    dataset_path=validation_path,
                    mlm_projection_slots=loader.mlm_projection_slots,
                    text_key=loader.text_key,
                    text_pair_key=loader.text_pair_key,
                    seed=seed,
                    infinite=False,
                    shuffle=False,
                    drop_last=False,
                ),
            )
    else:
        dataset_path = env.get("DATASET_PATH")
        if not dataset_path:
            raise ValueError("Set DATASET_PATH to a labeled classification training TSV")
        loader = BertClassificationMicrobatchLoader.Config(
            dataset_path=dataset_path,
            num_labels=int(env.get("BERT_NUM_LABELS", 2)),
            text_key=env.get("BERT_TEXT_KEY", "text"),
            text_pair_key=env.get("BERT_TEXT_PAIR_KEY"),
            label_key=env.get("BERT_LABEL_KEY", "label"),
            seed=seed,
            shuffle_buffer_size=int(env.get("BERT_SHUFFLE_BUFFER_SIZE", 100 if sst2 else 0)),
        )
        if validation_path:
            validator = BertValidator.Config(
                **validation_settings,
                dataloader=BertClassificationDataLoader.Config(
                    dataset_path=validation_path,
                    num_labels=loader.num_labels,
                    text_key=loader.text_key,
                    text_pair_key=loader.text_pair_key,
                    label_key=loader.label_key,
                    infinite=False,
                    shuffle=False,
                    drop_last=False,
                ),
            )

    optimizer = GoogleBertAdam.Config
    optimizer_options = {}
    scheduler = BertLRSchedulerConfig
    if task == "classification":
        optimizer = AdamW.Config
        optimizer_options = {"betas": (0.9, 0.999), "foreach": True, "fused": False}
        scheduler = LRSchedulersContainer.Config
    quantized = env.get("BERT_QUANTIZED_TRAINING") == "1"
    precision = "w8a8_int" if quantized else "bf16"
    trainer = _BertPretrainingTrainer.Config if pretraining else TrainerEx.Config
    metrics = BertPretrainingMetrics.Config if pretraining else MetricsProcessor.Config
    config = trainer(
        model=model,
        hf_assets_path=assets,
        dump_folder=env.get("BERT_OUTPUT_DIR", f"./outputs/bert_{flavor}_{task}_{precision}"),
        tokenizer=BertTokenizer.Config(),
        dataloader=loader,
        validator=validator,
        loss=BertPreTrainingLoss.Config() if pretraining else BertClassificationLoss.Config(),
        training=TrainingConfig(
            max_context_length=seq_len,
            num_tokens_per_microbatch_per_dp_rank=local_batch * seq_len,
            num_tokens_per_train_step=global_batch * seq_len if global_batch != -1 else -1,
            steps=steps,
            dtype="float32" if sst2 else "bfloat16",
            mixed_precision_param="bfloat16",
            mixed_precision_reduce="float32",
            disable_cuda_graphs=True,
        ),
        parallelism=ParallelismConfig(enable_sequence_parallel=False),
        activation_remat=None if sst2 else _BertFullActivationRemat(),
        optim=OptimConfig(
            optimizer=OptimizerConfig(
                optimizers=[
                    optimizer(
                        pattern=r".*(?:\.bias|\.layer_norm\.weight)$", lr=lr, weight_decay=0.0, **optimizer_options
                    ),
                    optimizer(pattern=r".*", lr=lr, weight_decay=0.01, **optimizer_options),
                ]
            ),
            lr_scheduler=scheduler(
                warmup_steps=int(env.get("BERT_WARMUP_STEPS", 10_000 if pretraining else steps // 10)),
                total_steps=1_000_000 if pretraining else steps,
                decay_type="linear",
                decay_ratio=1.0,
                min_lr_factor=0.0,
            ),
            max_norm=float(env.get("BERT_MAX_NORM", 1.0)),
        ),
        checkpointer=_checkpointer_config(task, assets, 10_000 if pretraining else steps),
        metrics=metrics(log_freq=int(env.get("BERT_LOG_FREQ", 1)), enable_tensorboard=True),
        debug=DebugConfig(seed=seed),
        override=OverrideConfig(imports=["torchtitan_npu.override.bert.attention.fused_attention"]),
    )
    if env.get("BERT_QUANTIZATION_RECIPE"):
        config.extension.quantization.recipe = cast("QuantizationRecipe", env["BERT_QUANTIZATION_RECIPE"])
    config.extension.quantization.enable_quantized_training = quantized
    model.update_from_config(config=config)
    return config


def bert_base_pretraining():
    return _recipe("base", "pretraining")


def bert_large_pretraining():
    return _recipe("large", "pretraining")


def bert_base_sst2():
    return _recipe("base", "sst2")


def bert_large_sst2():
    return _recipe("large", "sst2")


def bert_base():
    return _recipe("base", "classification")


def bert_large():
    return _recipe("large", "classification")
