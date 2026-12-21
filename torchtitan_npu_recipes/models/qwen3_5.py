# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

from __future__ import annotations

import copy
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from functools import partial
from glob import escape
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file
from torch.distributed.tensor import DTensor, distribute_tensor
from torch.utils.checkpoint import checkpoint
from torchtitan.components.checkpointer import MODEL
from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.components.data import (
    ConcatThenSplitPackingConfig,
    FirstFitPackingConfig,
    GrainDataLoader,
    HuggingFaceStreamingSource,
    IndexedJsonlSource,
    SingleDatasetConfig,
)
from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator
from torchtitan.components.data.multimodal.mm_datasets import MM_DATASETS, VisionProcessor
from torchtitan.components.data.text_datasets import TextProcessor
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import AdamW, LRSchedulersContainer
from torchtitan.config import OverrideConfig, apply_overrides, derive
from torchtitan.config.transform import ContextParallelTransform
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.common.attention import VarlenInnerAttention
from torchtitan.models.common.attention.gdn import GDN, InnerGDN
from torchtitan.models.common.config_utils import DEFAULT_DEBUG_MODEL_SEQ_LEN
from torchtitan.models.common.moe import MoE
from torchtitan.models.qwen3_5.rope import MRoPE
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.tools import filesystem
from torchtitan.trainer import Trainer
from torchtitan_recipes.tests.models import qwen3_5 as _upstream_config_registry

from torchtitan_npu.config import OptimConfig, OptimizerConfig, TrainingConfig
from torchtitan_npu.extensions.components.validation import is_checkpoint_manifest_complete, verify_checkpoint_manifest
from torchtitan_npu.extensions.torchtitan.components.checkpoint import CheckpointManager
from torchtitan_npu.models.qwen3_5 import (
    NPUQwen35Model,
    Qwen35TextModel,
    Qwen35TextStateDictAdapter,
    model_registry,
    split_gate_up,
)
from torchtitan_npu.models.qwen3_5.chat_processor import QwenSFTTokenizer
from torchtitan_npu.models.qwen3_5.dataloader import (
    SFTGrainDataLoader,
    TrimmedTextCollator,
    file_digest,
    raw_sft_dataset,
)
from torchtitan_npu.models.qwen3_5.lora import apply_qwen_dense_lora
from torchtitan_npu.models.qwen3_5.peft_adapter import QwenPEFTAdapter, is_lora_parameter
from torchtitan_npu.override.qwen3_5.gated_delta import AscContextParallelInnerGDN
from torchtitan_npu.override.qwen3_5.parallelize import QwenParallelismConfig
from torchtitan_npu.override.qwen3_5.pointwise import AscQwenMRoPE
from torchtitan_npu.override.qwen3_5.varlen_attention import AscCPVarlenInnerAttention

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor, nn
    from torchtitan.config.override import OverrideImport
    from torchtitan.models.base.module import Module

    _SavedTensorHooks = tuple[Callable[[Tensor], object], Callable[[object], Tensor]]


class QwenSFTCheckpointManager(CheckpointManager):
    @dataclass(kw_only=True, slots=True)
    class Config(CheckpointManager.Config):
        target_steps: int | None = None

    def __init__(self, config: Config, *, sd_adapter, extra_states, **kwargs):
        if not isinstance(sd_adapter, Qwen35TextStateDictAdapter):
            raise TypeError("Qwen SFT checkpointing requires the text model's state dict adapter")
        self.text_adapter = sd_adapter
        self.target_steps = config.target_steps
        super().__init__(
            config, sd_adapter=sd_adapter, extra_states={**extra_states, "qwen_hf_source": sd_adapter}, **kwargs
        )

    def load(self, step: int = -1) -> bool:
        loaded = super().load(step)
        if self.target_steps is not None:
            completed = self.states["train_state"].num_completed_steps
            if completed >= self.target_steps:
                raise ValueError(f"Target step {self.target_steps} must exceed restored step {completed}.")
        return loaded

    def _load_checkpoint(self, states, checkpoint_id, *, from_hf: bool, from_quantized: bool) -> None:
        if from_hf:
            self.text_adapter.prepare_hf_load(checkpoint_id)
        super()._load_checkpoint(states, checkpoint_id, from_hf=from_hf, from_quantized=from_quantized)

    def _save_last_step(self, curr_step: int) -> None:
        if self.last_save_in_hf:
            with self.text_adapter.export_hf():
                super()._save_last_step(curr_step)
        else:
            super()._save_last_step(curr_step)


logger = logging.getLogger(__name__)

_BASE_KEY = "qwen_lora_base"
# Serialized identity from the earlier candidate, accepted for native DCP resume.
_LEGACY_BASE_KEY = "qwen_a3_lora_base"
_HF_SOURCE_KEY = "qwen_hf_source"
_PEFT_WEIGHTS = "adapter_model.safetensors"
_PEFT_CONFIG = "adapter_config.json"
_PEFT_RECEIPT = "qwen_lora_export.json"


def _base_identity(root):
    """Keep the existing Qwen native-DCP base identity contract."""
    path = Path(root).resolve(strict=True)
    index = path / "model.safetensors.index.json"
    if index.is_file():
        files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        files = ["model.safetensors"]
    entries = []
    for filename in ["config.json", *files]:
        stat = (path / filename).resolve(strict=True).stat()
        entries.append((filename, stat.st_size, stat.st_mtime_ns))
    return json.dumps((str(path), entries), separators=(",", ":"))


class _FrozenBaseView:
    """Expose only the frozen HF weights to the existing Qwen checkpoint adapter."""

    def __init__(self, model):
        self.model = model

    def state_dict(self):
        return {key: value for key, value in self.model.state_dict().items() if not is_lora_parameter(key)}

    def load_state_dict(self, state):
        self.model.load_state_dict(state)


class QwenLoRACheckpointManager(QwenSFTCheckpointManager):
    @dataclass(kw_only=True, slots=True)
    class Config(QwenSFTCheckpointManager.Config):
        last_save_model_only: bool = False
        adapter_rank: int = 64
        adapter_alpha: float = 128.0
        initial_peft_path: str | None = None
        last_save_in_peft: bool = True
        peft_base_model_name_or_path: str | None = None

        def __post_init__(self) -> None:
            QwenSFTCheckpointManager.Config.__post_init__(self)
            if self.last_save_model_only or self.last_save_in_hf:
                raise ValueError("Qwen LoRA uses resumable adapter DCP and optional PEFT export.")
            if self.async_mode != "disabled":
                raise ValueError("Qwen LoRA requires synchronous DCP before publishing adapters.")
            if self.last_save_in_peft and filesystem.is_remote(self.folder):
                raise ValueError("Qwen PEFT export requires a local checkpoint folder.")

    def __init__(self, config, **kwargs):
        if not config.initial_load_path or not config.initial_load_in_hf or not config.initial_load_model_only:
            raise ValueError("Qwen LoRA requires a fixed model-only HF base.")
        if config.initial_load_in_hf_quantized:
            raise ValueError("Qwen LoRA requires an unquantized HF base.")
        if config.async_mode != "disabled":
            raise ValueError("Qwen LoRA requires synchronous DCP before publishing adapters.")
        destination = filesystem.join(kwargs.get("base_folder", ""), config.folder)
        if config.last_save_in_peft and filesystem.is_remote(destination):
            raise ValueError("Qwen PEFT export requires a local checkpoint folder.")
        adapter = kwargs.get("sd_adapter")
        if not isinstance(adapter, QwenPEFTAdapter):
            raise TypeError("Qwen LoRA requires the model's PEFT state-dict adapter.")
        peft_config = adapter.peft_adapter_config()
        if (config.adapter_rank, config.adapter_alpha) != (peft_config["r"], peft_config["lora_alpha"]):
            raise ValueError("Qwen checkpoint rank and alpha must match the model's LoRA configuration.")
        self._validate_trainable_model(kwargs["model_parts"])

        self.peft_adapter = adapter
        self.initial_peft_path = config.initial_peft_path
        self.last_save_in_peft = config.last_save_in_peft
        self.peft_base_model_name_or_path = config.peft_base_model_name_or_path
        self.base_identity = _base_identity(config.initial_load_path)
        self.checkpoint_identity = json.dumps(
            {"base": self.base_identity, "rank": config.adapter_rank, "alpha": config.adapter_alpha},
            sort_keys=True,
        )
        super().__init__(config, **kwargs)

    @staticmethod
    def _validate_trainable_model(model_parts):
        unsupported = sorted(
            name
            for model in model_parts
            for name, parameter in model.named_parameters(remove_duplicate=False)
            if parameter.requires_grad and not is_lora_parameter(name)
        )
        if unsupported:
            raise ValueError(f"Qwen adapter-only checkpoints require a frozen base: {unsupported[:8]}")

    def _adapter_state(self, flat, states):
        model = states[MODEL]
        buffers = set()
        for part in model.model:
            buffers.update(canonical_fqn(name) for name, _ in part.named_buffers(remove_duplicate=False))
        return {key: value for key, value in flat.items() if key in states or key in buffers or is_lora_parameter(key)}

    def _validate_adapter_keys(self, keys):
        expected = set(self.peft_adapter.adapter_shapes())
        actual = {key for key in keys if is_lora_parameter(key)}
        if expected != actual:
            raise ValueError("Incomplete or incompatible Qwen LoRA adapter target set.")

    def _flattened_model_states_sd(self, state_dict=None):
        flat = super()._flattened_model_states_sd(state_dict)
        if state_dict is not None:
            return flat
        self._validate_trainable_model(self.states[MODEL].model)
        result = self._adapter_state(flat, self.states)
        self._validate_adapter_keys(result)
        result[_BASE_KEY] = self.checkpoint_identity
        return result

    def _is_resumable_checkpoint(self, checkpoint_dir: str) -> bool:
        return super()._is_resumable_checkpoint(checkpoint_dir) and is_checkpoint_manifest_complete(
            checkpoint_dir,
            required=self.verify_hash_manifest,
        )

    def _load_base(self, model, checkpoint_id):
        if _base_identity(checkpoint_id) != self.base_identity:
            raise ValueError("Qwen LoRA frozen base files changed.")
        # Qwen's upstream from_hf also resolves tied embeddings and LM head;
        # preserve its existing complete-base conversion and DCP load.
        super()._load_checkpoint({MODEL: _FrozenBaseView(model)}, checkpoint_id, from_hf=True, from_quantized=False)

    def _read_peft(self):
        if not self.initial_peft_path:
            return None
        root = Path(self.initial_peft_path)
        config = json.loads((root / _PEFT_CONFIG).read_text())
        self.peft_adapter.validate_peft_config(config)
        receipt = root / _PEFT_RECEIPT
        if receipt.is_file():
            publication = json.loads(receipt.read_text())
            # The HF shard map is provenance for PEFT exports. Only DCP resume requires an exact match.
            hashes = publication["sha256"]
            for filename in (_PEFT_CONFIG, _PEFT_WEIGHTS):
                if file_digest(root / filename) != hashes[filename]:
                    raise ValueError(f"Qwen PEFT checksum mismatch: {filename}")
        source = load_file(str(root / _PEFT_WEIGHTS), device="cpu")
        return self.peft_adapter.from_peft(source)

    def _load_peft(self, model, adapters):
        destination = model.state_dict()
        self._validate_adapter_keys(destination)
        loaded = {}
        for key, value in adapters.items():
            target = destination[key]
            if value.shape != target.shape:
                raise ValueError(f"Qwen PEFT shape does not match the native model: {key}")
            value = value.to(device=target.device, dtype=target.dtype)
            if isinstance(target, DTensor):
                value = distribute_tensor(value, target.device_mesh, target.placements)
            loaded[key] = value
        model.load_state_dict(loaded)

    def _load_checkpoint(self, states, checkpoint_id, *, from_hf, from_quantized):
        if MODEL not in states:
            return super()._load_checkpoint(states, checkpoint_id, from_hf=from_hf, from_quantized=from_quantized)
        model = states[MODEL]
        if from_hf:
            if from_quantized:
                raise ValueError("Qwen LoRA requires unquantized base weights.")
            self._load_base(model, checkpoint_id)
            adapters = self._read_peft()
            if adapters is not None:
                self._load_peft(model, adapters)
            return

        if not self._is_resumable_checkpoint(checkpoint_id):
            raise ValueError("Qwen LoRA checkpoint publication is incomplete.")
        if self.verify_hash_manifest:
            verify_checkpoint_manifest(checkpoint_id)
        saved = set(dcp.FileSystemReader(checkpoint_id).read_metadata().state_dict_metadata)
        # DCP metadata also contains optimizer slots named after adapter FQNs.
        self._validate_adapter_keys(key for key in saved if key.partition(".")[0] not in self.states)
        identity_keys = {_BASE_KEY, _LEGACY_BASE_KEY} & saved
        if len(identity_keys) != 1:
            raise ValueError("Qwen adapter checkpoint must have exactly one frozen-base identity.")
        identity_key = identity_keys.pop()
        group = getattr(self, "_metadata_pg", None)
        source_keys = {f"{_HF_SOURCE_KEY}.path", f"{_HF_SOURCE_KEY}.layout"}
        if not source_keys.issubset(saved):
            raise ValueError("Qwen LoRA checkpoint is missing its serialized HF weight source.")
        metadata: dict[str, Any] = {identity_key: "", _HF_SOURCE_KEY: {"path": "", "layout": ""}}
        dcp.load(metadata, checkpoint_id=checkpoint_id, process_group=group)
        if metadata[identity_key] != self.checkpoint_identity:
            raise ValueError("Qwen LoRA checkpoint has a different frozen base or adapter scaling.")

        self._load_base(model, self.initial_load_path)
        if metadata[_HF_SOURCE_KEY]["layout"] != self.text_adapter.state_dict()["layout"]:
            raise ValueError("Qwen LoRA checkpoint has a different HF weight layout.")
        flat = self._adapter_state(super()._flattened_model_states_sd(states), states)
        # Earlier adapter-only DCPs did not include model buffers. The HF base
        # still initializes them. Continue restoring every recorded training state.
        flat = {key: value for key, value in flat.items() if key in states or key in saved}
        dcp.load(flat, checkpoint_id=checkpoint_id, process_group=group)
        model.load_state_dict(flat)

    def _rank_zero_io(self, action):
        distributed = dist.is_available() and dist.is_initialized()
        status: list[str | None] = [None]
        if not distributed or dist.get_rank() == 0:
            try:
                action()
            except Exception as error:
                status[0] = f"{type(error).__name__}: {error}"
        if distributed:
            dist.broadcast_object_list(status, src=0, group=getattr(self, "_metadata_pg", None))
        if status[0] is not None:
            raise RuntimeError(f"Qwen PEFT publication failed: {status[0]}")

    @staticmethod
    def _check_peft_destination(destination: Path):
        if destination.exists():
            raise FileExistsError(f"PEFT checkpoint already exists at {destination}")

    @staticmethod
    def _finalize_peft_directory(destination: Path, config, tensors, *, source_step: int, base_layout: str):
        QwenLoRACheckpointManager._check_peft_destination(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".peft-", dir=destination.parent) as directory:
            staging = Path(directory) / "adapter"
            staging.mkdir()
            save_file(tensors, str(staging / _PEFT_WEIGHTS), metadata={"format": "pt"})
            (staging / _PEFT_CONFIG).write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
            receipt = {
                "format": "qwen-peft-lora-v2",
                "source_step": source_step,
                "model_tensors": len(tensors),
                "base_layout_sha256": base_layout,
                "sha256": {name: file_digest(staging / name) for name in (_PEFT_WEIGHTS, _PEFT_CONFIG)},
            }
            (staging / _PEFT_RECEIPT).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
            staging.rename(destination)

    @torch.no_grad()
    def export_peft(self, destination: Path, *, source_step: int):
        """Gather only adapter factors and publish a standard PEFT directory."""
        self._validate_trainable_model(self.states[MODEL].model)
        if not self.initial_load_path or _base_identity(self.initial_load_path) != self.base_identity:
            raise ValueError("Qwen LoRA frozen base files changed.")
        self.text_adapter.prepare_hf_load(self.initial_load_path)
        config = self.peft_adapter.peft_adapter_config(
            base_model_name_or_path=self.peft_base_model_name_or_path or self.initial_load_path,
        )
        state = self.states[MODEL].state_dict()
        self._validate_adapter_keys(state)
        rank = dist.get_rank() if dist.is_initialized() else 0
        adapter_state = {}
        for key in sorted(self.peft_adapter.adapter_shapes()):
            value = state[key]
            full = value.full_tensor() if isinstance(value, DTensor) else value
            if rank == 0:
                adapter_state[key] = full.detach().to(device="cpu", dtype=self.export_dtype, copy=True).contiguous()
            del full

        def publish():
            self._finalize_peft_directory(
                destination,
                config,
                self.peft_adapter.to_peft(adapter_state),
                source_step=source_step,
                base_layout=self.text_adapter.state_dict()["layout"],
            )

        self._rank_zero_io(publish)
        logger.info("Saved Qwen PEFT adapter at %s", destination)

    @torch.no_grad()
    def save(self, curr_step: int, last_step: bool = False) -> bool:
        export = last_step and self.last_save_in_peft and self._should_save(curr_step, last_step)
        destination = Path(self._create_checkpoint_id(curr_step)) / "peft" if export else None
        if destination is not None:
            self._rank_zero_io(lambda: self._check_peft_destination(destination))
        # Finish the training-state DCP and its integrity manifest first. The
        # PEFT subdirectory is published atomically and has its own receipt.
        saved = super().save(curr_step, last_step)
        if destination is not None and saved:
            self.export_peft(destination, source_step=curr_step)
        return saved


@dataclass(kw_only=True, slots=True)
class QwenFullActivationRematConfig(FullActivationRematConfig):
    """Recompute Qwen blocks without torch_remat's NPU storage placeholders."""

    retain_gdn_attention: int = 0

    def apply(
        self,
        model: Module,
        *,
        saved_tensors_hooks: Callable[[nn.Module, str], _SavedTensorHooks | None] | None = None,
    ) -> None:
        if saved_tensors_hooks is not None:
            raise ValueError("Qwen full activation recomputation does not support custom saved tensor hooks.")
        # Wrap forward before FSDP, keeping the model's checkpoint keys intact.
        remaining = self.retain_gdn_attention
        for block in model.get_submodule("layers").children():
            feed_forward = getattr(block, "feed_forward", None)
            regions: list[nn.Module] = [block]
            if isinstance(feed_forward, MoE):
                # Checkpoint stateless projections so routing counters update once.
                regions = [
                    block.get_submodule("attention"),
                    feed_forward.routed_experts.get_submodule("w13"),
                    feed_forward.routed_experts.get_submodule("w2"),
                ]
                if feed_forward.shared_experts is not None:
                    regions.append(feed_forward.shared_experts)
            elif remaining > 0 and isinstance(block.attention, GDN):
                regions = [block.get_submodule("feed_forward")]
                remaining -= 1
            for region in regions:
                region.forward = partial(
                    checkpoint, region.forward, use_reentrant=False, determinism_check=self.determinism_check
                )


def _multimodal_dataloader() -> GrainDataLoader.Config:
    """Build the multimodal loader for DATASET, honouring DATASET_PATH.

    The dataset, collator and shuffle policy are the upstream multimodal ones;
    this constructs the loader directly instead of patching a text loader.
    """
    dataset_name = os.environ.get("DATASET", "cc12m-test")
    if dataset_name not in MM_DATASETS:
        raise ValueError(f"Unknown DATASET {dataset_name!r}; expected one of {sorted(MM_DATASETS)}")
    dataset = copy.deepcopy(MM_DATASETS[dataset_name])
    dataset_path = os.environ.get("QWEN_DATASET_PATH") or os.environ.get("DATASET_PATH")
    if dataset_path is not None and not dataset_path.strip():
        raise ValueError("QWEN_DATASET_PATH / DATASET_PATH must be non-empty when set")
    if dataset_path:
        source = dataset.source
        assert isinstance(source, HuggingFaceStreamingSource.Config)
        source.path = dataset_path
    processor = dataset.processor
    assert isinstance(processor, VisionProcessor.Config)
    return GrainDataLoader.Config(
        dataset=dataset,
        collator=MultiModalCollator.Config(
            build_mrope_positions=True,
            patch_size=processor.patch_size,
            temporal_patch_size=processor.temporal_patch_size,
            spatial_merge_size=processor.spatial_merge_size,
        ),
        streaming_shuffle_buffer_size=128,
    )


def qwen35_debugmodel(seq_len: int | None = DEFAULT_DEBUG_MODEL_SEQ_LEN) -> Trainer.Config:
    config = _upstream_config_registry.qwen35_debugmodel(seq_len=seq_len)
    config.model = derive(config.model, NPUQwen35Model.Config)
    config.dataloader = _multimodal_dataloader()
    return config


def qwen35_debugmodel_varlen_attn(seq_len: int | None = DEFAULT_DEBUG_MODEL_SEQ_LEN) -> Trainer.Config:
    config = qwen35_debugmodel(seq_len=seq_len)
    config.model = model_registry("debugmodel", parallelism=config.parallelism, seq_len=seq_len, attn_backend="varlen")
    config.training.disable_cuda_graphs = True
    return config


def qwen35_debugmodel_moe(
    seq_len: int | None = DEFAULT_DEBUG_MODEL_SEQ_LEN,
) -> Trainer.Config:
    config = _upstream_config_registry.qwen35_debugmodel_moe(seq_len=seq_len)
    config.model = derive(config.model, NPUQwen35Model.Config)
    config.dataloader = _multimodal_dataloader()
    return config


def qwen35_0_8b(seq_len: int | None = None) -> Trainer.Config:
    raise NotImplementedError("Qwen3.5 0.8B recipe requires migration to TorchTitan 0.4")


def qwen35_2b(seq_len: int | None = None) -> Trainer.Config:
    raise NotImplementedError("Qwen3.5 2B recipe requires migration to TorchTitan 0.4")


def qwen35_4b(seq_len: int | None = None) -> Trainer.Config:
    raise NotImplementedError("Qwen3.5 4B recipe requires migration to TorchTitan 0.4")


def qwen35_9b(seq_len: int | None = None) -> Trainer.Config:
    raise NotImplementedError("Qwen3.5 9B recipe requires migration to TorchTitan 0.4")


def qwen35_35b_a3b(seq_len: int | None = None) -> Trainer.Config:
    raise NotImplementedError("Qwen3.5 35B-A3B recipe requires migration to TorchTitan 0.4")


def qwen35_27b(seq_len: int | None = None) -> Trainer.Config:
    raise NotImplementedError("Qwen3.5 27B recipe requires migration to TorchTitan 0.4")


def qwen35_122b_a10b(seq_len: int | None = None) -> Trainer.Config:
    raise NotImplementedError("Qwen3.5 122B-A10B recipe requires migration to TorchTitan 0.4")


def qwen35_397b_a17b(seq_len: int | None = None) -> Trainer.Config:
    raise NotImplementedError("Qwen3.5 397B-A17B recipe requires migration to TorchTitan 0.4")


def qwen35_debugmodel_moe_float8_lora(seq_len: int | None = 512) -> Trainer.Config:
    """LoRA on NPU block-FP8 weights with block-32 activation quantization."""
    from torchtitan.config.transform import (
        LoRATransform,
        apply_transforms,
    )
    from torchtitan.models.common.linear import GroupedLinear, Linear

    from torchtitan_npu.extensions.adaptor.torchao.param_swaps import block_fp8_param_swap
    from torchtitan_npu.extensions.adaptor.torchao.recipes import NpuQuantizeConverter

    config = _upstream_config_registry.qwen35_debugmodel_moe(seq_len=seq_len)
    config.model = model_registry(
        "debugmodel_moe",
        parallelism=config.parallelism,
        seq_len=seq_len,
        converters=[
            NpuQuantizeConverter.Config(
                base_config=block_fp8_param_swap(),
                unified_npu_quant_modules=(Linear.Config, GroupedLinear.Config),
            )
        ],
    )
    return apply_transforms(
        config,
        [
            LoRATransform(
                rank=8,
                alpha=16.0,
                target_modules=["w13", "w2"],
            )
        ],
    )


def _text_sft_config(
    *,
    flavor: str,
    length: int,
    cp: int,
    dp_shard: int,
    steps: int,
    load_checkpoint: bool,
    long_text: bool = True,
    dataloader: GrainDataLoader.Config | None = None,
) -> Trainer.Config:
    parallelism = QwenParallelismConfig(
        data_parallel_shard_degree=dp_shard,
        tensor_parallel_degree=1,
        context_parallel_degree=cp,
        context_parallel_load_balancer=None,
    )
    model = derive(
        model_registry(flavor, parallelism=parallelism, seq_len=length, attn_backend="varlen"),
        Qwen35TextModel.Config,
        text_only=True,
        vision_encoder=None,
        local_compile_regions=[],
    )
    overrides: list[OverrideImport] = []
    if cp > 1:
        ContextParallelTransform(
            inner_attention_map={VarlenInnerAttention: AscCPVarlenInnerAttention, InnerGDN: AscContextParallelInnerGDN}
        ).transform(model)
        native_gdn = "torchtitan_npu.override.qwen3_5.gated_delta.context_parallel"
    else:
        native_gdn = "torchtitan_npu.override.qwen3_5.gated_delta.npu"
        overrides.append("torchtitan_npu.override.qwen3_5.varlen_attention.asc")
    overrides.append("torchtitan_npu.override.qwen3_5.gated_delta.qwen_sft")
    # Chunked CE accumulates several LM-head gradients within one optimizer step.
    # Keep each contribution's previous BF16 rounding before accumulation.
    model.lm_head.inplace_wgrad_accum = False

    assets = os.environ.get("HF_ASSETS_PATH", "./assets/hf/Qwen3.5-27B")
    checkpoint = QwenSFTCheckpointManager.Config(
        interval=1000 if long_text else 256,
        last_save_model_only=long_text,
        last_save_in_hf=long_text,
        export_dtype="bfloat16" if long_text else "float32",
    )
    if load_checkpoint:
        checkpoint.initial_load_path = str(Path(os.environ.get("CHECKPOINT_INITIAL_LOAD_PATH", assets)).resolve())
        checkpoint.initial_load_model_only = True
        checkpoint.initial_load_in_hf = True
    if dataloader is None:
        files = os.environ.get("DATA_FILES", "").strip()
        if files and Path(files).is_file():
            dataset, input_contract = raw_sft_dataset(dataset_path=files)
        else:
            patterns = tuple(path.strip() for path in files.split(",") if path.strip())
            dataset, input_contract = raw_sft_dataset(patterns=patterns)
        dataloader = SFTGrainDataLoader.Config(
            dataset=FirstFitPackingConfig(dataset=dataset, num_packing_bins=1),
            input_contract=input_contract,
            seed=42,
        )
    if length >= 32768:
        dataloader.max_num_documents = 512
    config = Trainer.Config(
        model=model,
        hf_assets_path=assets,
        tokenizer=QwenSFTTokenizer.Config(),
        dataloader=dataloader,
        training=TrainingConfig(
            max_context_length=length,
            num_tokens_per_microbatch_per_dp_rank=length,
            steps=steps,
            disable_cuda_graphs=True,
        ),
        parallelism=parallelism,
        activation_remat=QwenFullActivationRematConfig(),
        loss=ChunkedLossWrapper.Config(loss_fn=CrossEntropyLoss.Config(global_vocab_size=model.vocab_size)),
        optim=OptimConfig(
            max_norm=1.0,
            optimizer=OptimizerConfig(optimizers=[AdamW.Config(pattern=r".*", lr=1e-5, weight_decay=0.1)]),
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=16, decay_ratio=1.0, min_lr_factor=0.1),
        ),
        checkpointer=checkpoint,
        metrics=MetricsProcessor.Config(log_freq=1),
        override=OverrideConfig(imports=overrides),
    )
    # Apply the native default before user overrides can select another GDN.
    apply_overrides(OverrideConfig(imports=[native_gdn]), config)
    return config


def qwen35_27b_4k_sft(*, seq_len: int | None = None) -> Trainer.Config:
    return _text_4k("27B", seq_len=seq_len)


def qwen35_9b_cpt() -> Trainer.Config:
    return _text_4k("9B", cpt=True)


def qwen35_27b_cpt() -> Trainer.Config:
    return _text_4k("27B", cpt=True)


def _text_4k(flavor: str, *, seq_len: int | None = None, cpt: bool = False) -> Trainer.Config:
    if cpt and not os.environ.get("HF_ASSETS_PATH"):
        raise ValueError("Set HF_ASSETS_PATH to the intended Qwen3.5-series base checkpoint.")
    length = seq_len if seq_len is not None else int(os.environ.get("SEQ_LEN", "4096"))
    if not 64 <= length <= 4096 or length % 64:
        raise ValueError("seq_len must be a multiple of 64 in [64, 4096].")
    config = _text_sft_config(
        flavor=flavor,
        length=length,
        cp=1,
        dp_shard=-1,
        steps=int(os.environ.get("QWEN_STEPS", "256")),
        load_checkpoint=True,
        long_text=False,
        dataloader=_cpt_dataloader() if cpt else None,
    )
    if cpt:
        config.dump_folder = os.environ.get("DUMP_FOLDER", f"./outputs/qwen_{flavor.lower()}_cpt")
    return config


def _cpt_dataloader() -> GrainDataLoader.Config:
    files = os.environ.get("DATA_FILES", "").strip()
    if not files:
        raise ValueError("Set DATA_FILES to a Qwen CPT JSONL file containing text.")
    patterns = (escape(files),) if Path(files).is_file() else tuple(p.strip() for p in files.split(",") if p.strip())
    dataset = SingleDatasetConfig(
        source=IndexedJsonlSource.Config(patterns=patterns),
        processor=TextProcessor.Config(),
        post_filters=(lambda sample: sample is not None,),
    )
    return GrainDataLoader.Config(dataset=ConcatThenSplitPackingConfig(dataset=dataset))


def _text_lora_config(
    *,
    flavor: str,
    seq_len: int | None,
    cp: int,
    dp_shard: int,
    packed_fla: bool = False,
    cpt: bool = False,
) -> Trainer.Config:
    if not os.environ.get("HF_ASSETS_PATH"):
        raise ValueError("Set HF_ASSETS_PATH to the intended Qwen3.5-series base checkpoint.")
    length = seq_len if seq_len is not None else int(os.environ.get("SEQ_LEN", "4096"))
    if cp < 1 or not 64 <= length <= 262144 or length % 64 or length % cp:
        raise ValueError("LoRA context length must be a supported multiple of 64 and the CP degree.")
    config = _text_sft_config(
        flavor=flavor,
        length=length,
        cp=cp,
        dp_shard=dp_shard,
        steps=int(os.environ.get("QWEN_STEPS", "256")),
        load_checkpoint=True,
        long_text=False,
        dataloader=_cpt_dataloader() if cpt else None,
    )
    assert isinstance(config.model, Qwen35TextModel.Config)
    if packed_fla:
        _configure_packed_fla(config, lora=True)
    else:
        split_gate_up(config.model, enable_sequence_parallel=config.parallelism.enable_sequence_parallel)
    # Freeze only after the recipe's exact NPU overrides have installed the
    # concrete attention and normalization configs. Frozen subclasses would
    # otherwise prevent exact target matching in the trainer.
    apply_overrides(config.override, config)
    config.override.imports = []
    rank = int(os.environ.get("LORA_RANK", "64"))
    alpha = float(os.environ.get("LORA_ALPHA", "128"))
    config.model = apply_qwen_dense_lora(config.model, rank=rank, alpha=alpha)
    assert isinstance(config.checkpointer, QwenSFTCheckpointManager.Config)
    config.checkpointer = derive(
        config.checkpointer,
        QwenLoRACheckpointManager.Config,
        adapter_rank=rank,
        adapter_alpha=alpha,
        interval=32,
        initial_peft_path=os.environ.get("LORA_ADAPTER_PATH") or None,
        last_save_in_peft=os.environ.get("QWEN_LAST_SAVE_IN_PEFT", "1") == "1",
        peft_base_model_name_or_path=os.environ.get("QWEN_PEFT_BASE_MODEL_NAME_OR_PATH") or None,
    )
    if not packed_fla:
        config.optim.optimizer.optimizers = [
            AdamW.Config(pattern=r".*", lr=float(os.environ.get("QWEN_LR", "1e-5")), weight_decay=0.0)
        ]
    suffix = ("_cpt" if cpt else "") + ("_128k_fla" if packed_fla else "")
    config.dump_folder = os.environ.get("DUMP_FOLDER", f"./outputs/qwen_{flavor.lower()}_lora{suffix}")
    return config


def qwen35_9b_lora_sft(*, seq_len: int | None = None, cp: int = 1, dp_shard: int = -1) -> Trainer.Config:
    return _text_lora_config(flavor="9B", seq_len=seq_len, cp=cp, dp_shard=dp_shard)


def qwen35_27b_lora_sft(*, seq_len: int | None = None, cp: int = 1, dp_shard: int = -1) -> Trainer.Config:
    return _text_lora_config(flavor="27B", seq_len=seq_len, cp=cp, dp_shard=dp_shard)


def qwen35_9b_lora_128k_cp8_fla() -> Trainer.Config:
    return _text_lora_config(flavor="9B", seq_len=131072, cp=8, dp_shard=2, packed_fla=True)


def qwen35_27b_lora_128k_cp8_fla() -> Trainer.Config:
    return _text_lora_config(flavor="27B", seq_len=131072, cp=8, dp_shard=2, packed_fla=True)


def qwen35_9b_lora_cpt(*, seq_len: int | None = None, cp: int = 1, dp_shard: int = -1) -> Trainer.Config:
    return _text_lora_config(flavor="9B", seq_len=seq_len, cp=cp, dp_shard=dp_shard, cpt=True)


def qwen35_27b_lora_cpt(*, seq_len: int | None = None, cp: int = 1, dp_shard: int = -1) -> Trainer.Config:
    return _text_lora_config(flavor="27B", seq_len=seq_len, cp=cp, dp_shard=dp_shard, cpt=True)


def qwen35_9b_lora_cpt_128k_cp8_fla() -> Trainer.Config:
    return _text_lora_config(flavor="9B", seq_len=131072, cp=8, dp_shard=2, packed_fla=True, cpt=True)


def qwen35_27b_lora_cpt_128k_cp8_fla() -> Trainer.Config:
    return _text_lora_config(flavor="27B", seq_len=131072, cp=8, dp_shard=2, packed_fla=True, cpt=True)


def qwen35_27b_long_text_sft() -> Trainer.Config:
    return _text_sft_config(
        flavor="27B",
        length=32768,
        cp=4,
        dp_shard=-1,
        steps=int(os.environ.get("QWEN_STEPS", "256")),
        load_checkpoint=True,
    )


def qwen35_27b_sft_64k_cp8() -> Trainer.Config:
    return _text_sft_config(
        flavor="27B",
        length=65536,
        cp=8,
        dp_shard=2,
        steps=int(os.environ.get("QWEN_STEPS", "256")),
        load_checkpoint=True,
    )


def run_qwen3_5_4k(*, seq_len: int | None = None) -> Trainer.Config:
    if not os.environ.get("HF_ASSETS_PATH"):
        raise ValueError("Set HF_ASSETS_PATH to the Qwen3.5-series Hugging Face model directory.")
    config = qwen35_27b_4k_sft(seq_len=seq_len)
    config.dump_folder = os.environ.get("DUMP_FOLDER", "./outputs/qwen3_5_4k_sft")
    return config


run_qwen_sft = run_qwen3_5_4k


def run_qwen3_5_32k_cp8() -> Trainer.Config:
    return _cp8_sft(32768, 16, "./outputs/qwen3_5_32k_sft")


def run_qwen3_5_32k_cp8_fla() -> Trainer.Config:
    from torchtitan_npu.override.qwen3_5.fla import use_master_fla

    config = _cp8_sft(32768, 4, "./outputs/qwen3_5_32k_fla_sft")
    use_master_fla(config)
    _configure_fla_training(config)
    config.debug.seed = 42
    config.debug.deterministic = True
    return config


def run_qwen3_5_64k_cp8() -> Trainer.Config:
    return _cp8_sft(65536, 32, "./outputs/qwen3_5_64k_sft")


def run_qwen3_5_64k_cp8_fla() -> Trainer.Config:
    config = _cp8_sft(65536, 4, "./outputs/qwen3_5_64k_fla_sft")
    _configure_packed_fla(config, lora=False)
    return config


def qwen35_27b_cpt_64k_cp8_fla() -> Trainer.Config:
    config = _cp8_sft(65536, 4, "./outputs/qwen3_5_64k_fla_cpt", dataloader=_cpt_dataloader())
    _configure_packed_fla(config, lora=False)
    return config


def run_qwen3_5_128k_cp8() -> Trainer.Config:
    return _cp8_sft(131072, 64, "./outputs/qwen3_5_128k_sft")


def _cp8_sft(
    length: int, loss_chunks: int, dump_folder: str, *, dataloader: GrainDataLoader.Config | None = None
) -> Trainer.Config:
    if not os.environ.get("HF_ASSETS_PATH"):
        raise ValueError("Set HF_ASSETS_PATH to the Qwen3.5-series Hugging Face model directory.")
    config = _text_sft_config(
        flavor="27B",
        length=length,
        cp=8,
        dp_shard=2,
        steps=int(os.environ.get("QWEN_STEPS", "256")),
        load_checkpoint=True,
        long_text=False,
        dataloader=dataloader,
    )
    config.parallelism.fsdp_reshard_after_forward = "always"
    assert isinstance(config.loss, ChunkedLossWrapper.Config)
    config.loss.num_chunks = loss_chunks
    config.dump_folder = os.environ.get("DUMP_FOLDER", dump_folder)
    return config


def _configure_fla_training(config: Trainer.Config) -> None:
    assert isinstance(config.training, TrainingConfig)
    assert isinstance(config.loss, ChunkedLossWrapper.Config)
    config.activation_remat = QwenFullActivationRematConfig(retain_gdn_attention=2)
    config.training.mixed_precision_reduce = "bfloat16"
    config.training.num_tokens_per_train_step = 2 * config.training.num_tokens_per_microbatch_per_dp_rank
    config.training.extension.allow_hf32 = False
    config.loss.num_chunks = 4


def _configure_packed_fla(config: Trainer.Config, *, lora: bool) -> None:
    from torchtitan_npu.override.qwen3_5.fla import use_packed_fla

    assert isinstance(config.model, Qwen35TextModel.Config)
    assert isinstance(config.training, TrainingConfig)
    assert isinstance(config.loss, ChunkedLossWrapper.Config)
    length = config.training.num_tokens_per_microbatch_per_dp_rank
    if config.parallelism.context_parallel_degree != 8 or config.parallelism.data_parallel_shard_degree != 2:
        raise ValueError("The packed FLA preset requires CP8 and FSDP2.")
    if not lora:
        assert isinstance(config.dataloader, GrainDataLoader.Config)
        config.dataloader.collator = derive(config.dataloader.collator, TrimmedTextCollator.Config, alignment=256)
        for layer in config.model.layers:
            attention = layer.attention
            if isinstance(attention.inner_attention, AscCPVarlenInnerAttention.Config):
                attention.inner_attention.packed_qkv_exchange = True
                attention.inner_attention.native_gqa = True
            if isinstance(getattr(attention, "rope", None), MRoPE.Config):
                attention.rope = derive(attention.rope, AscQwenMRoPE.Config)
        assert isinstance(config.parallelism, QwenParallelismConfig)
        config.parallelism.force_sum_reduction_for_comms = True
    # Keep the original normalization and projection layout for adapters.
    use_packed_fla(config, full_local_rows=0 if lora else length // 8, mixed_norm=not lora)
    config.parallelism.fsdp_reshard_after_forward = "always"
    _configure_fla_training(config)
    config.optim.optimizer.optimizers = [
        AdamW.Config(
            pattern=r".*",
            lr=float(os.environ.get("QWEN_LR", "1.5e-5" if lora else "1e-6")),
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.0,
            fused=True,
        )
    ]
    config.optim.lr_scheduler.warmup_steps = min(config.training.steps, 8) if lora else 0
    config.optim.lr_scheduler.decay_type = "cosine"
    config.optim.lr_scheduler.decay_ratio = None
    config.optim.lr_scheduler.min_lr_factor = 0.2


def qwen3_5_27b_sft_64k_cp8() -> Trainer.Config:
    config = qwen35_27b_sft_64k_cp8()
    config.dump_folder = os.environ.get("DUMP_FOLDER", "./outputs/qwen_v040_27b_sft_64k_cp8")
    return config
