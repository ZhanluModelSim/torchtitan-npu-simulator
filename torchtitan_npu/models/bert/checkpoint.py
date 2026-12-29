# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Use the existing DCP lifecycle, validating BERT HF imports before reading."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torchtitan.components.checkpointer import LR_SCHEDULER, MODEL, OPTIMIZER, ModelWrapper
from torchtitan.tools import filesystem

from torchtitan_npu.extensions.components.validation import verify_checkpoint_manifest
from torchtitan_npu.extensions.torchtitan.components.checkpoint import CheckpointManager

from .state_dict_adapter import BertStateDictAdapter
from .tokenizer import bert_vocab_sha256

logger = logging.getLogger(__name__)


class _BertForwardConfig:
    """Restore non-tensor HF settings that affect the QA forward pass."""

    def __init__(self, bert):
        self.bert = bert

    def state_dict(self):
        layer = self.bert.encoder.layer[0]
        return {
            "hidden_dropout": self.bert.embeddings.dropout_prob,
            "attention_dropout": layer.attention.self_attention.dropout_prob,
            "gelu_approximate": layer.intermediate.gelu_approximate,
            "layer_norm_eps": self.bert.embeddings.layer_norm.eps,
        }

    def load_state_dict(self, state):
        if state != self.state_dict():
            logger.info("Restoring BERT forward settings from checkpoint: %s", state)
        hidden_dropout, eps = state["hidden_dropout"], state["layer_norm_eps"]
        self.bert.embeddings.dropout_prob = hidden_dropout
        self.bert.embeddings.layer_norm.eps = eps
        for layer in self.bert.encoder.layer:
            layer.attention.self_attention.dropout_prob = state["attention_dropout"]
            layer.intermediate.gelu_approximate = state["gelu_approximate"]
            for output in (layer.attention.output, layer.output):
                output.dropout_prob = hidden_dropout
                output.layer_norm.eps = eps


class _BertRNGState:
    """Preserve each rank's dropout stream across a native training restart."""

    def __init__(self, device: torch.device):
        self.device = device  # pyrefly: ignore [read-only]
        self.rank_key = f"rank_{dist.get_rank() if dist.is_initialized() else 0}"
        self.backend = torch.get_device_module(device) if device.type != "cpu" else None

    def state_dict(self):
        state = {"cpu": torch.get_rng_state()}
        if self.backend is not None:
            state["device"] = self.backend.get_rng_state(self.device)
        return {self.rank_key: state}

    def load_state_dict(self, state_dict):
        state = state_dict[self.rank_key]
        torch.set_rng_state(state["cpu"].cpu())
        if self.backend is not None:
            self.backend.set_rng_state(state["device"].cpu(), self.device)


_INT8_WRAPPER_STREAM_MARKER = b"torchao_npu.wrapper_tensors.int8_wrapper_tensor"
_WRAPPER_STREAM_PROBE_BYTES = 8192


def _register_int8_wrapper_if_present(checkpoint_id, metadata, state_keys: set[str]) -> None:
    """Register the INT8 wrapper only when a native checkpoint contains one.

    DCP serializes a wrapper tensor as a whole object. Its class path is in the
    beginning of the corresponding ``.distcp`` stream, so probing each stream
    avoids importing the optional quantization package for ordinary checkpoints.
    """
    checkpoint_path = Path(checkpoint_id)
    scanned_streams: set[tuple[str, int, int]] = set()
    for index, storage in metadata.storage_data.items():
        if index.fqn not in state_keys:
            continue
        stream_key = (storage.relative_path, storage.offset, storage.length)
        if stream_key in scanned_streams:
            continue
        scanned_streams.add(stream_key)
        storage_path = checkpoint_path / storage.relative_path
        with storage_path.open("rb") as stream:
            stream.seek(storage.offset)
            probe_size = min(_WRAPPER_STREAM_PROBE_BYTES, storage.length)
            if _INT8_WRAPPER_STREAM_MARKER not in stream.read(probe_size):
                continue
        from torchao_npu.wrapper_tensors.int8_wrapper_tensor import Int8TrainingWeightWrapperTensor  # noqa: F401

        return


class _BertModelLoadState:
    """Prepare native weights after the checkpointer verifies the manifest."""

    def __init__(self, model: ModelWrapper, checkpoint_id: str, vocab_sha256: str):
        self.model = model
        self.checkpoint_id = checkpoint_id
        self.vocab_sha256 = vocab_sha256

    def state_dict(self):
        weights = self.model.state_dict()
        reader = dcp.FileSystemReader(self.checkpoint_id)
        metadata = reader.read_metadata()
        if "bert_vocab_sha256" not in metadata.state_dict_metadata:
            raise ValueError(f"BERT checkpoint has no vocabulary signature: {self.checkpoint_id}")
        signature = {"bert_vocab_sha256": ""}
        dcp.load(signature, storage_reader=reader, no_dist=True)
        if signature["bert_vocab_sha256"] != self.vocab_sha256:
            raise ValueError(f"BERT checkpoint token-to-ID mapping differs from the tokenizer: {self.checkpoint_id}")
        _register_int8_wrapper_if_present(self.checkpoint_id, metadata, set(weights))
        return weights

    def load_state_dict(self, state_dict):
        self.model.load_state_dict(state_dict)


class BertCheckpointManager(CheckpointManager):
    @dataclass(kw_only=True, slots=True)
    class Config(CheckpointManager.Config):
        load_mode: str = "hf"
        """Choose an HF/DCP initial source or an explicit native resume."""
        resume_path: str | None = None
        """Output directory whose latest checkpoint is used for an explicit resume."""
        load_head: bool | None = None
        """Load the serialized SQuAD head, or auto-detect it for HF imports."""

    def __init__(self, config: Config, **kwargs):
        self.load_mode = config.load_mode
        if self.load_mode in {"hf", "dcp"}:
            if not config.initial_load_path or not config.initial_load_model_only:
                raise ValueError(f"BERT_LOAD_MODE={self.load_mode} requires initial model weights")
            if config.initial_load_in_hf != (self.load_mode == "hf"):
                raise ValueError(f"Checkpoint format conflicts with BERT_LOAD_MODE={self.load_mode}")
        elif self.load_mode == "resume":
            if config.initial_load_path or config.exclude_from_loading:
                raise ValueError("BERT_LOAD_MODE=resume requires a full checkpoint without load overrides")
            if config.resume_path is not None and filesystem.is_remote(config.resume_path):
                raise ValueError("BERT resume_path must use a local output directory")
        else:
            raise ValueError(f"Unknown BERT load mode {self.load_mode!r}")
        if config.resume_path is not None and self.load_mode != "resume":
            raise ValueError("resume_path requires BERT_LOAD_MODE=resume")
        if config.last_save_in_hf or config.initial_load_in_hf_quantized:
            raise ValueError("BERT currently supports floating-point HF import and native DCP checkpoints only")
        self.load_head = config.load_head
        self.resume_path = config.resume_path
        self.checkpoint_subfolder = config.folder
        adapter = kwargs["sd_adapter"]
        if not isinstance(adapter, BertStateDictAdapter) or not adapter.hf_assets_path:
            raise ValueError("BERT checkpointing requires tokenizer assets for vocabulary verification")
        self.vocab_sha256 = bert_vocab_sha256(Path(adapter.hf_assets_path))
        super().__init__(config, **kwargs)
        device = next(kwargs["model_parts"][0].parameters()).device
        self.states["bert_rng"] = _BertRNGState(device)
        self.states["bert_forward_config"] = _BertForwardConfig(kwargs["model_parts"][0].bert)

    def dcp_save(self, state_dict, *args, **kwargs):
        # Both periodic training checkpoints and model-only exports pass here.
        return super().dcp_save({**state_dict, "bert_vocab_sha256": self.vocab_sha256}, *args, **kwargs)

    def load(self, step: int = -1) -> bool:
        if self.load_mode != "resume":
            return super().load(step)
        original_folder = self.folder
        load_folder = original_folder
        if step == -1:
            step = self._find_load_step()
            if step <= 0 and self.resume_path is not None:
                load_folder = filesystem.join(self.resume_path, self.checkpoint_subfolder)
                step = self._find_load_step(load_folder)
        elif self.resume_path is not None:
            load_folder = filesystem.join(self.resume_path, self.checkpoint_subfolder)
        if step <= 0:
            raise FileNotFoundError(f"No training checkpoint to resume in {load_folder} (step > 0 required)")
        self.folder = load_folder
        try:
            return super().load(step)
        finally:
            self.folder = original_folder

    def _load_hf_model(self, model: ModelWrapper, checkpoint_id: str, *, from_quantized: bool) -> None:
        if self.verify_hash_manifest:
            verify_checkpoint_manifest(checkpoint_id)
        adapter = self.sd_adapter
        if not isinstance(adapter, BertStateDictAdapter):
            raise TypeError("BERT HF loading requires BertStateDictAdapter")
        target = model.state_dict()
        forward = adapter.prepare_load(target, checkpoint_id, load_head=self.load_head)
        weights = adapter.to_hf(target, to_quantized_layout=from_quantized)
        reader = adapter.get_hf_storage_reader(checkpoint_id, from_quantized)
        if self._metadata_pg is not None:
            logger.info("Loading BERT Hugging Face checkpoint with Gloo plan communication")
        dcp.load(weights, storage_reader=reader, process_group=self._metadata_pg)
        model.load_state_dict(adapter.from_hf(weights, is_quantized_layout=from_quantized))
        self.states["bert_forward_config"].load_state_dict(forward)

    def _load_checkpoint(self, states: dict[str, Any], checkpoint_id, *, from_hf: bool, from_quantized: bool) -> None:
        if from_hf:
            self._load_hf_model(states[MODEL], checkpoint_id, from_quantized=from_quantized)
            return
        if MODEL in states:
            states = {**states, MODEL: _BertModelLoadState(states[MODEL], checkpoint_id, self.vocab_sha256)}
        super()._load_checkpoint(states, checkpoint_id, from_hf=False, from_quantized=from_quantized)
        if states.get(LR_SCHEDULER) is not None and states.get(OPTIMIZER) is not None:
            # DCP also restores the optimizer's old lr. Apply the current
            # schedule after both loads, without advancing the step counter.
            for scheduler in states[LR_SCHEDULER]:
                for group, lr in zip(scheduler.optimizer.param_groups, scheduler.get_last_lr(), strict=True):
                    group["lr"] = lr
