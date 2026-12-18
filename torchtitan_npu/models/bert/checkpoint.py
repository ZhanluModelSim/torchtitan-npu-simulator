# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Use the existing DCP lifecycle, validating BERT HF imports before reading."""

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.metadata import TensorStorageMetadata
from torch.distributed.collective_utils import broadcast
from torchtitan.components.checkpointer import DATALOADER, MODEL, CheckpointManager, ModelWrapper

from .state_dict_adapter import BertStateDictAdapter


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


_WORD_EMBEDDINGS = "bert.embeddings.word_embeddings.weight"
_MLM_DECODER = "cls.predictions.decoder.weight"
_INT8_WRAPPER_STREAM_MARKER = b"torchao_npu.wrapper_tensors.int8_wrapper_tensor"
_WRAPPER_STREAM_PROBE_BYTES = 8192


def _register_int8_wrapper_if_present(checkpoint_id, state_keys: set[str]) -> None:
    """Register the INT8 wrapper only when a native checkpoint contains one.

    DCP serializes a wrapper tensor as a whole object. Its class path is in the
    beginning of the corresponding ``.distcp`` stream, so probing each stream
    avoids importing the optional quantization package for ordinary checkpoints.
    """
    reader = dcp.FileSystemReader(checkpoint_id)
    metadata = reader.read_metadata()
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


def _check_tied_weights(checkpoint_id, expected_shape):
    # Read separate CPU buffers in the saved dtype before DCP writes into the
    # shared Parameter. A conversion to the training dtype can hide differences.
    reader = dcp.FileSystemReader(checkpoint_id)
    metadata = reader.read_metadata().state_dict_metadata
    weights = {}
    for key in (_WORD_EMBEDDINGS, _MLM_DECODER):
        entry = metadata.get(key)
        if not isinstance(entry, TensorStorageMetadata) or entry.size != expected_shape:
            raise ValueError(f"{checkpoint_id}: expected {key} with shape {tuple(expected_shape)}")
        weights[key] = torch.empty(entry.size, dtype=entry.properties.dtype, device="cpu")
    try:
        dcp.load(weights, storage_reader=reader, no_dist=True)
    except dcp.CheckpointException as exc:
        # DCP exceptions inherit BaseException. Propagate read failures to every rank.
        raise RuntimeError(f"Failed to read BERT tied weights from {checkpoint_id}: {exc}") from exc
    if not torch.equal(weights[_WORD_EMBEDDINGS], weights[_MLM_DECODER]):
        raise ValueError(
            f"{checkpoint_id}: {_WORD_EMBEDDINGS} and {_MLM_DECODER} differ. "
            "BERT pretraining requires a checkpoint with shared embedding and decoder weights."
        )


def _native_model_weights(target, checkpoint_id, *, model_only, group):
    # A plain Linear destination can still receive W8A8 tensors from DCP.
    _register_int8_wrapper_if_present(checkpoint_id, set(target))

    if _MLM_DECODER in target:
        broadcast(partial(_check_tied_weights, checkpoint_id, target[_MLM_DECODER].shape), pg=group)
    classifier = {name for name in target if name.startswith("classifier.")}
    if model_only and classifier:
        source = dcp.FileSystemReader(checkpoint_id).read_metadata().state_dict_metadata
        pretraining_heads = {"cls.predictions.decoder.weight", "cls.seq_relationship.weight"}
        if pretraining_heads.intersection(source) and not classifier.issubset(source):
            # DCP must plan every target backbone tensor, including missing ones.
            return {name: tensor for name, tensor in target.items() if name.startswith("bert.")}
    return target


class _BertModelLoadState:
    """Prepare native weights after the checkpointer verifies the manifest."""

    def __init__(self, model: ModelWrapper, checkpoint_id: str, *, model_only: bool, group):
        self.model = model
        self.checkpoint_id = checkpoint_id
        self.model_only = model_only
        self.group = group

    def state_dict(self):
        return _native_model_weights(
            self.model.state_dict(), self.checkpoint_id, model_only=self.model_only, group=self.group
        )

    def load_state_dict(self, state_dict):
        self.model.load_state_dict(state_dict)


class BertCheckpointManager(CheckpointManager):
    @dataclass(kw_only=True, slots=True)
    class Config(CheckpointManager.Config):
        load_mode: str = "auto"
        """Choose automatic loading, fresh HF/DCP initialization or native resume."""
        load_classifier: bool = False
        """Load an HF classification head only when label IDs have the same meaning."""
        phase_transition_path: str | None = None
        """Start a new data phase from a full local DCP, preserving optimizer, step and RNG."""

    def __init__(self, config: Config, **kwargs):
        self.load_mode = config.load_mode
        if self.load_mode in {"hf", "dcp"}:
            if not config.initial_load_path or not config.initial_load_model_only:
                raise ValueError(f"BERT_LOAD_MODE={self.load_mode} requires initial model weights")
            if config.initial_load_in_hf != (self.load_mode == "hf"):
                raise ValueError(f"Checkpoint format conflicts with BERT_LOAD_MODE={self.load_mode}")
        elif self.load_mode == "resume":
            if config.initial_load_path or config.phase_transition_path or config.exclude_from_loading:
                raise ValueError("BERT_LOAD_MODE=resume requires a full checkpoint from the output directory")
        elif self.load_mode != "auto":
            raise ValueError(f"Unknown BERT load mode {self.load_mode!r}")
        if config.last_save_in_hf or config.initial_load_in_hf_quantized:
            raise ValueError("BERT currently supports floating-point HF import and native DCP checkpoints only")
        self.phase_transition_path = None
        if config.phase_transition_path is not None:
            if config.initial_load_path or config.initial_load_in_hf or config.exclude_from_loading:
                raise ValueError("phase_transition_path requires a full native checkpoint without other load overrides")
            source = Path(config.phase_transition_path).resolve()
            destination = (Path(kwargs.get("base_folder", "")) / config.folder).resolve()
            if source.parent == destination:
                raise ValueError("Use a separate output directory for the new BERT data phase")
            self.phase_transition_path = str(source)
            config = replace(config, initial_load_path=str(source), initial_load_model_only=False)
        self.load_classifier = config.load_classifier
        super().__init__(config, **kwargs)
        device = next(kwargs["model_parts"][0].parameters()).device
        self.states["bert_rng"] = _BertRNGState(device)

    def _find_load_step(self, folder: str = "", max_step: int | None = None) -> int:
        step = super()._find_load_step(folder, max_step)
        if step >= 0 and self.load_mode in {"hf", "dcp"}:
            raise ValueError(
                f"BERT_LOAD_MODE={self.load_mode} requires a fresh output directory. "
                f"{self.folder} already contains step-{step}. Set BERT_OUTPUT_DIR to a new directory."
            )
        return step

    def load(self, step: int = -1) -> bool:
        if self.load_mode == "resume":
            if step == -1:
                step = self._find_load_step()
            if step <= 0:
                raise FileNotFoundError(f"No training checkpoint to resume in {self.folder} (step > 0 required)")
        elif self.load_mode in {"hf", "dcp"} and step != -1:
            raise ValueError(f"Explicit checkpoint step conflicts with BERT_LOAD_MODE={self.load_mode}")
        return super().load(step)

    def _prepare_hf_load(self, target, checkpoint_id):
        if not isinstance(self.sd_adapter, BertStateDictAdapter):
            raise TypeError("BERT HF loading requires BertStateDictAdapter")
        self.sd_adapter.prepare_load(target, checkpoint_id, load_classifier=self.load_classifier)

    def _load_checkpoint(self, states, checkpoint_id, *, from_hf: bool, from_quantized: bool) -> None:
        if self.phase_transition_path is not None and checkpoint_id == self.phase_transition_path:
            # Local restarts select their own step directory and restore its cursor.
            states = {key: value for key, value in states.items() if key != DATALOADER}
        if from_hf:
            self._prepare_hf_load(states[MODEL].state_dict(), checkpoint_id)
        elif MODEL in states:
            model = _BertModelLoadState(
                states[MODEL],
                checkpoint_id,
                model_only=states.keys() == {MODEL},
                group=getattr(self, "_metadata_pg", None) or dist.group.WORLD,
            )
            states = {**states, MODEL: model}
        super()._load_checkpoint(states, checkpoint_id, from_hf=from_hf, from_quantized=from_quantized)
