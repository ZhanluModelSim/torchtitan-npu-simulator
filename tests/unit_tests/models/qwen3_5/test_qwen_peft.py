# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import copy
import json
import os
from contextlib import closing
from dataclasses import dataclass
from unittest import TestCase
from unittest.mock import patch

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file
from torchtitan.components.checkpointer import DATALOADER, LR_SCHEDULER, OPTIMIZER, TRAIN_STATE
from torchtitan.components.optim import AdamW, LRSchedulersContainer, OptimizersContainer
from torchtitan.config import apply_overrides
from torchtitan.models.common.attention.gdn import GDN

from torchtitan_npu.models.qwen3_5 import Qwen35TextStateDictAdapter, checkpoint_model_config
from torchtitan_npu.models.qwen3_5.dataloader import file_digest
from torchtitan_npu.models.qwen3_5.lora import apply_qwen_dense_lora
from torchtitan_npu.models.qwen3_5.peft_adapter import QwenPEFTAdapter, is_lora_parameter
from torchtitan_npu.override.qwen3_5.gated_delta import QwenSFTGatedRMSNorm
from torchtitan_npu.override.qwen3_5.varlen_attention import AscCPVarlenInnerAttention, AscVarlenInnerAttention
from torchtitan_npu_recipes.models.qwen3_5 import (
    _BASE_KEY,
    _LEGACY_BASE_KEY,
    QwenLoRACheckpointManager,
    QwenSFTCheckpointManager,
    qwen35_9b_lora_sft,
    qwen35_27b_4k_sft,
    qwen35_27b_lora_sft,
)


def _small_config():
    config = checkpoint_model_config("debugmodel", has_vision=False, separate_gate_up=True)
    config.layers = config.layers[:4]
    config.vocab_size = 64
    config.tok_embeddings.num_embeddings = 64
    config.lm_head.out_features = 64
    return config


def _model(config):
    model = copy.deepcopy(config).build()
    model.init_states(buffer_device=torch.device("cpu"))
    return model


def _write_base(root, config, *, conditional):
    model = _model(config)
    state = Qwen35TextStateDictAdapter(config, None).to_hf(model.state_dict())
    if conditional:
        state = {
            key.replace("model.", "model.language_model.", 1) if key.startswith("model.") else key: value
            for key, value in state.items()
        }
    root.mkdir()
    shard = "model-00001-of-00001.safetensors"
    save_file(
        {key: value.detach().clone().contiguous() for key, value in state.items()},
        root / shard,
        metadata={"format": "pt"},
    )
    (root / "config.json").write_text("{}\n")
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": sum(value.numel() * value.element_size() for value in state.values())},
                "weight_map": dict.fromkeys(state, shard),
            }
        )
    )


@dataclass
class _Counter:
    step: int = 0

    def state_dict(self):
        return {"step": self.step}

    def load_state_dict(self, state):
        self.step = state["step"]


def _manager(root, base, config, model, *, initial_peft=None):
    optimizer = OptimizersContainer.Config(
        optimizers=[AdamW.Config(pattern=".*", lr=0.02, weight_decay=0.0, fused=False)],
    ).build(model_parts=[model])
    scheduler = LRSchedulersContainer.Config(warmup_steps=0).build(optimizers=optimizer, training_steps=20)
    return QwenLoRACheckpointManager.Config(
        folder=str(root),
        interval=1,
        keep_latest_k=0,
        initial_load_path=str(base),
        initial_load_in_hf=True,
        adapter_rank=2,
        adapter_alpha=4,
        initial_peft_path=initial_peft,
    ).build(
        model_parts=[model],
        optimizers=optimizer,
        lr_schedulers=scheduler,
        ema=None,
        extra_states={TRAIN_STATE: _Counter(), DATALOADER: _Counter()},
        sd_adapter=type(model).state_dict_adapter_cls(config, None),
    )


def test_native_qwen_recipes_use_standard_peft_adapter(tmp_path):
    with patch.dict(
        os.environ,
        {
            "HF_ASSETS_PATH": str(tmp_path),
            "LORA_RANK": "64",
            "LORA_ALPHA": "128",
            "QWEN_LAST_SAVE_IN_PEFT": "1",
        },
    ):
        for factory, number, parallelism in (
            (qwen35_9b_lora_sft, 256, {}),
            (qwen35_27b_lora_sft, 512, {}),
            (qwen35_9b_lora_sft, 256, {"seq_len": 32768, "cp": 8, "dp_shard": 2}),
            (qwen35_27b_lora_sft, 512, {"seq_len": 32768, "cp": 8, "dp_shard": 2}),
        ):
            config = factory(**parallelism)
            apply_overrides(config.override, config)
            expected_attention = (
                AscCPVarlenInnerAttention if config.parallelism.context_parallel_degree > 1 else AscVarlenInnerAttention
            )
            for layer in config.model.layers:
                if isinstance(layer.attention, GDN.Config):
                    assert isinstance(layer.attention.norm, QwenSFTGatedRMSNorm.Config)
                else:
                    assert isinstance(layer.attention.inner_attention, expected_attention.Config)
            assert isinstance(config.checkpointer, QwenLoRACheckpointManager.Config)
            assert config.checkpointer.last_save_in_peft
            assert not config.checkpointer.last_save_model_only
            with torch.device("meta"):
                model = config.model.build()
            assert type(model).state_dict_adapter_cls is QwenPEFTAdapter
            adapter = type(model).state_dict_adapter_cls(config.model, None)
            assert len(adapter.adapter_shapes()) == number
            trainable = {key for key, param in model.named_parameters() if param.requires_grad}
            assert trainable == set(adapter.adapter_shapes())
            metadata = adapter.peft_adapter_config()
            assert metadata["r"] == 64
            assert metadata["lora_alpha"] == 128
            assert len(metadata["target_modules"]) == number // 2
        full = qwen35_27b_4k_sft()
        assert type(full.checkpointer) is QwenSFTCheckpointManager.Config
        with torch.device("meta"):
            full_model = full.model.build()
        assert type(full_model).state_dict_adapter_cls is Qwen35TextStateDictAdapter


def test_peft_state_and_config_for_both_base_layouts(tmp_path):
    base_config = _small_config()
    config = apply_qwen_dense_lora(copy.deepcopy(base_config), rank=2, alpha=4)
    for conditional in (False, True):
        base = tmp_path / f"base-{conditional}"
        _write_base(base, base_config, conditional=conditional)
        adapter = QwenPEFTAdapter(config, None)
        adapter.prepare_hf_load(str(base))
        metadata = adapter.peft_adapter_config()
        adapter.validate_peft_config(metadata)
        prefix = "model.language_model" if conditional else "model"
        assert all(name.startswith(f"{prefix}.layers.") for name in metadata["target_modules"])
        wrong_prefix = "model" if conditional else "model.language_model"
        invalid_targets = {
            **metadata,
            "target_modules": [name.replace(prefix, wrong_prefix, 1) for name in metadata["target_modules"]],
        }
        with TestCase().assertRaisesRegex(ValueError, "HF layout"):
            adapter.validate_peft_config(invalid_targets)

        state = {key: torch.randn(shape) for key, shape in adapter.adapter_shapes().items()}
        peft = adapter.to_peft(state)
        assert all(key.startswith(f"base_model.model.{prefix}.layers.") for key in peft)
        torch.testing.assert_close(adapter.from_peft(peft), state, rtol=0, atol=0)
        default_names = {key.replace(".weight", ".default.weight"): value for key, value in peft.items()}
        torch.testing.assert_close(adapter.from_peft(default_names), state, rtol=0, atol=0)

        bad_config = {**metadata, "use_rslora": True}
        with TestCase().assertRaisesRegex(ValueError, "use_rslora"):
            adapter.validate_peft_config(bad_config)
        duplicate = next(iter(peft))
        with TestCase().assertRaisesRegex(ValueError, "Duplicate"):
            adapter.from_peft({**peft, duplicate.replace(".weight", ".default.weight"): peft[duplicate]})


@pytest.mark.parametrize("conditional", [False, True], ids=["text", "conditional"])
def test_native_dcp_resume_and_final_peft_warm_start(tmp_path, conditional):
    base_config = _small_config()
    base = tmp_path / "base"
    _write_base(base, base_config, conditional=conditional)
    transformed = apply_qwen_dense_lora(copy.deepcopy(base_config), rank=2, alpha=4)
    model = _model(transformed)
    root = tmp_path / "checkpoints"
    legacy_root = tmp_path / "legacy-checkpoints"
    mismatched_root = tmp_path / "mismatched-checkpoints"
    with closing(_manager(root, base, transformed, model)) as manager:
        assert manager.load()
        for step in (1, 2):
            for parameter in model.parameters():
                if parameter.requires_grad:
                    parameter.grad = torch.full_like(parameter, 0.01 * step)
            manager.states[OPTIMIZER].step()
            manager.states[LR_SCHEDULER].step()
            manager.states[OPTIMIZER].zero_grad()
            manager.states[TRAIN_STATE].step = step
            manager.states[DATALOADER].step = step * 3
            assert manager.save(step, last_step=step == 2)
        expected = {key: value.detach().clone() for key, value in model.state_dict().items()}
        expected_optimizer = manager.states[OPTIMIZER].state_dict()
        expected_scheduler = manager.states[LR_SCHEDULER].state_dict()
        legacy = manager._flattened_model_states_sd()
        legacy[_LEGACY_BASE_KEY] = legacy.pop(_BASE_KEY)
        dcp.save(legacy, checkpoint_id=legacy_root / "step-2")
        mismatched = manager._flattened_model_states_sd()
        mismatched["qwen_hf_source"] = {**manager.text_adapter.state_dict(), "layout": "wrong-layout"}
        dcp.save(mismatched, checkpoint_id=mismatched_root / "step-2")

    final = root / "step-2"
    assert (final / ".metadata").is_file()
    saved_keys = dcp.FileSystemReader(final).read_metadata().state_dict_metadata
    assert _BASE_KEY in saved_keys and _LEGACY_BASE_KEY not in saved_keys
    adapter_dir = final / "peft"
    peft = load_file(adapter_dir / "adapter_model.safetensors")
    receipt = json.loads((adapter_dir / "qwen_lora_export.json").read_text())
    assert receipt["source_step"] == 2
    assert receipt["model_tensors"] == len(peft)
    for filename, digest in receipt["sha256"].items():
        assert file_digest(adapter_dir / filename) == digest

    restored = _model(transformed)
    with closing(_manager(root, base, transformed, restored)) as manager:
        assert manager.load()
        torch.testing.assert_close(restored.state_dict(), expected, rtol=0, atol=0)
        torch.testing.assert_close(manager.states[OPTIMIZER].state_dict(), expected_optimizer, rtol=0, atol=0)
        assert manager.states[LR_SCHEDULER].state_dict() == expected_scheduler
        assert manager.states[TRAIN_STATE].step == 2
        assert manager.states[DATALOADER].step == 6
        # A pending manifest must block resume even if the reader disables hash checks.
        assert manager._is_resumable_checkpoint(str(final))
        (final / "_checkpoint_hash_manifest.pending").touch()
        assert not manager._is_resumable_checkpoint(str(final))

    legacy_model = _model(transformed)
    with closing(_manager(legacy_root, base, transformed, legacy_model)) as manager:
        assert manager.load()
        torch.testing.assert_close(legacy_model.state_dict(), expected, rtol=0, atol=0)
        assert manager.states[TRAIN_STATE].step == 2

    with (
        closing(_manager(mismatched_root, base, transformed, _model(transformed))) as manager,
        pytest.raises(ValueError, match="different HF weight layout"),
    ):
        manager.load()

    # Rename the physical shard without changing the weights or their logical keys.
    index_path = base / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    shard = next(iter(index["weight_map"].values()))
    renamed = "renamed-00001-of-00001.safetensors"
    (base / shard).rename(base / renamed)
    index["weight_map"] = dict.fromkeys(index["weight_map"], renamed)
    index_path.write_text(json.dumps(index))
    warm = _model(transformed)
    with closing(_manager(tmp_path / "warm", base, transformed, warm, initial_peft=str(adapter_dir))) as manager:
        assert manager.load()
        assert manager.text_adapter.state_dict()["layout"] != receipt["base_layout_sha256"]
        actual = {key: value for key, value in warm.state_dict().items() if is_lora_parameter(key)}
        torch.testing.assert_close(actual, manager.text_adapter.from_peft(peft), rtol=0, atol=0)
        assert manager.states[TRAIN_STATE].step == 0


def test_qwen_lora_rejects_async_checkpoint_publication():
    for mode in ("async", "async_with_pinned_mem"):
        with TestCase().assertRaisesRegex(ValueError, "synchronous DCP"):
            QwenLoRACheckpointManager.Config(async_mode=mode)


def test_peft_publication_is_atomic_and_cannot_overwrite(tmp_path):
    destination = tmp_path / "step-2" / "peft"
    config = {"peft_type": "LORA"}
    tensors = {"lora_a": torch.ones(2, 3)}
    finalize = QwenLoRACheckpointManager._finalize_peft_directory
    with (
        patch("torchtitan_npu_recipes.models.qwen3_5.save_file", side_effect=OSError("injected failure")),
        pytest.raises(OSError, match="injected failure"),
    ):
        finalize(destination, config, tensors, source_step=2, base_layout="abc")
    assert not destination.exists()
    finalize(destination, config, tensors, source_step=2, base_layout="abc")
    originals = {file.name: file.read_bytes() for file in destination.iterdir()}
    with TestCase().assertRaises(FileExistsError):
        finalize(destination, config, tensors, source_step=2, base_layout="abc")
    assert originals == {file.name: file.read_bytes() for file in destination.iterdir()}
