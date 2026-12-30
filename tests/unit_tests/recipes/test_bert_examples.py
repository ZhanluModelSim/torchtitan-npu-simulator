# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import json
from pathlib import Path

import pytest
from torchtitan.config.loader import ConfigLoader

import torchtitan_npu  # noqa: F401  # Register the production recipe converter.

pytestmark = pytest.mark.cpu


def _write_squad(path: Path):
    path.write_text(
        json.dumps(
            {
                "version": "1.1",
                "data": [
                    {
                        "paragraphs": [
                            {
                                "context": "alpha beta",
                                "qas": [
                                    {
                                        "id": "q1",
                                        "question": "what",
                                        "answers": [{"text": "beta", "answer_start": 6}],
                                    }
                                ],
                            }
                        ]
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture
def bert_assets(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(
        json.dumps(
            dict(
                model_type="bert",
                hidden_size=768,
                num_hidden_layers=12,
                num_attention_heads=12,
                intermediate_size=3072,
                vocab_size=12,
                max_position_embeddings=128,
                type_vocab_size=2,
            )
        )
    )
    squad = tmp_path / "squad.json"
    _write_squad(squad)
    monkeypatch.setenv("HF_ASSETS_PATH", str(tmp_path))
    monkeypatch.setenv("DATASET_PATH", str(squad))
    monkeypatch.setenv("BERT_VALIDATION_PATH", str(squad))
    monkeypatch.setenv("BERT_SEQ_LEN", "16")
    for key in (
        "BERT_EAGER",
        "BERT_VALIDATION_ENABLED",
        "BERT_LOAD_MODE",
        "BERT_INITIAL_LOAD_PATH",
        "BERT_RESUME_PATH",
        "BERT_OUTPUT_DIR",
        "BERT_KEEP_LATEST_K",
        "BERT_QUANTIZED_TRAINING",
        "BERT_QUANTIZATION_RECIPE",
        "BERT_DETERMINISTIC",
    ):
        monkeypatch.delenv(key, raising=False)
    return tmp_path


def _load(factory="bert_base_squad_v1"):
    return ConfigLoader().load(["--module", "torchtitan_npu_recipes.models.bert", "--config", factory])


def test_precision_runs_select_independent_checkpoint_folders(bert_assets, monkeypatch):
    bf16 = _load()
    monkeypatch.setenv("BERT_QUANTIZED_TRAINING", "1")
    monkeypatch.setenv("BERT_QUANTIZATION_RECIPE", "W8A8_INT")
    w8a8 = _load()
    assert not bf16.extension.quantization.enable_quantized_training
    assert w8a8.extension.quantization.enable_quantized_training
    assert bf16.checkpointer.load_mode == "hf"
    assert w8a8.checkpointer.load_mode == "hf"
    assert bf16.checkpointer.keep_latest_k == 2
    assert w8a8.checkpointer.keep_latest_k == 2
    assert Path(bf16.dump_folder) / bf16.checkpointer.folder != Path(w8a8.dump_folder) / w8a8.checkpointer.folder


@pytest.mark.parametrize(
    ("mode", "source", "expected_format", "expected_path"),
    [
        (None, None, True, "."),
        ("hf", None, True, "."),
        ("hf", "other-hf", True, "other-hf"),
        ("dcp", "step-3", False, "step-3"),
        ("resume", None, False, None),
    ],
)
def test_squad_load_mode(bert_assets, monkeypatch, mode, source, expected_format, expected_path):
    monkeypatch.setenv("BERT_OUTPUT_DIR", str(bert_assets / "run"))
    if mode:
        monkeypatch.setenv("BERT_LOAD_MODE", mode)
    if source:
        monkeypatch.setenv("BERT_INITIAL_LOAD_PATH", str(bert_assets / source))
    config = _load()

    expected_mode = mode or "hf"
    assert config.dump_folder == str(bert_assets / "run")
    assert config.checkpointer.load_mode == expected_mode
    assert config.checkpointer.initial_load_in_hf is expected_format
    assert config.checkpointer.initial_load_model_only is (expected_path is not None)
    assert config.checkpointer.initial_load_path == (str(bert_assets / expected_path) if expected_path else None)


@pytest.mark.parametrize(
    ("mode", "settings", "message"),
    [
        ("auto", {}, "Unknown BERT_LOAD_MODE"),
        ("fresh", {}, "Unknown BERT_LOAD_MODE"),
        ("dcp", {}, "BERT_LOAD_MODE=dcp"),
        ("resume", {"BERT_INITIAL_LOAD_PATH": "/other"}, "BERT_INITIAL_LOAD_PATH"),
    ],
)
def test_squad_load_mode_rejects_conflicting_sources(bert_assets, monkeypatch, mode, settings, message):
    monkeypatch.setenv("BERT_LOAD_MODE", mode)
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match=message):
        _load()


def test_resume_path_selects_source_directory(bert_assets, monkeypatch):
    monkeypatch.setenv("BERT_LOAD_MODE", "resume")
    monkeypatch.setenv("BERT_RESUME_PATH", str(bert_assets / "previous_run"))
    monkeypatch.setenv("BERT_OUTPUT_DIR", str(bert_assets / "current_run"))

    config = _load()

    assert config.checkpointer.resume_path == str(bert_assets / "previous_run")
    assert config.dump_folder == str(bert_assets / "current_run")


def test_squad_recipe_builds_question_answering_head(bert_assets, monkeypatch):
    monkeypatch.setenv("BERT_SEQ_LEN", "16")
    config = _load()
    assert config.model.qa_outputs.out_features == 2
    assert config.activation_remat is None
    assert config.training.steps == 10_000
    assert config.validator.freq == config.training.steps
    assert config.checkpointer.interval == 1000
    assert config.checkpointer.keep_latest_k == 2
    assert config.dataloader.max_query_length == 64
    assert config.validator.dataloader.include_metadata


@pytest.mark.parametrize(("value", "expected"), [(None, False), ("0", False), ("1", True)])
def test_squad_recipe_determinism(bert_assets, monkeypatch, value, expected):
    monkeypatch.setenv("BERT_SEED", "123")
    if value is not None:
        monkeypatch.setenv("BERT_DETERMINISTIC", value)
    config = _load()
    assert config.debug.deterministic is expected
    assert config.debug.seed == config.dataloader.seed == 123


def test_squad_recipe_rejects_invalid_determinism_flag(bert_assets, monkeypatch):
    monkeypatch.setenv("BERT_DETERMINISTIC", "true")
    with pytest.raises(ValueError, match="BERT_DETERMINISTIC must be 0 or 1"):
        _load()


def test_squad_recipe_can_enable_activation_rematerialization(bert_assets, monkeypatch):
    monkeypatch.setenv("BERT_ACTIVATION_REMAT", "1")
    config = _load()
    assert config.activation_remat is not None


def test_bert_checkpoint_retention_is_configurable(bert_assets, monkeypatch):
    monkeypatch.setenv("BERT_KEEP_LATEST_K", "4")
    config = _load()
    assert config.checkpointer.keep_latest_k == 4


def test_training_with_optional_validation_path(bert_assets, monkeypatch):
    monkeypatch.delenv("BERT_VALIDATION_PATH")
    assert _load().validator is None

    monkeypatch.setenv("BERT_VALIDATION_ENABLED", "1")
    with pytest.raises(ValueError, match="BERT_VALIDATION_PATH"):
        _load()


@pytest.mark.parametrize(("mode", "regions"), [(None, []), ("1", []), ("0", ["bert_encoder_layer"])])
def test_bert_eager_default_and_compile_opt_in(bert_assets, monkeypatch, mode, regions):
    if mode is not None:
        monkeypatch.setenv("BERT_EAGER", mode)
    assert _load().model.local_compile_regions == regions
