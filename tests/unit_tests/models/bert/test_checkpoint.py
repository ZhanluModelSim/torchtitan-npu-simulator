# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import builtins
import json
from contextlib import ExitStack

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordPiece

from torchtitan_npu.config import OptimizerConfig
from torchtitan_npu.models.bert import model_registry
from torchtitan_npu.models.bert.checkpoint import BertCheckpointManager
from torchtitan_npu.models.bert.optimization import BertLRSchedulerConfig, GoogleBertAdam
from torchtitan_npu.models.bert.state_dict_adapter import BertStateDictAdapter


@pytest.fixture
def build_manager(tmp_path):
    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "red", "blue"]
    (tmp_path / "vocab.txt").write_text("\n".join(tokens) + "\n", encoding="utf-8")
    with ExitStack() as stack:

        def build(folder, config, model, *, optimizers=None, lr_schedulers=None):
            manager = config.build(
                model_parts=[model],
                optimizers=optimizers,
                lr_schedulers=lr_schedulers,
                ema=None,
                extra_states={},
                sd_adapter=BertStateDictAdapter(model_registry("debugmodel"), str(tmp_path)),
                base_folder=str(folder),
            )
            stack.callback(manager.close)
            return manager

        yield build


@pytest.mark.parametrize("model_only_export", [False, True])
def test_native_checkpoint_restores_weights_without_optional_quantization(
    tmp_path, monkeypatch, build_manager, model_only_export
):
    source_model, target_model = _qa_model(), _qa_model()
    with torch.no_grad():
        source_model.qa_outputs.weight.fill_(7)
        source_model.qa_outputs.bias.fill_(7)
    original_import = builtins.__import__

    def reject_torchao_import(name, *args, **kwargs):
        if name == "torchao_npu" or name.startswith("torchao_npu."):
            raise AssertionError(f"unexpected optional import: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_torchao_import)
    source, target = tmp_path / "source", tmp_path / "target"
    writer = build_manager(
        source,
        BertCheckpointManager.Config(
            load_mode="resume", keep_latest_k=0, last_save_model_only=model_only_export, export_dtype="float32"
        ),
        source_model,
    )
    writer.save(1, last_step=True)
    # Equivalent vocabularies can be distributed as vocab.txt or tokenizer.json.
    tokens = (tmp_path / "vocab.txt").read_text(encoding="utf-8").splitlines()
    Tokenizer(WordPiece(vocab={token: i for i, token in enumerate(tokens)}, unk_token="[UNK]")).save(
        str(tmp_path / "tokenizer.json")
    )
    reader = build_manager(
        target,
        BertCheckpointManager.Config(
            load_mode="dcp", initial_load_path=str(source / "checkpoint/step-1"), initial_load_model_only=True
        ),
        target_model,
    )
    assert reader.load()
    torch.testing.assert_close(target_model.state_dict(), source_model.state_dict(), rtol=0, atol=0)


def _qa_model():
    model = model_registry("debugmodel", task="question_answering").build()
    model.init_states()
    return model


def _write_hf_checkpoint(path, model, *, include_pooler, include_head):
    path.mkdir()
    state = {}
    for name, tensor in model.state_dict().items():
        if name.startswith("bert.pooler.") and not include_pooler:
            continue
        if name.startswith("qa_outputs.") and not include_head:
            continue
        hf_name = name.replace(".self_attention.", ".self.").replace(".layer_norm.", ".LayerNorm.")
        state[hf_name] = tensor.detach().cpu().contiguous()
    save_file(state, str(path / "model.safetensors"))
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "bert",
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "intermediate_size": 64,
                "vocab_size": model.bert.embeddings.word_embeddings.num_embeddings,
                "max_position_embeddings": model.bert.max_position_embeddings,
                "type_vocab_size": model.bert.embeddings.token_type_embeddings.num_embeddings,
            }
        ),
        encoding="utf-8",
    )


def _load_hf_state(model, path, *, assets=None):
    adapter = BertStateDictAdapter(model_registry("debugmodel"), str(assets or path))
    adapter.prepare_load(model.state_dict(), str(path), load_head=None)

    with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as reader:
        hf_state = {}
        names = reader.keys()
        for name in names:
            hf_state[name] = reader.get_tensor(name)
    return adapter.from_hf(hf_state)


@pytest.mark.parametrize("weight_vocab", ["matching", "swapped", "missing"])
def test_hf_import_checks_external_wordpiece_ids(tmp_path, weight_vocab):
    source = tmp_path / "weights"
    assets = tmp_path / "tokenizer"
    assets.mkdir()
    model = _qa_model()
    _write_hf_checkpoint(source, model, include_pooler=False, include_head=True)
    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "red", "blue"]
    tokenizer = Tokenizer(WordPiece(vocab={word: i for i, word in enumerate(tokens)}, unk_token="[UNK]"))
    tokenizer.save(str(assets / "tokenizer.json"))
    if weight_vocab == "swapped":
        tokens[-2:] = ["blue", "red"]
    if weight_vocab != "missing":
        (source / "vocab.txt").write_text("\n".join(tokens) + "\n", encoding="utf-8")

    if weight_vocab == "matching":
        loaded = _load_hf_state(model, source, assets=assets)
        torch.testing.assert_close(loaded["qa_outputs.weight"], model.qa_outputs.weight)
    else:
        reason = "token-to-ID mappings differ" if weight_vocab == "swapped" else "Cannot verify BERT vocabulary"
        with pytest.raises(ValueError, match=reason):
            _load_hf_state(model, source, assets=assets)


def test_hf_pretrained_encoder_with_pooler_keeps_qa_head_random(tmp_path):
    model = _qa_model()
    expected_head = {name: value.clone() for name, value in model.qa_outputs.state_dict().items()}
    _write_hf_checkpoint(tmp_path / "pretrained", model, include_pooler=True, include_head=False)

    loaded = _load_hf_state(model, tmp_path / "pretrained")

    assert set(loaded) == set(model.state_dict())
    for name, value in expected_head.items():
        torch.testing.assert_close(loaded[f"qa_outputs.{name}"], value)


def test_hf_question_answering_checkpoint_without_pooler_loads_head(tmp_path):
    source = _qa_model()
    with torch.no_grad():
        source.qa_outputs.weight.fill_(7)
        source.qa_outputs.bias.fill_(7)
    target = _qa_model()
    _write_hf_checkpoint(tmp_path / "qa", source, include_pooler=False, include_head=True)

    loaded = _load_hf_state(target, tmp_path / "qa")

    torch.testing.assert_close(loaded["qa_outputs.weight"], source.qa_outputs.weight)
    torch.testing.assert_close(loaded["qa_outputs.bias"], source.qa_outputs.bias)
    for name in ("bert.pooler.dense.weight", "bert.pooler.dense.bias"):
        torch.testing.assert_close(loaded[name], target.state_dict()[name])


def test_hf_load_checks_manifest_before_reading_weights(tmp_path, build_manager):
    source = tmp_path / "hf"
    source.mkdir()
    config = BertCheckpointManager.Config(
        initial_load_path=str(source), initial_load_model_only=True, initial_load_in_hf=True
    )
    config.extensions.verify_hash_manifest = True
    manager = build_manager(tmp_path / "run", config, _qa_model())

    with pytest.raises(FileNotFoundError, match="Checkpoint hash manifest not found"):
        manager.load()


@pytest.mark.parametrize("load_mode", ["dcp", "resume"])
@pytest.mark.parametrize("signature", ["missing", "swapped"])
def test_native_load_checks_vocab_before_changing_weights(tmp_path, build_manager, load_mode, signature):
    source, target = tmp_path / "source", tmp_path / "target"
    checkpoint = source / "checkpoint/step-1"
    source_model, target_model = _qa_model(), _qa_model()
    if signature == "missing":
        dcp.save(source_model.state_dict(), checkpoint_id=checkpoint, no_dist=True)
        reason = "no vocabulary signature"
    else:
        writer = build_manager(
            source, BertCheckpointManager.Config(load_mode="resume", keep_latest_k=0, interval=1), source_model
        )
        writer.save(1)
        vocab = tmp_path / "vocab.txt"
        vocab.write_text(vocab.read_text(encoding="utf-8").replace("red\nblue", "blue\nred"), encoding="utf-8")
        reason = "token-to-ID mapping differs"
    if load_mode == "dcp":
        config = BertCheckpointManager.Config(
            load_mode="dcp", initial_load_path=str(checkpoint), initial_load_model_only=True
        )
    else:
        config = BertCheckpointManager.Config(load_mode="resume", resume_path=str(source))
    before = target_model.qa_outputs.weight.detach().clone()
    reader = build_manager(target, config, target_model)
    with pytest.raises(ValueError, match=reason):
        reader.load()
    torch.testing.assert_close(target_model.qa_outputs.weight, before, rtol=0, atol=0)


def test_checkpoint_manager_rejects_resume_without_checkpoint(tmp_path, build_manager):
    manager = build_manager(tmp_path, BertCheckpointManager.Config(load_mode="resume"), _qa_model())
    with pytest.raises(FileNotFoundError, match="No training checkpoint"):
        manager.load()


def test_external_resume_restores_forward_settings_lr_and_prefers_local_progress(tmp_path, build_manager):
    source, target = tmp_path / "source", tmp_path / "target"
    config = OptimizerConfig(optimizers=[GoogleBertAdam.Config(pattern=r".*", lr=0.1)])

    def run(folder, steps, *, resume_path=None):
        model = _qa_model()
        optim = config.build(model_parts=[model])
        schedule = BertLRSchedulerConfig(warmup_steps=0, min_lr_factor=0).build(optimizers=optim, training_steps=steps)
        manager = build_manager(
            folder,
            BertCheckpointManager.Config(
                load_mode="resume", resume_path=resume_path, interval=1, keep_latest_k=0, last_save_model_only=False
            ),
            model,
            optimizers=optim,
            lr_schedulers=schedule,
        )
        return model, optim, schedule, manager

    first, optim, schedule, writer = run(source, 1)
    first.bert.embeddings.dropout_prob = 0.2
    first.bert.embeddings.layer_norm.eps = 1e-5
    for layer in first.bert.encoder.layer:
        layer.intermediate.gelu_approximate = "tanh"
        layer.attention.self_attention.dropout_prob = 0.3
        for output in (layer.attention.output, layer.output):
            output.dropout_prob = 0.2
            output.layer_norm.eps = 1e-5
    first.qa_outputs.weight.grad = torch.ones_like(first.qa_outputs.weight)
    optim.step()
    schedule.step()
    assert optim.optimizers[0].param_groups[0]["lr"] == 0
    writer.save(1)

    restored, optim, schedule, manager = run(target, 2, resume_path=str(source))
    restored.bert.encoder.layer[0].intermediate.gelu_approximate = "none"
    assert manager.load()
    assert optim.optimizers[0].param_groups[0]["lr"] == schedule.get_host_lrs_per_scheduler()[0][0] == 0.05
    for layer in restored.bert.encoder.layer:
        assert layer.intermediate.gelu_approximate == "tanh"
        assert layer.attention.self_attention.dropout_prob == 0.3
        for output in (layer.attention.output, layer.output):
            assert output.dropout_prob == 0.2 and output.layer_norm.eps == 1e-5
    assert restored.bert.embeddings.dropout_prob == 0.2 and restored.bert.embeddings.layer_norm.eps == 1e-5
    restored.qa_outputs.weight.grad = torch.ones_like(restored.qa_outputs.weight)
    optim.step()
    assert not torch.equal(restored.qa_outputs.weight, first.qa_outputs.weight)
    schedule.step()
    manager.save(2)

    retry, _, _, reader = run(target, 2, resume_path=str(source))
    assert reader.load()
    torch.testing.assert_close(retry.qa_outputs.weight, restored.qa_outputs.weight, rtol=0, atol=0)


def test_local_resume_after_separate_initial_hf_weights_move(tmp_path, build_manager):
    source, output = tmp_path / "encoder-hf", tmp_path / "train"
    model = _qa_model()
    initial_head = model.qa_outputs.weight.detach().clone()
    _write_hf_checkpoint(source, model, include_pooler=True, include_head=False)
    (source / "vocab.txt").write_bytes((tmp_path / "vocab.txt").read_bytes())
    hf_path = source / "config.json"
    hf = json.loads(hf_path.read_text(encoding="utf-8"))
    hf.update(initializer_range=0.04, hidden_dropout_prob=0.25, layer_norm_eps=1e-5, hidden_act="gelu_new")
    hf_path.write_text(json.dumps(hf), encoding="utf-8")
    config = BertCheckpointManager.Config(
        load_mode="hf",
        initial_load_path=str(source),
        initial_load_model_only=True,
        initial_load_in_hf=True,
        keep_latest_k=0,
        last_save_model_only=False,
    )
    manager = build_manager(output, config, model)
    assert manager.load()
    torch.testing.assert_close(model.qa_outputs.weight, initial_head * 2, rtol=0, atol=0)
    assert model.bert.embeddings.dropout_prob == 0.25
    assert model.bert.embeddings.layer_norm.eps == 1e-5
    assert model.bert.encoder.layer[0].intermediate.gelu_approximate == "tanh"
    manager.save(1, last_step=True)
    source.rename(tmp_path / "archived-hf")

    resumed = _qa_model()
    assert build_manager(output, config, resumed).load()
    torch.testing.assert_close(resumed.state_dict(), model.state_dict(), rtol=0, atol=0)
    assert resumed.bert.embeddings.dropout_prob == 0.25
    assert resumed.bert.encoder.layer[0].intermediate.gelu_approximate == "tanh"
    with pytest.raises(ValueError, match="initial_load_path is invalid"):
        build_manager(tmp_path / "fresh", config, _qa_model()).load()
