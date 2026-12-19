# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise the Qwen checkpoint adapter with real weights and HF storage."""

import json
from dataclasses import replace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

from torchtitan_npu.models.qwen3_5 import model_registry

pytestmark = pytest.mark.cpu

_EMBED = "model.language_model.embed_tokens.weight"
_HEAD = "lm_head.weight"
_VISION_PATCH = "model.visual.patch_embed.proj.weight"
_VISION_POSITIONS = "model.visual.pos_embed.weight"
_MTP_PROJECTION = "mtp.fc.weight"
_MTP_NORM = "mtp.layers.0.input_layernorm.weight"


def _numbers(shape, start):
    return ((torch.arange(torch.Size(shape).numel()) % 97 + start).float() / 32).reshape(shape)


@pytest.fixture(scope="module")
def debug_checkpoint():
    spec = model_registry("debugmodel", attn_backend="varlen")
    # Retain both attention families and the real vision encoder with a
    # small vocabulary, so this test can materialize all weights on CPU.
    config = replace(
        spec.model,
        vocab_size=37,
        tok_embeddings=replace(spec.model.tok_embeddings, num_embeddings=37),
        lm_head=replace(spec.model.lm_head, out_features=37),
        layers=spec.model.layers[:4],
    )
    model = config.build()
    with torch.no_grad():
        for index, parameter in enumerate(model.parameters()):
            parameter.copy_(_numbers(parameter.shape, index + 1))
    weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
    return spec.state_dict_adapter, config, weights


def _assert_weights(actual, expected):
    assert set(actual) == set(expected)
    for key, value in expected.items():
        torch.testing.assert_close(actual[key], value, atol=0, rtol=0, msg=key)


def _text_weights(weights):
    return {key: value for key, value in weights.items() if not key.startswith("vision_encoder.")}


def _shard_checkpoint(root, tensor_groups, *, indexed):
    root.mkdir(parents=True, exist_ok=True)
    if not indexed:
        single = {}
        for weights in tensor_groups:
            single.update(weights)
        save_file(single, root / "model.safetensors")
        return

    weight_map = {}
    for shard, tensors in enumerate(tensor_groups, start=1):
        filename = f"model-{shard:05d}-of-{len(tensor_groups):05d}.safetensors"
        save_file(tensors, root / filename)
        weight_map.update(dict.fromkeys(tensors, filename))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def _initial_tensors(config, weights):
    vision = config.vision_encoder
    patch_shape = (
        weights["vision_encoder.patch_embed.weight"].shape[0],
        vision.in_channels,
        vision.temporal_patch_size,
        vision.patch_size,
        vision.patch_size,
    )
    return {
        _VISION_PATCH: _numbers(patch_shape, -71),
        _VISION_POSITIONS: _numbers(weights["vision_encoder.pos_embed"].shape, -53),
        _MTP_PROJECTION: _numbers((7, 11), -37).bfloat16(),
        _MTP_NORM: _numbers((11,), -17),
    }


@pytest.mark.parametrize("part", ["in_proj", "conv"])
def test_gdn_exports_fused_tensors_in_checkpoint_order(debug_checkpoint, part):
    adapter_cls, config, original = debug_checkpoint
    adapter = adapter_cls(config, None)
    weights = _text_weights(original)
    hf_name = "in_proj_qkv" if part == "in_proj" else "conv1d"
    key = f"model.language_model.layers.0.linear_attn.{hf_name}.weight"

    converted = adapter.to_hf(weights)

    q, k, v = (weights[f"layers.0.attn.{part}_{piece}.weight"] for piece in "qkv")
    assert not torch.equal(q, k)
    assert v.shape[0] != q.shape[0]
    torch.testing.assert_close(converted[key], torch.cat((q, k, v)), atol=0, rtol=0)
    torch.testing.assert_close(converted[_HEAD], weights[_HEAD], atol=0, rtol=0)


@pytest.mark.parametrize("part", ["in_proj", "conv"])
def test_checkpoint_fused_gdn_imports_qkv_slices_with_unequal_widths(debug_checkpoint, part):
    adapter_cls, config, reference = debug_checkpoint
    adapter = adapter_cls(config, None)
    prefix = f"layers.0.attn.{part}"
    keys = [f"{prefix}_{piece}.weight" for piece in "qkv"]
    q, k, v = [_numbers(reference[key].shape, offset) for key, offset in zip(keys, (-151, -17, 112), strict=True)]
    name = "in_proj_qkv" if part == "in_proj" else "conv1d"
    hf_key = f"model.language_model.layers.0.linear_attn.{name}.weight"
    source = {_EMBED: reference["tok_embeddings.weight"], hf_key: torch.cat((q, k, v), dim=0)}

    restored = adapter.from_hf(source)

    for key, expected in zip(keys, (q, k, v), strict=True):
        torch.testing.assert_close(restored[key], expected, atol=0, rtol=0)
    assert q.shape[0] == k.shape[0] != v.shape[0]
    assert restored[keys[0]].untyped_storage().data_ptr() == source[hf_key].untyped_storage().data_ptr()


def test_full_debug_checkpoint_round_trip_keeps_trained_values(debug_checkpoint, tmp_path):
    adapter_cls, config, original = debug_checkpoint
    adapter = adapter_cls(config, None)
    path = tmp_path / "export.safetensors"

    exported = adapter.to_hf(original)
    save_file({key: value.contiguous() for key, value in exported.items()}, path)
    reloaded = load_file(path)
    restored = adapter.from_hf(reloaded)

    _assert_weights(restored, original)
    vision = config.vision_encoder
    patch = original["vision_encoder.patch_embed.weight"]
    expected_shape = (
        patch.shape[0],
        vision.in_channels,
        vision.temporal_patch_size,
        vision.patch_size,
        vision.patch_size,
    )
    assert reloaded[_VISION_PATCH].shape == expected_shape
    torch.testing.assert_close(reloaded[_VISION_PATCH].flatten(1), patch, atol=0, rtol=0)
    for suffix in ("weight", "bias"):
        vision_qkv = reloaded[f"model.visual.blocks.0.attn.qkv.{suffix}"]
        expected = torch.cat([original[f"vision_encoder.layers.0.attn.w{name}.{suffix}"] for name in "qkv"])
        torch.testing.assert_close(vision_qkv, expected, atol=0, rtol=0)


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("use_reader_path", [False, True])
def test_text_export_restores_visual_and_mtp_from_initial_safetensors(
    debug_checkpoint, tmp_path, indexed, use_reader_path
):
    adapter_cls, config, original = debug_checkpoint
    text = _text_weights(original)
    source = _initial_tensors(config, original)
    groups = [
        {_VISION_PATCH: source[_VISION_PATCH], _MTP_NORM: source[_MTP_NORM]},
        {_VISION_POSITIONS: source[_VISION_POSITIONS], _MTP_PROJECTION: source[_MTP_PROJECTION]},
        {
            _EMBED: _numbers(text["tok_embeddings.weight"].shape, -191),
            _HEAD: _numbers(text[_HEAD].shape, -203),
            "unused.weight": _numbers((5, 3), -263),
        },
    ]
    weights_path = tmp_path / "hf-weights"
    _shard_checkpoint(weights_path, groups, indexed=indexed)

    if use_reader_path:
        # The tokenizer assets can reference another checkpoint; the initial
        # load path is the source of the frozen tensors after training.
        other = {key: value + 1 for key, value in source.items()}
        assets_path = tmp_path / "assets"
        _shard_checkpoint(assets_path, [other], indexed=indexed)
        adapter = adapter_cls(config, str(assets_path))
        reader = adapter.get_hf_storage_reader(str(weights_path))
        assert set(reader.read_metadata().state_dict_metadata) == set().union(*groups)
    else:
        adapter = adapter_cls(config, str(weights_path))

    exported = adapter.to_hf(text)

    restored_extras = {key: value for key, value in exported.items() if key.startswith(("model.visual.", "mtp."))}
    _assert_weights(restored_extras, source)
    assert "unused.weight" not in exported
    torch.testing.assert_close(exported[_EMBED], text["tok_embeddings.weight"], atol=0, rtol=0)
    torch.testing.assert_close(exported[_HEAD], text[_HEAD], atol=0, rtol=0)

    # The saved HF artifact includes the untouched tensors for consumers that
    # need them. A text-only DCP template must load only trained text weights.
    restored = adapter.from_hf(dict(exported))
    _assert_weights(restored, text)


@pytest.mark.parametrize("indexed", [False, True])
def test_full_export_retains_current_vision_and_restores_only_untrained_mtp(debug_checkpoint, tmp_path, indexed):
    adapter_cls, config, original = debug_checkpoint
    source = _initial_tensors(config, original)
    _shard_checkpoint(tmp_path, [source], indexed=indexed)
    adapter = adapter_cls(config, str(tmp_path))
    text = _text_weights(original)

    text_export = adapter.to_hf(text)
    _assert_weights(adapter.from_hf(dict(text_export)), text)
    full_export = adapter.to_hf(original)

    # A previous text-only conversion must not leave the same adapter
    # filtering vision from the next full-model checkpoint.
    restored = adapter.from_hf(dict(full_export))
    _assert_weights(restored, original)
    torch.testing.assert_close(full_export[_MTP_PROJECTION], source[_MTP_PROJECTION], atol=0, rtol=0)
    torch.testing.assert_close(full_export[_MTP_NORM], source[_MTP_NORM], atol=0, rtol=0)
    patch = original["vision_encoder.patch_embed.weight"]
    torch.testing.assert_close(full_export[_VISION_PATCH].flatten(1), patch, atol=0, rtol=0)
    assert not torch.equal(full_export[_VISION_PATCH], source[_VISION_PATCH])


def test_text_export_keeps_current_weights_when_initial_vision_is_absent(debug_checkpoint, tmp_path, caplog):
    adapter_cls, config, original = debug_checkpoint
    text = _text_weights(original)
    mtp = {_MTP_PROJECTION: _numbers((7, 11), 8)}
    _shard_checkpoint(tmp_path, [mtp], indexed=True)
    adapter = adapter_cls(config, str(tmp_path))

    exported = adapter.to_hf(text)

    assert "without the expected vision weights" in caplog.text
    assert not any(key.startswith("model.visual.") for key in exported)
    torch.testing.assert_close(exported[_MTP_PROJECTION], mtp[_MTP_PROJECTION], atol=0, rtol=0)
    _assert_weights(adapter.from_hf(dict(exported)), text)


def test_missing_initial_checkpoint_is_only_fatal_after_reader_selection(debug_checkpoint, tmp_path, caplog):
    adapter_cls, config, original = debug_checkpoint
    text = _text_weights(original)
    adapter = adapter_cls(config, str(tmp_path))

    before_reader = adapter.to_hf(text)

    assert "Cannot restore untrained vision/MTP weights" in caplog.text
    _assert_weights(adapter.from_hf(dict(before_reader)), text)
    adapter.get_hf_storage_reader(str(tmp_path))

    with pytest.raises(ValueError, match="has no vision weights"):
        adapter.to_hf(text)


@pytest.mark.parametrize("index_text", ["{", "{}", '{"weight_map": ["shard"]}'])
def test_invalid_checkpoint_index_reports_the_source_file(debug_checkpoint, tmp_path, index_text):
    adapter_cls, config, original = debug_checkpoint
    text = _text_weights(original)
    adapter = adapter_cls(config, None)
    adapter.get_hf_storage_reader(str(tmp_path))
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(index_text)

    with pytest.raises(ValueError, match="Invalid initial HF weight index") as caught:
        adapter.to_hf(text)

    assert str(index) in str(caught.value)
    assert "vision_encoder.patch_embed.weight" not in text
    torch.testing.assert_close(text[_HEAD], original[_HEAD], atol=0, rtol=0)


@pytest.mark.parametrize("explicit_head", [False, True])
def test_hf_reading_distinguishes_saved_head_from_tied_embeddings(debug_checkpoint, explicit_head):
    adapter_cls, config, _ = debug_checkpoint
    embedding = _numbers((5, 3), 0)
    head = _numbers((5, 3), 17)
    source = {_EMBED: embedding}
    if explicit_head:
        source[_HEAD] = head

    restored = adapter_cls(config, None).from_hf(source)

    torch.testing.assert_close(restored["tok_embeddings.weight"], embedding, atol=0, rtol=0)
    torch.testing.assert_close(restored[_HEAD], head if explicit_head else embedding, atol=0, rtol=0)


@pytest.mark.parametrize("tied", [False, True])
def test_hf_export_changes_head_mapping_only_for_tied_weights(debug_checkpoint, tmp_path, tied):
    adapter_cls, config, original = debug_checkpoint
    config = replace(config, enable_weight_tying=tied)
    text = {_HEAD: original[_HEAD], "tok_embeddings.weight": original["tok_embeddings.weight"]}
    _shard_checkpoint(tmp_path, [{_EMBED: text["tok_embeddings.weight"], _HEAD: text[_HEAD]}], indexed=True)
    adapter = adapter_cls(config, str(tmp_path))

    exported = adapter.to_hf(text)

    assert (_HEAD not in exported) is tied
    assert (_HEAD not in adapter.fqn_to_index_mapping) is tied
    restored = adapter.from_hf(dict(exported))
    expected_head = text["tok_embeddings.weight"] if tied else text[_HEAD]
    _assert_weights(restored, {"tok_embeddings.weight": text["tok_embeddings.weight"], _HEAD: expected_head})


def _trained_text(original):
    params = _text_weights(original)
    # Model training changes text tensors while the original HF checkpoint
    # supplies vision and MTP. Distinct values catch selecting the wrong copy.
    return {name: value + 37 / 32 for name, value in params.items()}


def test_dcp_hf_final_checkpoint_saves_and_reloads_the_complete_tensor_set(debug_checkpoint, tmp_path):
    adapter_cls, config, original = debug_checkpoint
    text = _text_weights(original)
    trained = _trained_text(original)
    original_text = adapter_cls(config, None).to_hf(text)
    untouched = _initial_tensors(config, original)
    initial = tmp_path / "initial"
    destination = tmp_path / "export"
    _shard_checkpoint(
        initial,
        [
            original_text,
            {_VISION_PATCH: untouched[_VISION_PATCH], _VISION_POSITIONS: untouched[_VISION_POSITIONS]},
            {_MTP_PROJECTION: untouched[_MTP_PROJECTION], _MTP_NORM: untouched[_MTP_NORM]},
        ],
        indexed=True,
    )
    adapter = adapter_cls(config, str(initial))
    source_reader = adapter.get_hf_storage_reader(str(initial))
    assert set(source_reader.read_metadata().state_dict_metadata) == original_text.keys() | untouched.keys()
    checkpoint = adapter.to_hf(trained)
    writer = dcp.HuggingFaceStorageWriter(
        path=str(destination),
        save_distributed=True,
        fqn_to_index_mapping=adapter.fqn_to_index_mapping,
        enable_consolidation=True,
        thread_count_consolidation=1,
    )

    dcp.save(checkpoint, storage_writer=writer)

    index = json.loads((destination / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(index) == original_text.keys() | untouched.keys()
    assert index[_VISION_PATCH] == index[_VISION_POSITIONS]
    assert index[_MTP_PROJECTION] == index[_MTP_NORM]
    assert len({index[_EMBED], index[_VISION_PATCH], index[_MTP_PROJECTION]}) == 3
    assert all((destination / shard).is_file() for shard in index.values())

    # Build the load destinations from the expected independent tensor sets,
    # then load them through the same storage reader used with HF weights.
    trained_text = adapter_cls(config, None).to_hf(trained)
    expected = trained_text | untouched
    loaded = {key: torch.empty_like(value) for key, value in expected.items()}
    destination_reader = adapter.get_hf_storage_reader(str(destination))
    dcp.load(loaded, storage_reader=destination_reader)
    _assert_weights(loaded, expected)

    resumed = adapter.from_hf(dict(loaded))
    _assert_weights(resumed, trained)
    torch.testing.assert_close(resumed[_HEAD], trained[_HEAD], atol=0, rtol=0)
    assert not torch.equal(resumed[_HEAD], original[_HEAD])


def test_missing_safetensors_member_is_reported_and_a_repaired_shard_can_be_read(debug_checkpoint, tmp_path):
    adapter_cls, config, original = debug_checkpoint
    text = _text_weights(original)
    source = _initial_tensors(config, original)
    missing = {_VISION_PATCH: source[_VISION_PATCH], _MTP_NORM: source[_MTP_NORM]}
    present = {_VISION_POSITIONS: source[_VISION_POSITIONS], _MTP_PROJECTION: source[_MTP_PROJECTION]}
    _shard_checkpoint(tmp_path, [missing, present], indexed=True)
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())["weight_map"]
    filename = tmp_path / index[_VISION_PATCH]
    save_file({_MTP_NORM: missing[_MTP_NORM]}, filename)
    adapter = adapter_cls(config, str(tmp_path))

    with pytest.raises(SafetensorError, match=r"model.visual.patch_embed.proj.weight"):
        adapter.to_hf(text)

    save_file(missing, filename)
    restored_export = adapter.to_hf(text)
    _assert_weights({key: restored_export[key] for key in source}, source)
    _assert_weights(adapter.from_hf(dict(restored_export)), text)


def test_qwen_export_skips_restoring_vision_for_a_text_only_model_config(debug_checkpoint, tmp_path):
    adapter_cls, config, original = debug_checkpoint
    source = _initial_tensors(config, original)
    config = replace(config, vision_encoder=None)
    text = _text_weights(original)
    _shard_checkpoint(tmp_path, [source], indexed=False)
    adapter = adapter_cls(config, str(tmp_path))

    exported = adapter.to_hf(text)

    assert _VISION_PATCH not in exported and _VISION_POSITIONS not in exported
    assert _MTP_PROJECTION in exported and _MTP_NORM in exported
    mlp_key = "model.language_model.layers.0.mlp.down_proj.weight"
    torch.testing.assert_close(exported[mlp_key], text["layers.0.feed_forward.w2.weight"], atol=0, rtol=0)
    _assert_weights(adapter.from_hf(dict(exported)), text)
