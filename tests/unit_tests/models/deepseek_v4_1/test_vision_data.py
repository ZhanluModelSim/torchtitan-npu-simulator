# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Regression coverage for DeepSeek-V4.1 vision data and special-token embedding."""

import json
import math
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import datasets
import pytest
import torch
from datasets import Dataset
from PIL import Image
from torch._dynamo.testing import CompileCounter
from torchtitan.components.data.types import DatasetBuildContext

import torchtitan_npu.models.deepseek_v4_1.vision.data as vision_data
from torchtitan_npu.models.common.alignment import compression_alignment
from torchtitan_npu.models.deepseek_v4_1 import DEEPSEEK_V4_1_SPECIAL_TOKENS
from torchtitan_npu.models.deepseek_v4_1.flavors import build_model_config
from torchtitan_npu.models.deepseek_v4_1.indexer import _selection_mask
from torchtitan_npu.models.deepseek_v4_1.model import DeepSeekV41MultimodalModel
from torchtitan_npu.models.deepseek_v4_1.vision.data import (
    DeepSeekMultiModalTokenizer,
    _align_mm_sample,
    _process_mm_sample_deepseek,
    vision_dataloader_config,
)
from torchtitan_npu_recipes.tests.models.deepseek_v4_1 import (
    _vision_dataloader_config,
    deepseek_v4_1_debugmodel_multimodal,
)

ASSETS = Path(__file__).resolve().parents[3] / "assets"

pytestmark = pytest.mark.cpu


def _tokenizer():
    return DeepSeekMultiModalTokenizer.Config(**DEEPSEEK_V4_1_SPECIAL_TOKENS).build(
        tokenizer_path=str(ASSETS / "deepseek_v3")
    )


def test_tokenizer_adds_missing_v41_special_tokens_for_repo_asset():
    tokenizer = _tokenizer()
    assert tokenizer.image_token == DEEPSEEK_V4_1_SPECIAL_TOKENS["image_token"]
    assert tokenizer.video_token == DEEPSEEK_V4_1_SPECIAL_TOKENS["video_token"]
    assert tokenizer.vision_start_token == DEEPSEEK_V4_1_SPECIAL_TOKENS["vision_start_token"]
    assert tokenizer.vision_end_token == DEEPSEEK_V4_1_SPECIAL_TOKENS["vision_end_token"]
    assert tokenizer.image_newline_token == DEEPSEEK_V4_1_SPECIAL_TOKENS["image_newline_token"]
    ids = [
        tokenizer.image_id,
        tokenizer.video_id,
        tokenizer.vision_start_id,
        tokenizer.vision_end_id,
        tokenizer.image_newline_id,
        tokenizer.pad_id,
    ]
    assert len(set(ids)) == len(ids)


def test_align_mm_sample_pads_tail_without_touching_input():
    sample = {
        "input_ids": torch.tensor([1, 2, 3]),
        "labels": torch.tensor([2, 3, 4]),
        "positions": torch.arange(3),
    }
    aligned = _align_mm_sample(sample, multiple=2, pad_id=0)
    assert aligned is not None
    assert sample["input_ids"].tolist() == [1, 2, 3]
    assert aligned["input_ids"].tolist() == [1, 2, 3, 0]
    assert aligned["labels"].tolist() == [2, 3, 4, -100]
    assert aligned["positions"].tolist() == [0, 1, 2, 3]
    assert aligned["padding_mask"].tolist() == [False, False, False, True]


def test_caption_processing_starts_with_bos_and_supervises_eos():
    tokenizer = _tokenizer()
    processed = _process_mm_sample_deepseek(texts=["hello"], images=[None], tokenizer=tokenizer)
    assert processed is not None
    assert processed["input_ids"][0].item() == tokenizer.bos_id
    assert processed["labels"][-1].item() == tokenizer.eos_id


@pytest.mark.parametrize("budget", [8, 16], ids=["one-context", "two-contexts"])
def test_caption_attention_reuses_graph_at_context_limit(single_rank_spmd, budget):
    recipe = deepseek_v4_1_debugmodel_multimodal(hf_assets_path=str(ASSETS / "deepseek_v3"))
    loader = recipe.dataloader
    loader.max_num_documents = 1
    context = DatasetBuildContext(
        tokenizer=_tokenizer(),
        max_context_length=8,
        num_tokens_per_microbatch=budget,
        max_num_documents=loader.max_num_documents,
        read_options=loader.read_options,
    )
    collate = loader.collator.build(context=context)
    with torch.device("meta"):
        model = recipe.model.build()
    attention = recipe.model.layers[2].attention.inner_attention
    core = attention.build().eval()
    generator = torch.Generator().manual_seed(41)
    q = torch.randn(budget, 2, 8, generator=generator)
    keys = torch.randn(budget, 8, generator=generator)
    pool = torch.randn(budget // 2, 8, generator=generator)
    sink = torch.randn(2, generator=generator)
    counter = CompileCounter()
    compiled = torch.compile(core, backend=counter, fullgraph=True, dynamic=False)
    try:
        for length in (6, 8, 6):
            tokens = torch.arange(length)
            batch = collate([{"input_ids": tokens, "labels": tokens, "positions": tokens}])
            _, _, kwargs, _ = model.preprocess_inputs(
                batch.as_input_dict(),
                parallelism_context=single_rank_spmd,
                parallelism=recipe.parallelism,
                max_num_documents=loader.max_num_documents,
                max_context_length=context.max_context_length,
                global_routing_token_counts=batch.routing_token_counts,
            )
            frame = kwargs["attention_metadata"][attention.attention_metadata_key]
            expected = [length, 8 - length] if budget == 8 else [length, 8, 8 - length]
            assert frame.q.seqused.tolist() == expected
            assert frame.cmp_k.seqused.tolist() == [n // 2 for n in expected]
            _, newest, valid, origin = _selection_mask(
                frame.cu_seq_q, frame.cu_seq_k, num_tokens=budget, num_cmp=len(pool), compress_ratio=2
            )
            indices = (newest - origin).masked_fill(~valid, -1)
            actual = compiled(q, keys, sink, frame, cmp_k=pool, topk_indices=indices)
            torch.testing.assert_close(actual, core(q, keys, sink, frame, cmp_k=pool, topk_indices=indices))
        assert counter.frame_count == 1
    finally:
        torch._dynamo.reset()


def test_caption_loader_limits_documents_per_packed_row_without_dropping_samples():
    tokenizer = _tokenizer()
    model = build_model_config("deepseek_v4_1_debugmodel")
    attention = model.layers[2].attention.inner_attention

    def check_rows(bins, limit):
        # Leave room for more than two documents so the cap, not the token budget, binds.
        loader = _vision_dataloader_config(
            dataset_path=str(ASSETS / "cc12m_test"),
            num_packing_bins=bins,
            per_doc_alignment=compression_alignment(model.compress_ratios),
            max_num_documents=limit,
            shuffle=False,
            repeat=False,
        ).build(
            tokenizer=tokenizer,
            dp_rank=0,
            dp_world_size=1,
            max_context_length=512,
            num_tokens_per_microbatch=2048,
        )
        try:
            counts = []
            documents = Counter()
            for batch in loader:
                starts = batch.positions == 0
                offsets = [*starts.nonzero(as_tuple=True)[0].tolist(), batch.input.numel()]
                count = int((starts & ~batch.padding_mask).sum())
                counts.append(count)
                # CC12M has one image per caption. Keep the image paired with its
                # tokens and labels even when FirstFit reorders whole documents.
                grids = batch.model_kwargs["grid_thw"]
                images = batch.model_kwargs["pixel_values"].split(grids.prod(-1).tolist())
                assert len(images) == count
                for i, image in enumerate(images):
                    doc = slice(offsets[i], offsets[i + 1])
                    valid = ~batch.padding_mask[doc]
                    tokens = tuple(batch.input[doc][valid].tolist())
                    labels = tuple(batch.labels[doc][valid].tolist())
                    pixels = sha256(image.contiguous().numpy()).digest()
                    documents[tokens, labels, tuple(grids[i].tolist()), pixels] += 1
                if limit is None:
                    continue
                metadata = attention.build_attention_metadata(
                    batch.positions,
                    padding_mask=batch.padding_mask,
                    max_num_documents=loader.max_num_documents,
                    max_context_length=512,
                )
                # Two real documents, four possible padding segments and the end offset.
                assert metadata.cu_seq_q.tolist() == offsets + [2048] * (7 - len(offsets))
            return counts, documents
        finally:
            loader.close()

    _, expected = check_rows(0, None)
    unlimited, uncapped_docs = check_rows(8, None)
    capped, capped_docs = check_rows(8, 2)
    assert max(unlimited) > 2
    assert min(capped) >= 1 and max(capped) == 2
    assert capped_docs == uncapped_docs == expected


def test_caption_loader_rejects_nonpositive_document_capacity():
    with pytest.raises(ValueError, match="max_num_documents must be positive"):
        vision_dataloader_config(num_packing_bins=8, max_num_documents=0)


class _EmbedProbe(torch.nn.Module):
    IMAGE_SPECIAL_TOKEN_FIELDS = DeepSeekV41MultimodalModel.IMAGE_SPECIAL_TOKEN_FIELDS

    def __init__(self):
        super().__init__()
        self.tok_embeddings = torch.nn.Embedding(16, 4)
        self.image_special_embeddings = torch.nn.Embedding(3, 4)

    _embed_special_tokens = DeepSeekV41MultimodalModel._embed_special_tokens


def test_embed_special_tokens_keeps_marker_weight_in_graph_without_markers():
    probe = _EmbedProbe()
    tokens = torch.tensor([1, 2, 3])
    special_tokens = {
        "image_id": 7,
        "vision_start_id": 8,
        "vision_end_id": 9,
        "image_newline_id": 10,
    }
    actual = probe._embed_special_tokens(tokens, special_tokens)
    torch.testing.assert_close(actual, probe.tok_embeddings(tokens), rtol=0, atol=0)
    actual.sum().backward()
    assert probe.image_special_embeddings.weight.grad is not None
    assert not probe.image_special_embeddings.weight.grad.count_nonzero()


def test_embed_special_tokens_masks_out_of_vocab_ids():
    probe = _EmbedProbe()
    tokens = torch.tensor([1, 16, 17, 8, 9, 10])
    special_tokens = {
        "image_id": 16,
        "pad_id": 17,
        "vision_start_id": 8,
        "vision_end_id": 9,
        "image_newline_id": 10,
    }
    actual = probe._embed_special_tokens(tokens, special_tokens)
    torch.testing.assert_close(actual[[0, 1, 2]], probe.tok_embeddings.weight[[1, 0, 0]], rtol=0, atol=0)
    torch.testing.assert_close(actual[3:], probe.image_special_embeddings.weight, rtol=0, atol=0)


def _png_bytes(size: tuple[int, int], color: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _obelics_loader(tokenizer, path: Path, *, packing: int = 4, repeat: bool = False, seq_len: int = 2048):
    return vision_dataloader_config(
        dataset="obelics",
        dataset_path=str(path),
        num_packing_bins=packing,
        per_doc_alignment=2,
        shuffle=False,
        repeat=repeat,
    ).build(
        tokenizer=tokenizer,
        dp_rank=0,
        dp_world_size=1,
        max_context_length=seq_len,
        num_tokens_per_microbatch=seq_len,
    )


def _expected_patch_and_llm_grid(width: int, height: int) -> tuple[int, int, int, int]:
    """Independent expected (patch_h, patch_w, llm_h, llm_w) for small images upscaled to 544^2."""
    scale = ((544 * 544) / (width * height)) ** 0.5
    patch_h = math.ceil(int(height * scale) / 14)
    patch_w = math.ceil(int(width * scale) / 14)
    return patch_h, patch_w, math.ceil(patch_h / 3), math.ceil(patch_w / 3)


def test_obelics_packs_zero_single_and_multi_image_docs_into_model_inputs(tmp_path, single_rank_spmd):
    tokenizer = _tokenizer()
    img_a = _png_bytes((100, 100), (255, 0, 0))
    img_b = _png_bytes((140, 70), (0, 255, 0))
    img_c = _png_bytes((70, 140), (0, 0, 255))
    expected_image_specs = [
        _expected_patch_and_llm_grid(100, 100),
        _expected_patch_and_llm_grid(140, 70),
        _expected_patch_and_llm_grid(70, 140),
    ]
    out_dir = tmp_path / "obelics_shards"
    out_dir.mkdir()
    Dataset.from_list(
        [
            {"texts": [None, None], "images": [img_a, None]},  # invalid (None, None) pair -> filtered
            {"texts": ["Broken ", None], "images": [None, b"not-an-image"]},  # corrupt image -> skipped
            {"texts": ["word " * 2500], "images": [None]},  # overlong -> filtered
            {"texts": ["Pure text document."], "images": [None]},
            {
                "texts": ["Intro ", None, " middle ", None, " end."],
                "images": [None, img_a, None, img_b, None],
            },
            {"texts": ["Before ", None, " after."], "images": [None, img_c, None]},
        ]
    ).to_parquet(str(out_dir / "train-00000.parquet"))

    loader = _obelics_loader(tokenizer, out_dir)
    try:
        batches = list(loader)
    finally:
        loader.close()

    assert len(batches) == 1
    microbatch = batches[0]
    tokens = microbatch.input
    labels = microbatch.labels
    special_tokens = microbatch.model_kwargs["special_tokens"]
    grid_thw = microbatch.model_kwargs["grid_thw"]
    assert grid_thw is not None

    starts = (tokens == tokenizer.bos_id).nonzero().flatten().tolist()
    assert len(starts) == 3
    assert int((labels == tokenizer.eos_id).sum()) == 3
    assert grid_thw.tolist() == [[1, patch_h, patch_w] for patch_h, patch_w, _, _ in expected_image_specs]
    expected_image_tokens = sum(n_h * n_w for _, _, n_h, n_w in expected_image_specs)
    expected_newlines = sum(n_h for _, _, n_h, _ in expected_image_specs)
    assert int((tokens == special_tokens["image_id"]).sum()) == expected_image_tokens
    assert int((tokens == special_tokens["image_newline_id"]).sum()) == expected_newlines
    assert int((tokens == special_tokens["vision_start_id"]).sum()) == 3
    assert int((tokens == special_tokens["vision_end_id"]).sum()) == 3
    masked_ids = torch.tensor([special_tokens[f"{f}_id"] for f in tokenizer.LOSS_MASK_TOKEN_FIELDS])
    assert not torch.isin(labels, masked_ids).any()
    assert (labels[:-1][torch.isin(tokens[1:], masked_ids)] == -100).all()
    assert (microbatch.padding_mask[tokens == tokenizer.pad_id]).all()

    recipe = deepseek_v4_1_debugmodel_multimodal(hf_assets_path=str(ASSETS / "deepseek_v3"))
    with torch.device("meta"):
        model = recipe.model.build()
    inputs, model_labels, kwargs, _ = model.preprocess_inputs(
        microbatch.as_input_dict(),
        parallelism_context=single_rank_spmd,
        parallelism=recipe.parallelism,
        global_routing_token_counts=microbatch.routing_token_counts,
    )
    assert inputs.shape == (2048,)
    assert model_labels.shape == (2048,)
    assert kwargs["grid_thw"].shape == (3, 3)


def test_obelics_single_parquet_zero_image_and_jsonl_local_path(tmp_path, single_rank_spmd):
    tokenizer = _tokenizer()
    parquet_file = tmp_path / "text_only.parquet"
    Dataset.from_list(
        [
            {"texts": ["First pure text doc."], "images": [None]},
            {"texts": ["Second pure text doc."], "images": [None]},
        ]
    ).to_parquet(str(parquet_file))

    loader = _obelics_loader(tokenizer, parquet_file, packing=2, seq_len=128)
    try:
        batches = list(loader)
    finally:
        loader.close()

    assert len(batches) == 1
    microbatch = batches[0]
    assert microbatch.model_kwargs["pixel_values"] is None
    assert microbatch.model_kwargs["grid_thw"] is None
    recipe = deepseek_v4_1_debugmodel_multimodal(hf_assets_path=str(ASSETS / "deepseek_v3"))
    with torch.device("meta"):
        model = recipe.model.build()
    _, _, kwargs, _ = model.preprocess_inputs(
        microbatch.as_input_dict(),
        parallelism_context=single_rank_spmd,
        parallelism=recipe.parallelism,
        global_routing_token_counts=microbatch.routing_token_counts,
    )
    assert kwargs["pixel_values"] is None
    assert kwargs["grid_thw"] is None

    img_path = tmp_path / "local.png"
    Image.new("RGB", (100, 100), color=(10, 20, 30)).save(img_path)
    jsonl_file = tmp_path / "obelics.jsonl"
    jsonl_file.write_text(
        json.dumps({"texts": ["See ", None, " now."], "images": [None, str(img_path), None]}) + "\n",
        encoding="utf-8",
    )
    jsonl_loader = _obelics_loader(tokenizer, jsonl_file, packing=0, seq_len=1024)
    try:
        jsonl_batches = list(jsonl_loader)
    finally:
        jsonl_loader.close()

    assert len(jsonl_batches) == 1
    patch_h, patch_w, _, _ = _expected_patch_and_llm_grid(100, 100)
    assert jsonl_batches[0].model_kwargs["grid_thw"].tolist() == [[1, patch_h, patch_w]]

    # Hugging Face Image(decode=False) dict structs also decode cleanly through the same path.
    struct_sample = _process_mm_sample_deepseek(
        texts=["Dict ", None],
        images=[None, {"bytes": _png_bytes((100, 100), (0, 128, 255)), "path": None}],
        tokenizer=tokenizer,
        max_context_length=1024,
    )
    assert struct_sample is not None
    assert len(struct_sample["pixel_values"]) == 1
    assert struct_sample["pixel_values"][0].shape == (1, patch_h * 14, patch_w * 14, 3)


def test_overlong_text_skips_image_decoding_before_processing(monkeypatch):
    tokenizer = _tokenizer()
    decode_calls = 0
    real_decode = vision_data._decode_image

    def spy_decode(image):
        nonlocal decode_calls
        decode_calls += 1
        return real_decode(image)

    monkeypatch.setattr(vision_data, "_decode_image", spy_decode)
    result = _process_mm_sample_deepseek(
        texts=["word " * 200, None],
        images=[None, _png_bytes((100, 100), (255, 0, 0))],
        tokenizer=tokenizer,
        max_context_length=64,
    )
    assert result is None
    assert decode_calls == 0


def test_repeating_multimodal_stream_guards_empty_shard_and_loads_dataset_once(tmp_path, monkeypatch):
    tokenizer = _tokenizer()
    load_calls = 0
    real_load_dataset = datasets.load_dataset

    def spy_load_dataset(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return real_load_dataset(*args, **kwargs)

    monkeypatch.setattr(datasets, "load_dataset", spy_load_dataset)

    empty_file = tmp_path / "all_filtered.parquet"
    Dataset.from_list([{"texts": ["word " * 200], "images": [None]}]).to_parquet(str(empty_file))
    with pytest.raises(ValueError, match="has no valid samples"):
        _obelics_loader(tokenizer, empty_file, packing=2, repeat=True, seq_len=64)
    assert load_calls == 1

    load_calls = 0
    valid_file = tmp_path / "valid.parquet"
    Dataset.from_list([{"texts": ["Short valid doc."], "images": [None]}]).to_parquet(str(valid_file))
    loader = _obelics_loader(tokenizer, valid_file, packing=0, repeat=True, seq_len=64)
    try:
        first = next(iter(loader))
    finally:
        loader.close()
    assert load_calls == 1
    assert first.input[0].item() == tokenizer.bos_id


def test_obelics_local_jsonl_dir_and_rejects_json_inputs(tmp_path):
    tokenizer = _tokenizer()
    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    Image.new("RGB", (100, 100), color=(255, 0, 0)).save(img_a)
    Image.new("RGB", (140, 70), color=(0, 255, 0)).save(img_b)

    # Single .json file and directories containing .json data files are rejected.
    json_file = tmp_path / "obelics.json"
    json_file.write_text(
        json.dumps([{"texts": ["See ", None, " now."], "images": [None, str(img_a), None]}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"\.json"):
        vision_dataloader_config(dataset="obelics", dataset_path=str(json_file))

    json_dir = tmp_path / "json_dir"
    json_dir.mkdir()
    (json_dir / "shard-0.json").write_text(json_file.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.json"):
        vision_dataloader_config(dataset="obelics", dataset_path=str(json_dir))

    # Local .jsonl directories route through IndexedJsonlSource and preserve leading nulls.
    jsonl_dir = tmp_path / "jsonl_dir"
    jsonl_dir.mkdir()
    (jsonl_dir / "shard-0.jsonl").write_text(
        json.dumps({"texts": ["First ", None, "."], "images": [None, str(img_a), None]}) + "\n",
        encoding="utf-8",
    )
    (jsonl_dir / "shard-1.jsonl").write_text(
        json.dumps({"texts": ["Second ", None, "."], "images": [None, str(img_b), None]}) + "\n",
        encoding="utf-8",
    )
    loader = _obelics_loader(tokenizer, jsonl_dir, packing=4, seq_len=2048)
    try:
        batches = list(loader)
    finally:
        loader.close()

    assert len(batches) == 1
    expected_grids = [
        [1, *_expected_patch_and_llm_grid(100, 100)[:2]],
        [1, *_expected_patch_and_llm_grid(140, 70)[:2]],
    ]
    assert batches[0].model_kwargs["grid_thw"].tolist() == expected_grids

    # Parquet directories with standard Hugging Face metadata JSON remain valid.
    pq_dir = tmp_path / "parquet_with_meta"
    pq_dir.mkdir()
    Dataset.from_list([{"texts": ["Parquet doc."], "images": [None]}]).to_parquet(str(pq_dir / "train-00000.parquet"))
    (pq_dir / "dataset_info.json").write_text("{}", encoding="utf-8")
    pq_loader = _obelics_loader(tokenizer, pq_dir, packing=0, seq_len=128)
    try:
        pq_batches = list(pq_loader)
    finally:
        pq_loader.close()
    assert len(pq_batches) == 1


def test_repeating_jsonl_dp_probe_matches_shuffle_semantics(tmp_path):
    tokenizer = _tokenizer()
    # Row 0 is filtered out (overlong), row 1 is valid.
    mixed_jsonl = tmp_path / "mixed.jsonl"
    mixed_jsonl.write_text(
        "\n".join(
            [
                json.dumps({"texts": ["word " * 200], "images": [None]}),
                json.dumps({"texts": ["Short valid doc."], "images": [None]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # With shuffle=True and repeat=True, upstream shuffles globally per epoch, so neither
    # DP rank should falsely raise on an unshuffled empty slice.
    for rank in (0, 1):
        loader = vision_dataloader_config(
            dataset="obelics",
            dataset_path=str(mixed_jsonl),
            num_packing_bins=0,
            per_doc_alignment=2,
            seed=42,
            shuffle=True,
            repeat=True,
        ).build(
            tokenizer=tokenizer,
            dp_rank=rank,
            dp_world_size=2,
            max_context_length=64,
            num_tokens_per_microbatch=64,
        )
        try:
            batch = next(iter(loader))
        finally:
            loader.close()
        assert batch.input[0].item() == tokenizer.bos_id

    # With shuffle=False and repeat=True, rank 0's fixed slice only contains row 0 (filtered)
    # and must fail fast instead of hanging.
    with pytest.raises(ValueError, match="has no valid samples"):
        vision_dataloader_config(
            dataset="obelics",
            dataset_path=str(mixed_jsonl),
            num_packing_bins=0,
            per_doc_alignment=2,
            shuffle=False,
            repeat=True,
        ).build(
            tokenizer=tokenizer,
            dp_rank=0,
            dp_world_size=2,
            max_context_length=64,
            num_tokens_per_microbatch=64,
        )

    # When every row is filtered out, shuffle=True must still fail fast.
    empty_jsonl = tmp_path / "all_filtered.jsonl"
    empty_jsonl.write_text(
        "\n".join([json.dumps({"texts": ["word " * 200], "images": [None]})] * 2) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="has no valid samples"):
        vision_dataloader_config(
            dataset="obelics",
            dataset_path=str(empty_jsonl),
            num_packing_bins=0,
            per_doc_alignment=2,
            shuffle=True,
            repeat=True,
        ).build(
            tokenizer=tokenizer,
            dp_rank=0,
            dp_world_size=2,
            max_context_length=64,
            num_tokens_per_microbatch=64,
        )


@pytest.mark.parametrize("packing", [0, 2], ids=["unpacked", "packed"])
def test_vision_dataloader_config_loads_cc12m_test_default_path(packing):
    tokenizer = _tokenizer()
    loader = vision_dataloader_config(
        dataset="cc12m-test",
        dataset_path=str(ASSETS / "cc12m_test"),
        num_packing_bins=packing,
        per_doc_alignment=2,
        shuffle=False,
        repeat=False,
    ).build(
        tokenizer=tokenizer,
        dp_rank=0,
        dp_world_size=1,
        max_context_length=1024,
        num_tokens_per_microbatch=1024,
    )
    try:
        batch = next(iter(loader))
    finally:
        loader.close()

    assert batch.input.shape == (1024,)
    assert batch.labels.shape == (1024,)
    assert batch.input[0].item() == tokenizer.bos_id
    assert batch.model_kwargs["pixel_values"] is not None
    assert batch.model_kwargs["grid_thw"] is not None
    assert batch.model_kwargs["grid_thw"].shape[0] >= 1
    assert (batch.padding_mask[batch.input == tokenizer.pad_id]).all()
