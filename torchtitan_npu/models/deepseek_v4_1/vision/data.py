# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4.1-Flash multimodal sample preprocessing and dataloader config.

This module keeps the DeepSeek-specific tokenizer, sample processor, packing
config and CPT dataloader builder out of the generic TorchTitan data pipeline.
It supports both CC12M WebDataset ``jpg``/``txt`` pairs (``cc12m`` /
``cc12m-test``) and OBELICS interleaved ``texts``/``images`` documents
(``obelics``), preserving per-document alignment padding masks across packing.
"""

import logging
import math
from contextlib import closing
from dataclasses import dataclass, replace
from functools import partial
from glob import escape
from pathlib import Path
from typing import Any, cast

import grain.python as grain
import torch
import torchvision.transforms.v2.functional as TVF
from PIL import Image
from torchtitan.components.data import GrainDataLoader, HuggingFaceStreamingSource, IndexedJsonlSource
from torchtitan.components.data.dataset import GrainDataset, SampleProcessor, SingleDatasetConfig
from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator
from torchtitan.components.data.multimodal.mm_datasets import (
    MM_DATASETS,
    MMSamplePackingConfig,
    _filter_overlong_sample,
    _mm_sample_to_packing_input,
    _packing_output_to_mm_sample,
    _tokenize_mm_text,
)
from torchtitan.components.data.multimodal.utils.image import _decode_image
from torchtitan.components.data.sources import RandomAccessDataSource, StreamingDataSource
from torchtitan.components.data.types import DatasetBuildContext, DatasetIterationPolicy
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.tokenizer import MultiModalTokenizer

from torchtitan_npu.models.common.alignment import validate_alignment

logger = logging.getLogger(__name__)


class DeepSeekMultiModalTokenizer(MultiModalTokenizer):
    """MultiModalTokenizer with an extra image_newline token for DeepSeek.

    DeepSeek's reference inference code uses one image token ID plus a parallel
    token-type tensor. This implementation substitutes distinct special token
    ids for the span roles. Every role is read from ``DEEPSEEK_V4_1_SPECIAL_TOKENS``
    and any missing role is added as an added special token on load, so a
    tokenizer asset without the V4.1 vocabulary extension still works. The
    added ids can be past the original model vocabulary; the model masks the
    span ids before tok_embeddings and writes image_special_embeddings instead.

    The base class still requires video_token. DeepSeek-V4.1-Flash has no video
    path; if the tokenizer has no video token, pass image_token for video_token.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(MultiModalTokenizer.Config):
        image_newline_token: str

    TOKEN_FIELDS = (*MultiModalTokenizer.TOKEN_FIELDS, "image_newline")
    LOSS_MASK_TOKEN_FIELDS = (
        *MultiModalTokenizer.LOSS_MASK_TOKEN_FIELDS,
        "image_newline",
    )
    image_token: str
    video_token: str
    vision_start_token: str
    vision_end_token: str
    image_newline_token: str
    image_id: int
    video_id: int
    vision_start_id: int
    vision_end_id: int
    image_newline_id: int
    pad_id: int

    def __init__(self, config: Config, *, tokenizer_path: str):
        # _load_tokenizer_from_path is called by HuggingFaceTokenizer.__init__
        # before MultiModalTokenizer validates the added-token table.
        self._required_tokens = tuple(getattr(config, f"{name}_token") for name in self.TOKEN_FIELDS)
        super().__init__(config, tokenizer_path=tokenizer_path)

    def _load_tokenizer_from_path(self, tokenizer_path: str):
        tokenizer = super()._load_tokenizer_from_path(tokenizer_path)
        added_tokens = {token.content for token in tokenizer.get_added_tokens_decoder().values()}
        missing = [token for token in self._required_tokens if token not in added_tokens]
        if missing:
            tokenizer.add_special_tokens(missing)
        return tokenizer


def _num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    """DeepSeek's image span token count, including row newlines and ends."""
    return n_llm_h * (n_llm_w + 1) + 2


def _llm_grid(
    best_height: int,
    best_width: int,
    patch_size: int,
    downsample_ratio: int,
) -> tuple[int, int]:
    """Return the LLM token grid after the aligner downsample."""
    return (
        math.ceil((best_height // patch_size) / downsample_ratio),
        math.ceil((best_width // patch_size) / downsample_ratio),
    )


def _solve_resize_ratio(
    height: int,
    width: int,
    patch_size: int,
    downsample_ratio: int,
    max_n_token: int,
) -> tuple[int, int]:
    """Largest aspect-preserving patch-aligned size within the token budget."""
    aspect = height / width
    max_w_tokens = math.sqrt((max_n_token - 2) / aspect + 0.25) - 0.5
    max_h_tokens = max_w_tokens * aspect
    cell = patch_size * downsample_ratio
    if max_w_tokens < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_tokens < 1.0:
        return cell, (max_n_token - 3) * cell
    beta = min(
        math.floor(max_w_tokens) * cell / width,
        math.floor(max_h_tokens) * cell / height,
    )
    return (
        math.floor(height * beta / patch_size) * patch_size,
        math.floor(width * beta / patch_size) * patch_size,
    )


def _safe_resize(
    height: int,
    width: int,
    best_height: int,
    best_width: int,
    patch_size: int,
    downsample_ratio: int,
    max_n_token: int,
) -> tuple[int, int, int, int]:
    """Apply the token budget to an already patch-aligned size."""
    n_llm_h, n_llm_w = _llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if _num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = _solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token)
        n_llm_h, n_llm_w = _llm_grid(best_height, best_width, patch_size, downsample_ratio)
        assert _num_image_tokens(n_llm_h, n_llm_w) <= max_n_token
    return n_llm_h, n_llm_w, best_height, best_width


def _plan_image_grid(
    height: int,
    width: int,
    *,
    patch_size: int = 14,
    downsample_ratio: int = 3,
    max_n_token: int = 1024,
    min_pixels: int = 544 * 544,
) -> tuple[int, int, int, int]:
    """Plan the image size using DeepSeek's image-grid procedure.

    Returns ``(best_h, best_w, n_llm_h, n_llm_w)``. This follows
    ``plan_image_grid`` in DeepSeek-V4.1-Flash's
    ``inference/image_processor.py``; its optional ``vision_max_wh_ratio``
    branch is omitted because the released checkpoint config sets it to None.
    """
    if height <= 0 or width <= 0:
        raise ValueError("image height and width must be positive")
    if min(patch_size, downsample_ratio, max_n_token, min_pixels) <= 0:
        raise ValueError("vision geometry settings must be positive")

    if width * height < min_pixels:
        scale = (min_pixels / (width * height)) ** 0.5
        width = int(width * scale)
        height = int(height * scale)

    best_width = math.ceil(width / patch_size) * patch_size
    best_height = math.ceil(height / patch_size) * patch_size
    n_llm_h, n_llm_w, best_height, best_width = _safe_resize(
        height,
        width,
        best_height,
        best_width,
        patch_size,
        downsample_ratio,
        max_n_token,
    )
    return best_height, best_width, n_llm_h, n_llm_w


def _resize_and_pad_deepseek(
    image_CHW: torch.Tensor,
    target_h: int,
    target_w: int,
) -> torch.Tensor:
    """Resize keeping aspect ratio, then center-pad with gray (127)."""
    _, height, width = image_CHW.shape
    scale = min(target_h / height, target_w / width)
    resized_h = max(1, round(height * scale))
    resized_w = max(1, round(width * scale))
    if (resized_h, resized_w) != (height, width):
        image_CHW = TVF.resize(
            image_CHW,
            [resized_h, resized_w],
            interpolation=TVF.InterpolationMode.BICUBIC,
            antialias=True,
        )

    pad_h = target_h - resized_h
    pad_w = target_w - resized_w
    if pad_h or pad_w:
        left = round(pad_w * 0.5)
        top = round(pad_h * 0.5)
        image_CHW = TVF.pad(
            image_CHW,
            [left, top, pad_w - left, pad_h - top],
            fill=127,
        )
    return image_CHW


def _normalize_image_input(image: Any) -> str | bytes | Image.Image | None:
    """Normalize Hugging Face image structs and byte views for ``_decode_image``."""
    if isinstance(image, dict):
        image = image["bytes"] if image.get("bytes") is not None else image.get("path")
        if image is None:
            return None
    if isinstance(image, (bytearray, memoryview)):
        return bytes(image)
    return image


def _extract_texts_and_images(sample: dict[str, Any]) -> tuple[list[str | None], list[Any]]:
    """Extract aligned ``(texts, images)`` lists from OBELICS or CC12M rows."""
    if "texts" in sample:
        texts, images = sample["texts"], sample.get("images")
        if not isinstance(texts, list) or not isinstance(images, list) or len(texts) != len(images):
            raise ValueError("OBELICS samples require equal-length texts and images lists")
        return texts, images
    text = sample.get("txt", "") or ""
    image = sample.get("jpg")
    if image is None:
        return [text], [None]
    return [None, text], [image, None]


def _text_token_count_lower_bound(
    texts: list[str | None],
    images: list[Any],
    tokenizer: DeepSeekMultiModalTokenizer,
) -> int:
    """Count tokens across contiguous non-image text runs without decoding images."""
    runs: list[str] = []
    pending: list[str] = []
    for text, image in zip(texts, images, strict=True):
        if image is not None:
            if pending:
                runs.append("".join(pending))
                pending.clear()
        elif isinstance(text, str):
            pending.append(text)
    if pending:
        runs.append("".join(pending))
    if not runs:
        return 0
    if images[0] is None:
        runs[0] = runs[0].lstrip()
    if images[-1] is None:
        runs[-1] = runs[-1].rstrip()
    return sum(len(tokenizer.encode(run, add_bos=False, add_eos=False)) for run in runs if run)


def _process_image_deepseek(
    image: Any,
    *,
    patch_size: int = 14,
    downsample_ratio: int = 3,
    max_n_token: int = 1024,
    min_pixels: int = 544 * 544,
) -> tuple[torch.Tensor, int, int] | None:
    """Return (pixels, n_llm_h, n_llm_w) for one image.

    ``pixels`` is ``(1, H, W, 3)`` float32. Patchification is left to the
    collator so this layer matches the existing sample-processor boundary.
    """
    try:
        normalized = _normalize_image_input(image)
        if normalized is None:
            return None
        image_CHW = _decode_image(normalized)
        height, width = image_CHW.shape[-2:]
        best_h, best_w, n_llm_h, n_llm_w = _plan_image_grid(
            height,
            width,
            patch_size=patch_size,
            downsample_ratio=downsample_ratio,
            max_n_token=max_n_token,
            min_pixels=min_pixels,
        )
        image_CHW = _resize_and_pad_deepseek(image_CHW, best_h, best_w)
        image_CHW = TVF.to_dtype(image_CHW, torch.float32, scale=True)
        image_CHW = TVF.normalize(
            image_CHW,
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
            inplace=True,
        )
        pixels = image_CHW.permute(1, 2, 0).unsqueeze(0)
        return pixels, n_llm_h, n_llm_w
    except Exception as e:
        logger.warning(f"Error processing image: {e}")
        return None


def _insert_vision_placeholders_deepseek(
    input_parts: list[str | None],
    image_grids: list[tuple[int, int]],
    *,
    image_start_token: str,
    image_token: str,
    image_newline_token: str,
    image_end_token: str,
    eos_token: str = "",
) -> str:
    """Expand each None into DeepSeek's row-aware image token layout."""
    output_parts: list[str] = []
    image_idx = 0
    for part in input_parts:
        if part is not None:
            output_parts.append(part)
            continue
        if image_idx >= len(image_grids):
            raise ValueError("more vision placeholders than processed images")
        n_llm_h, n_llm_w = image_grids[image_idx]
        image_idx += 1
        row = [*([image_token] * n_llm_w), image_newline_token]
        output_parts.extend(
            [
                image_start_token,
                *([*row] * n_llm_h),
                image_end_token,
            ]
        )

    if image_idx != len(image_grids):
        raise ValueError("more processed images than vision placeholders")
    result = "".join(output_parts).strip()
    if eos_token and not result.endswith(eos_token):
        result += eos_token
    return result


def _process_mm_sample_deepseek(
    texts: list[str | None],
    images: list[Any],
    tokenizer: DeepSeekMultiModalTokenizer,
    *,
    patch_size: int = 14,
    downsample_ratio: int = 3,
    max_n_token: int = 1024,
    min_pixels: int = 544 * 544,
    max_context_length: int | None = None,
) -> dict[str, Any] | None:
    """Produce one DeepSeek-V4.1-Flash multimodal sample.

    A ``None`` in ``texts`` marks the position of the corresponding image in
    ``images``. The returned dict contains ``input_ids``, ``labels``,
    ``positions`` and one ``(1, H, W, 3)`` float32 tensor per image in
    ``pixel_values``.
    """
    if not texts or len(texts) != len(images):
        return None
    if any(text is None and image is None for text, image in zip(texts, images, strict=True)):
        return None
    for text, image in zip(texts, images, strict=True):
        if image is None and text is not None and not isinstance(text, str):
            raise ValueError("multimodal sample texts must be str or None")
    texts = list(texts)

    has_images = any(image is not None for image in images)
    if not has_images and not any(isinstance(text, str) and text.strip() for text in texts):
        return None

    # Skip image decoding/resizing when text tokens alone already exceed the context budget.
    if max_context_length is not None and has_images:
        text_utf8_bytes = sum(
            len(text.encode("utf-8"))
            for text, image in zip(texts, images, strict=True)
            if image is None and isinstance(text, str)
        )
        if (
            text_utf8_bytes > max_context_length
            and _text_token_count_lower_bound(texts, images, tokenizer) > max_context_length
        ):
            return None

    processed_images: list[torch.Tensor] = []
    image_grids: list[tuple[int, int]] = []
    total_image_tokens = 0
    for idx, image in enumerate(images):
        if image is None:
            continue
        processed = _process_image_deepseek(
            image,
            patch_size=patch_size,
            downsample_ratio=downsample_ratio,
            max_n_token=max_n_token,
            min_pixels=min_pixels,
        )
        if processed is None:
            logger.warning("Cannot process all images for sample. Dropping")
            return None
        pixels, n_llm_h, n_llm_w = processed
        total_image_tokens += _num_image_tokens(n_llm_h, n_llm_w)
        if max_context_length is not None and total_image_tokens > max_context_length:
            return None
        processed_images.append(pixels)
        image_grids.append((n_llm_h, n_llm_w))
        texts[idx] = None

    processed_text = _insert_vision_placeholders_deepseek(
        texts,
        image_grids,
        image_start_token=tokenizer.vision_start_token,
        image_token=tokenizer.image_token,
        image_newline_token=tokenizer.image_newline_token,
        image_end_token=tokenizer.vision_end_token,
        eos_token=tokenizer.eos_token or "",
    )
    bos_token = tokenizer.bos_token
    if bos_token and tokenizer.bos_id is not None and not (tokenizer.default_add_bos or tokenizer.hf_adds_bos):
        processed_text = bos_token + processed_text
    text_fields = _tokenize_mm_text(processed_text, tokenizer)
    if text_fields is None:
        return None
    return {**text_fields, "pixel_values": processed_images}


def _align_mm_sample(sample: dict[str, Any] | None, *, multiple: int, pad_id: int) -> dict[str, Any] | None:
    """Pad one image-caption document to a whole number of compression groups."""
    if sample is None or multiple <= 1:
        return sample
    input_ids = sample["input_ids"]
    pad_len = -input_ids.numel() % multiple
    if pad_len == 0:
        return sample

    aligned = dict(sample)
    aligned["input_ids"] = torch.nn.functional.pad(input_ids, (0, pad_len), value=pad_id)
    aligned["labels"] = torch.nn.functional.pad(sample["labels"], (0, pad_len), value=IGNORE_INDEX)
    aligned["positions"] = torch.arange(input_ids.numel() + pad_len, dtype=sample["positions"].dtype)
    padding_mask = sample.get("padding_mask")
    if padding_mask is None:
        padding_mask = torch.zeros(input_ids.numel(), dtype=torch.bool)
    aligned["padding_mask"] = torch.nn.functional.pad(padding_mask, (0, pad_len), value=True)
    return aligned


@dataclass(frozen=True, kw_only=True, slots=True)
class DeepSeekMMSamplePackingConfig(MMSamplePackingConfig):
    """Pack whole documents and retain the alignment-pad mask inside packed rows."""

    def build(self, *, context, dataset_iteration_policy):
        if context.max_num_documents is None:
            dataset = MMSamplePackingConfig.build(
                self, context=context, dataset_iteration_policy=dataset_iteration_policy
            )
        else:
            dataset = self._build_capped_dataset(context, dataset_iteration_policy)
        pad_id = context.tokenizer.pad_id
        return dataset.map(
            lambda sample: {
                **sample,
                "padding_mask": sample["padding_mask"] | (sample["input_ids"] == pad_id),
            }
        )

    def _build_capped_dataset(self, context, dataset_iteration_policy):
        # TODO: Remove this method and use MMSamplePackingConfig.build for both paths once
        # the pinned TorchTitan includes https://github.com/pytorch/torchtitan/pull/6426.
        # In 0.4.0 only the text packer forwards the document limit to Grain.
        dataset = self.dataset.build(context=context, dataset_iteration_policy=dataset_iteration_policy)
        dataset = dataset.filter(lambda sample: len(sample["input_ids"]) <= context.max_context_length)
        dataset = dataset.map(_mm_sample_to_packing_input)
        if isinstance(dataset, grain.MapDataset):
            dataset = dataset.to_iter_dataset(read_options=context.read_options)
        packed = grain.experimental.FirstFitPackIterDataset(
            dataset,
            length_struct=dict.fromkeys(("input_ids", "labels", "positions"), context.num_tokens_per_microbatch),
            padding_struct={"input_ids": context.tokenizer.pad_id, "labels": IGNORE_INDEX, "positions": 0},
            num_packing_bins=self.num_packing_bins,
            meta_features=("labels", "positions", "pixel_values", "pixel_values_videos", "waveforms"),
            seed=dataset_iteration_policy.seed,
            shuffle_bins=dataset_iteration_policy.shuffle,
            max_sequences_per_bin=context.max_num_documents,
        )
        return packed.map(partial(_packing_output_to_mm_sample, max_context_length=context.max_context_length))


class DeepSeekVisionProcessor(SampleProcessor):
    """Multimodal CPT sample processor exposing DeepSeek vision geometry knobs.

    Supports both CC12M WebDataset ``jpg``/``txt`` pairs and OBELICS
    interleaved ``texts``/``images`` documents. Unlike the generic
    ``VisionProcessor.Config``, this config does not carry
    image_mean/image_std/resize_fn/max_pixels/max_patches options that the
    DeepSeek grid planner does not use. Resize geometry is planned by
    ``_process_image_deepseek`` from ``patch_size``, ``downsample_ratio``,
    ``max_n_token`` and ``min_pixels``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(SampleProcessor.Config):
        patch_size: int = 14
        downsample_ratio: int = 3
        max_n_token: int = 1024
        min_pixels: int = 544 * 544
        per_doc_alignment: int = 1

    def __init__(self, config: Config, *, context: DatasetBuildContext):
        validate_alignment(config.per_doc_alignment, context=context)
        self._config = config
        self._tokenizer = cast("DeepSeekMultiModalTokenizer", context.tokenizer)
        self._max_context_length = context.max_context_length

    def __call__(self, sample: dict[str, Any], rng: Any) -> dict[str, Any] | None:
        del rng
        texts, images = _extract_texts_and_images(sample)
        processed = _process_mm_sample_deepseek(
            texts=texts,
            images=images,
            tokenizer=self._tokenizer,
            patch_size=self._config.patch_size,
            downsample_ratio=self._config.downsample_ratio,
            max_n_token=self._config.max_n_token,
            min_pixels=self._config.min_pixels,
            max_context_length=self._max_context_length,
        )
        processed = _align_mm_sample(
            processed,
            multiple=self._config.per_doc_alignment,
            pad_id=self._tokenizer.pad_id,
        )
        return _filter_overlong_sample(
            processed,
            max_context_length=self._max_context_length,
        )


@dataclass(frozen=True, kw_only=True, slots=True)
class _MultimodalStreamConfig(SingleDatasetConfig):
    """Fail fast on empty shards before enabling native repeat."""

    def _build_from_source(
        self,
        source: RandomAccessDataSource | StreamingDataSource,
        *,
        context: DatasetBuildContext,
        dataset_iteration_policy: DatasetIterationPolicy,
    ) -> GrainDataset:
        if isinstance(source, RandomAccessDataSource):
            return self._build_map_dataset(
                grain.MapDataset.source(source),
                context=context,
                dataset_iteration_policy=dataset_iteration_policy,
            )
        return self._build_iter_dataset(
            source.build_iter_dataset(dataset_iteration_policy=dataset_iteration_policy),
            context=context,
            dataset_iteration_policy=dataset_iteration_policy,
        )

    def build(
        self,
        *,
        context: DatasetBuildContext,
        dataset_iteration_policy: DatasetIterationPolicy,
    ) -> GrainDataset:
        source = self.source.build()
        if not isinstance(source, (RandomAccessDataSource, StreamingDataSource)):
            raise TypeError("source must build a RandomAccessDataSource or StreamingDataSource")

        if dataset_iteration_policy.repeat:
            # Reuse the built source to check a finite pass without double load_dataset().
            # For streaming sources, DP sharding happens before shuffling so disabling
            # shuffle checks the exact rank shard without filling the shuffle buffer.
            # For random-access sources with shuffle=True, upstream shuffles globally
            # with seed+epoch before slicing, so any non-empty global dataset will feed
            # every rank across epochs; only shuffle=False has a fixed per-rank slice.
            if isinstance(source, RandomAccessDataSource) and dataset_iteration_policy.shuffle:
                finite_policy = replace(
                    dataset_iteration_policy,
                    repeat=False,
                    shuffle=False,
                    dp_rank=0,
                    dp_world_size=1,
                )
            else:
                finite_policy = replace(dataset_iteration_policy, repeat=False, shuffle=False)
            probe = self._build_from_source(source, context=context, dataset_iteration_policy=finite_policy)
            with closing(iter(probe)) as iterator:
                if next(iterator, None) is None:
                    raise ValueError(
                        "Multimodal CPT data shard "
                        f"{dataset_iteration_policy.dp_rank}/{dataset_iteration_policy.dp_world_size} "
                        "has no valid samples"
                    )

        return self._build_from_source(source, context=context, dataset_iteration_policy=dataset_iteration_policy)


_HF_METADATA_JSON_FILES = frozenset({"config.json", "dataset_dict.json", "dataset_info.json", "state.json"})


def _resolve_obelics_source(
    base_source: HuggingFaceStreamingSource.Config,
    dataset_path: str,
) -> HuggingFaceStreamingSource.Config | IndexedJsonlSource.Config:
    """Resolve local OBELICS paths without routing JSON inputs to PyArrow JSON.

    PyArrow 25.0.1 shifts leading nulls in string arrays when reading JSON
    files, which corrupts OBELICS ``images`` lists whose first element is
    ``null``. Local ``.jsonl`` files and directories use TorchTitan's
    ``IndexedJsonlSource``, ``.parquet`` uses HuggingFace streaming Parquet,
    and local ``.json`` inputs are rejected explicitly.
    """
    path = Path(dataset_path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        raise ValueError(
            "Local OBELICS .json files are unsupported because PyArrow JSON shifts leading nulls "
            "in string arrays; convert to .jsonl or .parquet."
        )
    if suffix == ".jsonl":
        return IndexedJsonlSource.Config(patterns=(escape(str(path.resolve())),))
    if suffix == ".parquet":
        return HuggingFaceStreamingSource.Config(
            path="parquet",
            split="train",
            load_dataset_kwargs={"data_files": {"train": escape(str(path.resolve()))}},
        )
    if path.is_dir():
        parquet_files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() == ".parquet")
        jsonl_files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() == ".jsonl")
        json_files = sorted(
            p
            for p in path.rglob("*")
            if p.is_file() and p.suffix.lower() == ".json" and p.name not in _HF_METADATA_JSON_FILES
        )
        if json_files:
            raise ValueError(
                "Local OBELICS directories containing .json files are unsupported because PyArrow JSON "
                "shifts leading nulls in string arrays; convert to .jsonl or .parquet."
            )
        if jsonl_files and parquet_files:
            raise ValueError("Local OBELICS directories cannot mix .jsonl and .parquet files")
        if jsonl_files:
            return IndexedJsonlSource.Config(patterns=tuple(escape(str(p.resolve())) for p in jsonl_files))
    return replace(base_source, path=dataset_path)


def vision_dataloader_config(
    *,
    dataset: str = "cc12m-test",
    dataset_path: str | None = None,
    num_packing_bins: int = 0,
    per_doc_alignment: int = 1,
    max_num_documents: int | None = None,
    seed: int = 42,
    shuffle: bool = True,
    repeat: bool = True,
    streaming_shuffle_buffer_size: int = 128,
) -> GrainDataLoader.Config:
    """Compose the DeepSeek-V4.1 multimodal CPT loader over TorchTitan's stack.

    Supported datasets and local formats:
    - ``cc12m`` / ``cc12m-test``: WebDataset ``jpg``/``txt`` caption pairs.
    - ``obelics``: interleaved ``texts``/``images`` documents (0, 1, or N images
      per document) from the upstream hub, local ``.parquet`` files/directories,
      or local ``.jsonl`` files/directories. Local ``.json`` files/directories
      are rejected because PyArrow JSON corrupts leading nulls in ``images``.

    Set ``num_packing_bins > 0`` to enable FirstFit online packing while
    preserving ``per_doc_alignment`` padding masks. ``max_num_documents`` bounds
    real documents per microbatch for both packing and attention metadata.
    Padding segments use separate metadata slots. The document cap does not
    align compression groups. When building a loader outside a recipe, pass
    ``per_doc_alignment=compression_alignment(model.compress_ratios)`` (2 for
    V4.1 Flash). With document CP, use ``document_alignment(model.compress_ratios,
    parallelism)`` so each shard contains whole compression groups.
    """
    if dataset not in ("cc12m", "cc12m-test", "obelics"):
        raise ValueError("V4.1 multimodal CPT requires cc12m, cc12m-test, or obelics")
    if num_packing_bins < 0:
        raise ValueError("num_packing_bins must be nonnegative (zero disables packing)")

    base = MM_DATASETS[dataset]
    source = base.source
    if dataset_path is not None:
        assert isinstance(source, HuggingFaceStreamingSource.Config)
        if dataset == "obelics":
            source = _resolve_obelics_source(source, dataset_path)
        else:
            source = replace(source, path=str(dataset_path))

    processor = DeepSeekVisionProcessor.Config(per_doc_alignment=per_doc_alignment)
    samples = _MultimodalStreamConfig(
        source=source,
        pre_filters=base.pre_filters,
        processor=processor,
        post_filters=base.post_filters,
    )
    dataset_config = (
        DeepSeekMMSamplePackingConfig(dataset=samples, num_packing_bins=num_packing_bins)
        if num_packing_bins
        else samples
    )
    return GrainDataLoader.Config(
        dataset=dataset_config,
        collator=MultiModalCollator.Config(
            build_mrope_positions=False,
            patch_size=processor.patch_size,
            temporal_patch_size=1,
            spatial_merge_size=1,
            patch_order="raster",
        ),
        max_num_documents=max_num_documents,
        seed=seed,
        shuffle=shuffle,
        repeat=repeat,
        streaming_shuffle_buffer_size=streaming_shuffle_buffer_size,
    )
