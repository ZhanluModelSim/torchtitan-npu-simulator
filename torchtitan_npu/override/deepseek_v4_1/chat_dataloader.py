# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

from torchtitan.config import derive, override

from torchtitan_npu.models.deepseek_v4_1.chat_dataset import DeepSeekV41ChatDataLoader, sft_messages
from torchtitan_npu.models.deepseek_v4_1.vision.language_encoder import ReasoningEffort, ThinkingMode
from torchtitan_npu.patches.torchtitan.hf_datasets.text_datasets import AlignedHuggingfaceDataloader


@override(
    target=AlignedHuggingfaceDataloader.Config,
    fqns=["dataloader"],
    exact=True,
    description="Use DeepSeek V4.1 text chat data for aligned, packed SFT",
)
def sft(
    cfg: AlignedHuggingfaceDataloader.Config,
    *,
    thinking_mode: ThinkingMode = "chat",
    drop_thinking: bool = True,
    add_default_bos_token: bool = True,
    reasoning_effort: ReasoningEffort | None = None,
) -> DeepSeekV41ChatDataLoader.Config:
    suffix = Path(cfg.dataset_path or "").suffix.lower()
    if suffix not in (".json", ".jsonl", ".parquet"):
        raise ValueError("V4.1 text SFT requires a JSON, JSONL, or Parquet dataset via --dataloader.dataset-path")
    return derive(
        cfg,
        DeepSeekV41ChatDataLoader.Config,
        dataset="parquet" if suffix == ".parquet" else "json",
        per_doc_alignment=cfg.per_doc_alignment,
        sample_processor=sft_messages,
        thinking_mode=thinking_mode,
        drop_thinking=drop_thinking,
        add_default_bos_token=add_default_bos_token,
        reasoning_effort=reasoning_effort,
    )
