# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export Qwen4 DCP weights into their original Hugging Face shard layout."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.checkpoint.metadata import TensorStorageMetadata

from torchtitan_npu.models.qwen4.model import Qwen4Model, read_text_config
from torchtitan_npu.models.qwen4.state_dict_adapter import Qwen4StateDictAdapter

ASSETS = (
    "LICENSE",
    "config.json",
    "generation_config.json",
    "configuration.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processing_qwen4.py",
    "processor_config.json",
    "qwen4_detector.py",
    "video_preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer-compat",
    "tiktoken.model",
    "encoding_qwen4.py",
    "tokenization_qwen4.py",
    "vocab.json",
    "merges.txt",
)
CHECKPOINT_INDEX = "model.safetensors.index.json"


def read_model_dcp(path: Path):
    reader = dcp.FileSystemReader(path)
    metadata = reader.read_metadata().state_dict_metadata
    state = {
        name: torch.empty(entry.size, dtype=entry.properties.dtype)
        for name, entry in metadata.items()
        if isinstance(entry, TensorStorageMetadata) and (name.startswith("model.") or name == "lm_head.weight")
    }
    if not state:
        raise ValueError("The DCP has no TorchTitan model tensors")
    dcp.load(state, storage_reader=reader, no_dist=True)
    return state


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def export_checkpoint(checkpoint: Path, source: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    text_config, composite = read_text_config(source)
    adapter = Qwen4StateDictAdapter(
        Qwen4Model.Config(text_config_json=text_config.to_json_string(use_diff=False), composite_checkpoint=composite),
        str(source),
    )
    index_path = source / CHECKPOINT_INDEX
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    by_shard = {}
    for name, shard in weight_map.items():
        if Path(shard).name != shard:
            raise ValueError(f"Expected a top-level shard filename, got {shard!r}")
        by_shard.setdefault(shard, []).append(name)

    training_state = adapter.to_hf(read_model_dcp(checkpoint))
    text_prefix = "model.language_model." if adapter.composite else "model."
    expected = {name for name in weight_map if name.startswith(text_prefix) or name == "lm_head.weight"}
    if training_state.keys() != expected:
        missing = sorted(expected - training_state.keys())
        extra = sorted(training_state.keys() - expected)
        raise ValueError(f"Text state differs from source checkpoint: missing {missing[:8]}, extra {extra[:8]}")

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=output.parent, prefix=f".{output.name}."))
    try:
        for name in ASSETS:
            source_asset = source / name
            if source_asset.is_dir():
                shutil.copytree(source_asset, staging / name)
            elif source_asset.is_file():
                shutil.copy2(source_asset, staging / name)
        shutil.copy2(index_path, staging / CHECKPOINT_INDEX)

        shards = []
        for shard, names in by_shard.items():
            destination = staging / shard
            if not any(name in training_state for name in names):
                shutil.copy2(source / shard, destination)
            else:
                with safe_open(source / shard, framework="pt", device="cpu") as original:
                    weights = {}
                    source_layout = {}
                    for name in names:
                        base = original.get_slice(name)
                        source_layout[name] = base.get_shape(), base.get_dtype()
                        if name in training_state:
                            tensor = training_state.pop(name)
                            if list(tensor.shape) != base.get_shape():
                                raise ValueError(f"Shape mismatch for {name}: {tensor.shape} versus {base.get_shape()}")
                            # Safetensors slice metadata describes dtype without paging in base weights.
                            dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}.get(
                                base.get_dtype(), tensor.dtype
                            )
                            weights[name] = tensor.to(dtype=dtype).contiguous()
                        else:
                            weights[name] = original.get_tensor(name)
                    save_file(weights, destination, metadata=original.metadata())
                del weights
                with safe_open(destination, framework="pt", device="cpu") as exported:
                    for name, (shape, dtype) in source_layout.items():
                        value = exported.get_slice(name)
                        if value.get_shape() != shape or value.get_dtype() != dtype:
                            raise ValueError(f"Exported layout differs from source tensor {name}")
            shards.append({"filename": shard, "bytes": destination.stat().st_size, "sha256": sha256(destination)})
            print(f"Saved {shard} ({len(shards)}/{len(by_shard)})", flush=True)

        manifest = {
            "architecture": json.loads((source / "config.json").read_text(encoding="utf-8"))["architectures"],
            "index_sha256": sha256(index_path),
            "updated_text_tensors": len(expected),
            "retained_other_tensors": len(weight_map) - len(expected),
            "shards": shards,
        }
        (staging / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.base_model, args.output)


if __name__ == "__main__":
    main()
