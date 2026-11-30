# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Read rank-local frozen expert bytes directly from an HF MXFP4 checkpoint."""

import json
import re
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

PACKED_KEY = re.compile(r"layers\.(\d+)\.feed_forward\.routed_experts\.(w13|w2)\.weight(_scale)?$")


def _packed_rows(target, experts, mesh, name):
    if isinstance(target, DTensor):
        if target.size(0) != experts:
            raise ValueError(f"Packed DTensor {name} lacks the checkpoint's global expert axis")
        shape, offsets = compute_local_shape_and_global_offset(target.shape, target.device_mesh, target.placements)
        if tuple(shape[1:]) != tuple(target.shape[1:]) or any(offsets[1:]):
            raise ValueError(f"Packed expert target {name} must shard only its expert axis")
        return target.to_local(), int(offsets[0])

    # Native v0.4 SPMD keeps a plain owner-local tensor. Packed parameters
    # are excluded from FSDP and retain this layout in ModelWrapper.state_dict.
    owners = mesh.size() if mesh is not None else 1
    if target.size(0) * owners != experts:
        raise ValueError(f"Packed target {name} does not match {experts} experts across {owners} owners")
    return target, mesh.get_local_rank() * target.size(0) if mesh is not None else 0


@torch.no_grad()
def load_packed_expert_state(state_dict, checkpoint_path, *, expert_meshes=None, process_group=None):
    """Copy rank-local weights and scales from the Hugging Face index."""
    root = Path(checkpoint_path)
    with ExitStack() as stack:
        files = {}
        error = None
        try:
            for _ in _packed_parts(state_dict, root, expert_meshes, stack, files, validate=True):
                pass
        except (OSError, KeyError, ValueError, RuntimeError) as exc:
            error = str(exc)
        if dist.is_initialized():
            errors: list[str | None] = [None] * dist.get_world_size(process_group)
            dist.all_gather_object(errors, error, group=process_group)
            error = next((message for message in errors if message is not None), None)
        if error is not None:
            raise ValueError(f"Invalid packed checkpoint: {error}")
        for target, source in _packed_parts(state_dict, root, expert_meshes, stack, files, validate=False):
            target.copy_(source)


def _packed_parts(state_dict, root, expert_meshes, stack, files, *, validate):
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    expert_counts = {}
    for key in index:
        match = re.fullmatch(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.w1\.weight", key)
        if match:
            layer, expert = match.groups()
            expert_counts[layer] = max(expert_counts.get(layer, 0), int(expert) + 1)
    for name, target in state_dict.items():
        match = PACKED_KEY.fullmatch(name)
        if match is None:
            raise ValueError(f"Not a packed expert tensor: {name}")
        layer, projection, is_scale = match.groups()
        expert_mesh = expert_meshes[name.rsplit(".", 1)[0]] if expert_meshes is not None else None
        local, start = _packed_rows(target, expert_counts[layer], expert_mesh, name)
        expected_dtype = torch.uint8 if is_scale else torch.int8
        if target.dtype != expected_dtype:
            raise ValueError(f"Packed target {name} must use {expected_dtype}")
        for local_index in range(local.shape[0]):
            suffix = "scale" if is_scale else "weight"
            for part, target_part in (
                zip(("w1", "w3"), local[local_index].unbind(0), strict=True)
                if projection == "w13"
                else (("w2", local[local_index]),)
            ):
                hf_key = f"layers.{layer}.ffn.experts.{start + local_index}.{part}.{suffix}"
                filename = index[hf_key]
                if filename not in files:
                    files[filename] = stack.enter_context(safe_open(root / filename, framework="pt", device="cpu"))
                source = files[filename].get_tensor(hf_key)
                if is_scale:
                    if source.dtype not in (torch.uint8, torch.float8_e8m0fnu):
                        raise ValueError(f"Expected E8M0 bytes in {hf_key}")
                    source = source.view(torch.uint8)
                    if validate and bool(((source < 2) | (source > 252)).any()):
                        raise ValueError(f"Scale range in {hf_key} is outside the verified dequantizer contract")
                if source.dtype != expected_dtype or tuple(source.shape) != tuple(target_part.shape):
                    raise ValueError(f"Packed checkpoint shape/dtype mismatch for {hf_key}")
                yield target_part, source
