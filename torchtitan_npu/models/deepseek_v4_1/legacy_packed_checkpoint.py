# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

"""Restore the pre-v0.4 packed LoRA layout into its matching v0.4 recipe."""

from dataclasses import dataclass
from itertools import chain, combinations
from math import prod

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner, create_default_local_load_plan
from torch.distributed.checkpoint.metadata import ChunkStorageMetadata, TensorStorageMetadata
from torch.distributed.checkpoint.planner_helpers import create_read_items_for_chunk_list
from torch.distributed.tensor import DTensor
from torchtitan.components.checkpointer.base import DATALOADER, LR_SCHEDULER, MODEL, OPTIMIZER, TRAIN_STATE

from torchtitan_npu.models.common.deepseek_lora import is_lora_parameter

from .packed_checkpoint import PackedExpertCheckpoint


def source_names(name):
    if ".feed_forward.routed_experts." in name:
        layer, projection = name.split(".feed_forward.routed_experts.")
        proj, factor, weight = projection.split(".")
        if weight == "weight" and proj in {"w2", "w13"} and factor in {"lora_a", "lora_b"}:
            projections = ("w1", "w3") if (proj, factor) == ("w13", "lora_b") else (proj,)
            return tuple(f"{layer}.moe.routed_experts.inner_experts.{p}_{factor}" for p in projections)
    elif ".feed_forward.shared_experts." in name:
        layer, projection = name.split(".feed_forward.shared_experts.")
        parts = projection.split(".")
        if len(parts) == 4 and parts[0] == "w13" and parts[2] in {"0", "1"}:
            return (f"{layer}.moe.shared_experts.w{1 if parts[2] == '0' else 3}.{parts[1]}.weight",)
        if len(parts) == 3 and parts[0] == "w2":
            return (f"{layer}.moe.shared_experts.{projection}",)
    elif ".attention." in name:
        return (name,)
    raise ValueError(f"Unsupported legacy adapter mapping for {name}")


def source_views(name, value, names):
    if len(names) == 2:
        if value.ndim != 4 or value.shape[1] != 2:
            raise ValueError(f"Expected a two-projection routed B tensor for {name}")
        return value.unbind(dim=1)
    return (value,)


class _ExpertShardPlanner(DefaultLoadPlanner):
    """Offset local EP shards inside global DCP coordinates, preserving inner FSDP chunks."""

    def __init__(self, starts):
        super().__init__(flatten_state_dict=False)
        self.starts = starts

    def create_local_plan(self):
        if self.metadata is None:
            raise RuntimeError("The checkpoint load planner must be initialized with metadata")
        ordinary = {k: v for k, v in self.state_dict.items() if k not in self.starts}
        plan = create_default_local_load_plan(ordinary, self.metadata, strict=True)
        for name, offsets in self.starts.items():
            global_chunks = [ChunkStorageMetadata(offsets, self.state_dict[name].shape)]
            entry = self.metadata.state_dict_metadata[name]
            if not isinstance(entry, TensorStorageMetadata):
                raise ValueError(f"Expected tensor metadata for expert shard {name}")
            items = create_read_items_for_chunk_list(name, entry, global_chunks)
            size = self.state_dict[name].numel()
            if sum(prod(item.lengths) for item in items) != size or any(
                all(
                    max(a, b) < min(a + m, b + n)
                    for a, b, m, n in zip(
                        left.dest_offsets, right.dest_offsets, left.lengths, right.lengths, strict=True
                    )
                )
                for left, right in combinations(items, 2)
            ):
                raise ValueError(f"Incomplete or overlapping checkpoint chunks for {name}")
            plan.items.extend(items)
        return plan

    def lookup_tensor(self, index):
        if index.fqn in self.starts:
            # Read items already carry offsets relative to this one local destination.
            return self.state_dict[index.fqn]
        return super().lookup_tensor(index)


def _expert_start(model, name, local_shape, global_shape):
    if ".feed_forward.routed_experts." not in name or local_shape[1:] != global_shape[1:]:
        raise ValueError(f"Incompatible checkpoint shape for {name}")
    projection = name.split(".lora_", 1)[0]
    for part in model.model:
        try:
            module = part.get_submodule(projection)
        except AttributeError:
            continue
        mesh = getattr(module, "expert_mesh", None)
        if mesh is None:
            routed = part.get_submodule(projection.rsplit(".", 1)[0])
            mesh = getattr(getattr(routed, "token_dispatcher", None), "ep_mesh", None)
        if mesh is not None and local_shape[0] * mesh.size() == global_shape[0]:
            return local_shape[0] * mesh.get_local_rank()
    raise ValueError(f"Expected an evenly divided expert axis on the configured EP mesh for {name}")


def _validate_optimizer_groups(container, optimizer):
    for opt in container:
        for group in opt.param_groups:
            fqns = group["param_names"]
            for field in group.keys() - {"params", "param_names", "capturable"}:
                values = [optimizer[f"param_groups.{name}.{field}"] for name in fqns]
                if values and any(value != values[0] for value in values[1:]):
                    raise ValueError(f"Legacy {field} differs within a target optimizer group")


def restore_legacy_states(states, reader, *, process_group=None, load_base=None):
    """Read mapped tensor views and reject unrepresentable groups or mismatched input order."""
    metadata = reader.read_metadata().state_dict_metadata
    progress_keys = {
        DATALOADER: {"cursor", "order_hash", "dp_world_size"},
        TRAIN_STATE: {"step", "ntokens_seen"},
        LR_SCHEDULER: {"last_epoch"},
    }
    if set(states) != {MODEL, OPTIMIZER, *progress_keys}:
        raise ValueError(
            "Legacy continuation requires the model, FP32 optimizer, scheduler, training state and dataloader"
        )
    progress = {}
    for key, fields in progress_keys.items():
        current = states[key].state_dict()
        if fields != set(current):
            raise ValueError(f"Legacy {key} requires state fields {sorted(fields)}")
        progress.update({f"{key}.{field}": value for field, value in current.items()})
    scalars = progress.copy()
    model = {n: v for n, v in states[MODEL].state_dict().items() if is_lora_parameter(n)}
    names = {n: source_names(n) for n in model}
    source_adapters = set(chain.from_iterable(names.values()))
    if source_adapters != {k for k in metadata if k.startswith("layers.") and "lora" in k}:
        raise ValueError("Legacy and target LoRA module sets differ")
    optimizer = states[OPTIMIZER].state_dict()
    tensors = {}
    scalar_destinations = []
    starts = {}

    layouts = {}

    def add_tensor(name, value, sources):
        views = source_views(name, value, sources)
        for key, source, view in zip(sources, names[name], views, strict=True):
            entry = metadata.get(key)
            if not isinstance(entry, TensorStorageMetadata) or entry.properties.dtype != view.dtype:
                raise ValueError(f"Incompatible checkpoint shape or dtype for {key}")
            local = view.to_local() if isinstance(view, DTensor) else view
            if key == source:
                offsets = [0] * view.ndim
                if isinstance(view, DTensor):
                    (chunk,) = view.__create_chunk_list__()
                    offsets = list(chunk.offsets)
                if entry.size != view.shape:
                    offsets[0] += _expert_start(states[MODEL], name, view.shape, entry.size)
                layouts[source] = (torch.Size(offsets), local.shape, entry.size)
            offsets, size, global_size = layouts[source]
            if local.shape != size or entry.size != global_size:
                raise ValueError(f"Optimizer shard differs from its model shard for {key}")
            if size != entry.size:
                starts[key] = offsets
            tensors[key] = local
            if len(sources) == 2:
                base = value.to_local() if hasattr(value, "to_local") else value
                if local.untyped_storage().data_ptr() != base.untyped_storage().data_ptr():
                    raise ValueError(f"Legacy routed B requires a shard-local gate/up axis for {key}")

    for name, value in model.items():
        add_tensor(name, value, names[name])
    for key, value in optimizer.items():
        category, tail = key.split(".", 1)
        name, field = tail.rsplit(".", 1)
        sources = tuple(f"{OPTIMIZER}.{category}.{s}.{field}" for s in names[name])
        if category == "state" and field in {"fp32_master", "exp_avg", "exp_avg_sq"}:
            add_tensor(name, value, sources)
        elif category == "param_groups" or (category == "state" and field == "step"):
            for source in sources:
                scalars[source] = value.clone() if isinstance(value, torch.Tensor) else value
            scalar_destinations.append((key, sources))
        else:
            raise ValueError(f"Unsupported optimizer field {key}")
    if {k for k in metadata if k.startswith("optimizer.state.")} != {
        k for k in tensors | scalars if k.startswith("optimizer.state.")
    }:
        raise ValueError("Legacy and target FP32 optimizer states differ")
    if missing := scalars.keys() - metadata.keys():
        raise ValueError(f"Missing legacy checkpoint field {min(missing)}")
    dcp.load(scalars, storage_reader=reader, process_group=process_group)
    for field in ("order_hash", "dp_world_size"):
        key = f"{DATALOADER}.{field}"
        if scalars[key] != progress[key]:
            raise ValueError(f"Legacy dataloader {field} differs from the configured input")
    for key, sources in scalar_destinations:
        value = scalars[sources[0]]
        if any(scalars[s] != value for s in sources[1:]):
            raise ValueError(f"Cannot fuse unequal optimizer fields for {key}")
        optimizer[key] = value
    _validate_optimizer_groups(states[OPTIMIZER], optimizer)
    planner = _ExpertShardPlanner(starts)
    planner.set_up_planner(tensors, reader.read_metadata(), is_coordinator=False)
    planner.create_local_plan()
    if load_base is not None:
        load_base()
    dcp.load(tensors, storage_reader=reader, planner=planner, process_group=process_group)
    states[MODEL].load_state_dict(model)
    states[OPTIMIZER].load_state_dict(optimizer)
    for key, fields in progress_keys.items():
        states[key].load_state_dict({field: scalars[f"{key}.{field}"] for field in fields})


class LegacyPackedCheckpoint(PackedExpertCheckpoint):
    @dataclass(kw_only=True, slots=True)
    class Config(PackedExpertCheckpoint.Config):
        pass

    def _validate_native_resume(self, saved_keys):
        if "layers.0.moe.routed_experts.inner_experts.w13_lora_a" in saved_keys:
            expected = {
                source
                for name in self.states[MODEL].state_dict()
                if is_lora_parameter(name)
                for source in source_names(name)
            }
            if expected != {key for key in saved_keys if key.startswith("layers.") and "lora" in key}:
                raise ValueError("Legacy and target LoRA module sets differ")
            return
        super()._validate_native_resume(saved_keys)

    def _load_checkpoint(self, states, checkpoint_id, *, from_hf: bool, from_quantized: bool) -> None:
        if not from_hf and MODEL in states and checkpoint_id != self.initial_load_path:
            reader = dcp.FileSystemReader(checkpoint_id)
            if "layers.0.moe.routed_experts.inner_experts.w13_lora_a" in reader.read_metadata().state_dict_metadata:
                if not self.initial_load_path or not self.initial_load_in_hf:
                    raise ValueError("Legacy packed continuation requires the matching frozen HF base")
                self._verify_load_source(checkpoint_id)
                self._verify_load_source(self.initial_load_path)
                restore_legacy_states(
                    states,
                    reader,
                    process_group=getattr(self, "_metadata_pg", None),
                    load_base=lambda: self._load_hf_base(
                        states[MODEL], self.initial_load_path, from_quantized=self.initial_load_in_hf_quantized
                    ),
                )
                return
        super()._load_checkpoint(states, checkpoint_id, from_hf=from_hf, from_quantized=from_quantized)
