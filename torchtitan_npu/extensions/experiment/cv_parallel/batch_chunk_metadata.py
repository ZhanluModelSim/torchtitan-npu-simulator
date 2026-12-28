# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Prebuild full and half-batch attention metadata for CV chunking."""

from dataclasses import dataclass
from typing import Any, cast

import torch
from torch.utils._pytree import SUPPORTED_NODES, register_dataclass

from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata
from torchtitan_npu.override.deepseek_v4.asc_metadata import AscV4Metadata

from . import _BATCH_CHUNK_PAIR_ATTR


@dataclass(kw_only=True, slots=True)
class BatchChunkAscV4Metadata(AscV4Metadata):
    batch_chunk_tensors: tuple[tuple[torch.Tensor, ...], ...] | None = None


if BatchChunkAscV4Metadata not in SUPPORTED_NODES:
    register_dataclass(
        BatchChunkAscV4Metadata,
        serialized_type_name=(f"{BatchChunkAscV4Metadata.__module__}.{BatchChunkAscV4Metadata.__name__}"),
    )


def _row_positions(cu_seqlens: torch.Tensor) -> torch.Tensor:
    """The row's document-relative positions (``[1, N]``), reconstructed from its grid.

    They are a function of the boundaries alone -- a document's positions restart at zero --
    so the metadata carries the grid and every consumer that needs the positions derives them
    instead of the entry storing a second copy of the row.
    """
    lengths = torch.diff(cu_seqlens)
    return (
        torch.arange(int(cu_seqlens[-1]), device=cu_seqlens.device) - torch.repeat_interleave(cu_seqlens[:-1], lengths)
    ).reshape(1, -1)


def _plain_batch_chunk_metadata(
    metadata: DeepSeekV4Metadata,
) -> tuple[DeepSeekV4Metadata, DeepSeekV4Metadata]:
    """Build two local plain-stream contracts at an aligned document boundary."""
    if metadata.xchg is not None:
        raise ValueError("batch chunk metadata does not support context parallelism")
    cu = metadata.swa_k.cu_seqlens
    cu_host = tuple(int(value) for value in cu.cpu().tolist())
    total_tokens = cu_host[-1]
    if total_tokens < 2 or total_tokens % 2:
        raise ValueError(f"batch chunk metadata requires an even positive token extent, got {total_tokens}")
    split_token = total_tokens // 2
    if split_token not in cu_host:
        raise ValueError(
            "batch chunk metadata requires documents not to cross the equal "
            f"batch boundary at token {split_token}; boundaries={cu_host}"
        )
    split_index = cu_host.index(split_token)
    # One entry is one geometry, so both chunks re-cut the same ratio's grid; the documents do
    # not cross the split, so each chunk is a whole number of pooling blocks again.
    ratio = metadata.ratio
    positions = _row_positions(cu)
    chunks = []
    for end_index, token_offset in ((split_index, 0), (len(cu_host) - 1, split_token)):
        # The chunk's boundaries are its positions' own: the split is a document boundary, and
        # each of its documents restarts at zero, which is where the builder reads them from.
        end_token = cu_host[end_index]
        local_positions = positions[..., token_offset:end_token]
        local_padding_mask = (
            None if metadata.padding_mask is None else metadata.padding_mask[..., token_offset:end_token]
        )
        chunks.append(DeepSeekV4Metadata.from_positions(local_positions, ratio, padding_mask=local_padding_mask))
    return cast(
        "tuple[DeepSeekV4Metadata, DeepSeekV4Metadata]",
        tuple(chunks),
    )


def _metadata_tensor_fields(
    metadata: AscV4Metadata,
) -> dict[str, torch.Tensor]:
    """Return tensor fields whose full/chunk values have identical roles.

    A tensor that several roles share (the query frame's boundaries *are* the row's, and the
    sliding-window frame's too) is tagged once, under the first role that names it: two tags on
    one object would leave whichever was written last.  The full batch and its chunks derive
    their frames the same way, so the surviving role is the same on both sides.
    """
    tensors: dict[str, torch.Tensor] = {}
    tagged: set[int] = set()

    def add(name: str, value: object) -> None:
        if isinstance(value, torch.Tensor) and id(value) not in tagged:
            tensors[name] = value
            tagged.add(id(value))

    # The kernel frames: the query's, the sliding window's and the compressed axis's.  Their
    # role names stay geometry-free on purpose: the full batch and its chunks carry the same
    # geometry, so the pairing is by role, and the ratio is part of the metadata, not the name.
    for frame_name in ("q", "swa_k", "cmp_k"):
        frame = getattr(metadata, frame_name)
        if frame is None:
            continue
        add(f"{frame_name}.cu_seqlens", frame.cu_seqlens)
        add(f"{frame_name}.seqused", frame.seqused)
        add(f"{frame_name}.residual", frame.residual)
    assert metadata.aicpu_metadata is not None, "batch chunk metadata requires the AscendC record tier"
    # The records are grouped by the kernel that reads them, one field per direction.
    for group_name in ("sparse_attn", "lightning_indexer"):
        group = getattr(metadata.aicpu_metadata, group_name)
        add(f"aicpu.{group_name}.fwd", group.fwd)
        add(f"aicpu.{group_name}.bwd", group.bwd)
    return tensors


def _tag_batch_chunk_metadata(
    full: AscV4Metadata,
    chunks: tuple[AscV4Metadata, AscV4Metadata],
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Tag and pack only tensor roles consumed by the full-batch graph.

    Vendor builders may produce additional optional tensors for a chunk's
    document layout. Select only full-batch roles so those extra tensors and
    data-dependent host fields cannot change the runtime pytree signature.
    """
    full_fields = _metadata_tensor_fields(full)
    chunk_fields = tuple(_metadata_tensor_fields(chunk) for chunk in chunks)
    missing_by_chunk = {
        chunk_id: sorted(set(full_fields) - set(fields))
        for chunk_id, fields in enumerate(chunk_fields)
        if set(full_fields) - set(fields)
    }
    if missing_by_chunk:
        raise RuntimeError(f"batch-chunk metadata is missing full-batch tensor roles: {missing_by_chunk}")
    for pair_id, full_tensor in full_fields.items():
        setattr(full_tensor, _BATCH_CHUNK_PAIR_ATTR, (pair_id, -1))
        for chunk_id, fields in enumerate(chunk_fields):
            setattr(
                fields[pair_id],
                _BATCH_CHUNK_PAIR_ATTR,
                (pair_id, chunk_id),
            )
    return cast(
        "tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]",
        tuple(tuple(fields[pair_id] for pair_id in full_fields) for fields in chunk_fields),
    )


def _batch_chunk_metadata(metadata: AscV4Metadata) -> BatchChunkAscV4Metadata:
    """Add the two batch chunks' records beside the full batch's.

    The fused core's own config built the full microbatch's metadata (upstream
    #4897); this re-cuts that contract at the equal batch boundary and rebuilds the
    local records from the geometry that rides on it.  A quantized selector's entry is
    refused: its records come from an operator this re-cut has no handle on, and it builds
    them with the fused builder alone rather than asking the entry to rebuild them.
    """
    if type(metadata) is not AscV4Metadata:
        raise TypeError(
            "batch chunk metadata cannot re-cut "
            f"{type(metadata).__name__}: this re-cut rebuilds only the fused entry's "
            "records; run without cv_parallel or with the BF16 fused selector."
        )
    first, second = _plain_batch_chunk_metadata(metadata)

    asc = metadata.aicpu_metadata
    if asc is None:
        raise ValueError("batch chunk metadata requires the fused entry's AI_CPU records")
    geometry = asc.geometry

    def doc_chunk_records(chunk: DeepSeekV4Metadata) -> AscV4Metadata:
        """This tier's records: the selector's and the attention's."""
        return AscV4Metadata.build_aicpu_metadata(chunk, geometry=geometry)

    chunks = (doc_chunk_records(first), doc_chunk_records(second))
    return BatchChunkAscV4Metadata(
        ratio=metadata.ratio,
        cu_seqlens=metadata.cu_seqlens,
        q=metadata.q,
        swa_k=metadata.swa_k,
        cmp_k=metadata.cmp_k,
        position_k=metadata.position_k,
        xchg=metadata.xchg,
        a3_workaround=metadata.a3_workaround,
        aicpu_metadata=metadata.aicpu_metadata,
        batch_chunk_tensors=_tag_batch_chunk_metadata(metadata, chunks),
    )


def chunk_attention_metadata(extra_kwargs: dict[str, Any]) -> None:
    """Re-cut this step's built entries into the full batch plus its two chunks, in place.

    The fused core's own config built one entry per geometry (upstream #4897); the
    re-cut is a property of this trainer's batch, so it happens at the step boundary,
    before anything traces or runs.  An entry that already carries the chunks passes
    through, so a boundary entered twice cannot cut the same entry twice.
    """
    metadata = extra_kwargs.get("attention_metadata")
    if not metadata:
        return
    for key, entry in cast("dict[object, AscV4Metadata]", metadata).items():
        if not isinstance(entry, BatchChunkAscV4Metadata):
            metadata[key] = _batch_chunk_metadata(entry)
