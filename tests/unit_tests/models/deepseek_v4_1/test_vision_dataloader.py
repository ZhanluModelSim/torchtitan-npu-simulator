# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The image-conditioned caption loader: protocol, alignment, packing and resume.

The text-pipeline loader contracts live in ``test_text_dataloader``; what is here is what
only the vision path has -- the image protocol, the per-document alignment of an image
document, and the packing that carries the visual items along.
"""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torchtitan.components.tokenizer import HuggingFaceTokenizer

from torchtitan_npu.models.deepseek_v4_1.vision.data import IMAGE_END, IMAGE_START, ImagePatchProcessor
from torchtitan_npu.models.deepseek_v4_1.vision.dataloader import DeepSeekV41DataLoader

ASSETS = Path(__file__).resolve().parents[3] / "assets"


@pytest.fixture(scope="module")
def tokenizer():
    return HuggingFaceTokenizer(tokenizer_path=str(ASSETS / "deepseek_v3"))


def _loader(tokenizer, *, rank=0, world=1, packing=0, infinite=False, alignment=2, batch_size=1):
    return DeepSeekV41DataLoader.Config(
        dataset="cc12m-test",
        dataset_path=str(ASSETS / "cc12m_test"),
        packing_buffer_size=packing,
        infinite=infinite,
        per_doc_alignment=alignment,
    ).build(tokenizer=tokenizer, dp_rank=rank, dp_world_size=world, seq_len=512, local_batch_size=batch_size)


def _captions(loader):
    return [tuple(labels[labels != -100].tolist()) for _, labels in loader]


def test_packed_images_supervision_and_positions(tokenizer):
    unpacked = _captions(_loader(tokenizer))
    loader = _loader(tokenizer, packing=4)
    iterator = iter(loader)
    first = next(iterator)
    assert loader.dataset._sample_idx == 4  # produce before EOF without an exact-length fit
    packed = [first, *iterator]
    assert len(packed) < len(unpacked)
    actual_captions = []
    for inputs, labels in packed:
        keys = ("input", "positions", "padding_mask", "token_types", "image_feature_indices")
        tokens, positions, padding_mask, types, indices = [inputs[k][0] for k in keys]
        assert padding_mask.dtype == torch.bool
        starts = (tokens == tokenizer.bos_id).nonzero().flatten().tolist()
        ends = (tokens == tokenizer.eos_id).nonzero().flatten().tolist()
        assert len(starts) == len(ends) == inputs["pixel_values"].shape[0]
        assert (types == IMAGE_START).sum() == (types == IMAGE_END).sum() == len(starts)
        assert torch.equal(indices[indices >= 0], torch.arange((indices >= 0).sum()))
        for start, end in zip(starts, ends, strict=True):
            doc_end = end + 1
            assert torch.equal(positions[start:doc_end], torch.arange(doc_end - start))
            assert (~padding_mask[start:doc_end]).all()
            actual_captions.append(tuple(labels[0, start:end][labels[0, start:end] != -100].tolist()))
            assert labels[0, end] == -100  # no cross-document BOS prediction
        assert (labels[0, :-1][types[1:] >= 0] == -100).all()
        mask = labels[0, :-1] != -100
        assert torch.equal(labels[0, :-1][mask], tokens[1:][mask])
        last_end = int(ends[-1])
        tail_start = last_end + 1
        assert (labels[0, last_end:] == -100).all()
        assert padding_mask[tail_start:].all()
    assert sorted(actual_captions) == sorted(unpacked)


def test_multi_row_batch_keeps_rows_independent(tokenizer):
    inputs, labels = next(iter(_loader(tokenizer, batch_size=2)))
    assert inputs["input"].shape == (2, 512)
    assert inputs["positions"].shape == (2, 512)
    assert inputs["padding_mask"].shape == (2, 512)
    assert inputs["padding_mask"].dtype == torch.bool
    assert inputs["token_types"].shape == (2, 512)
    assert inputs["image_feature_indices"].shape == (2, 512)
    assert labels.shape == (2, 512)
    for row in range(2):
        assert (inputs["token_types"][row] == IMAGE_START).sum() == (inputs["token_types"][row] == IMAGE_END).sum()
        assert (labels[row] != -100).any()
        # Each row keeps its own shifted targets, so a row boundary is never
        # supervised as an ``EOS -> BOS`` transition.
        assert labels[row, -1] == -100
    indices = inputs["image_feature_indices"]
    flat = indices[indices >= 0]
    assert torch.equal(flat, torch.arange(flat.numel()))


@pytest.mark.parametrize("consumed,batch_size,world,alignment", [(1, 1, 1, 2), (33, 1, 1, 2), (6, 2, 3, 512)])
def test_packed_loader_resume_pending_samples(tokenizer, consumed, batch_size, world, alignment):
    options = dict(packing=8, infinite=True, batch_size=batch_size, world=world, alignment=alignment)
    original = _loader(tokenizer, **options)
    iterator = iter(original)
    for _ in range(consumed):
        next(iterator)
    state = deepcopy(original.state_dict())
    restored = _loader(tokenizer, **options)
    restored.load_state_dict(state)
    resumed = iter(restored)
    # Restore buffered packs both in the first epoch and after all 32 source samples.
    for _ in range(5):
        expected, expected_labels = next(iterator)
        actual, actual_labels = next(resumed)
        assert torch.equal(actual_labels, expected_labels)
        assert actual.keys() == expected.keys()
        for key in expected:
            assert torch.equal(actual[key], expected[key]), key


def test_target_grid_fixed_oracle():
    processor = ImagePatchProcessor()
    expected = {
        (100, 100): (39, 39),
        (60, 1600): (201, 8),
        (1600, 60): (8, 201),
        (701, 1024): (74, 51),
        (555, 416): (34, 45),
    }
    for (width, height), grid in expected.items():
        assert processor.target_grid(height, width) == grid


def test_mm_sample_is_padded_to_the_alignment(tokenizer):
    """The multimodal sample parser rounds each document up to the alignment."""
    import tarfile

    from torchtitan_npu.models.deepseek_v4_1.vision.dataloader import _process_mm_sample

    with tarfile.open(ASSETS / "cc12m_test" / "cc12m-train-0000.tar") as tar:
        members = {name: tar.extractfile(name).read() for name in tar.getnames()}
    stems = sorted(name[:-4] for name in members if name.endswith(".txt"))
    # A sample whose token stream is odd, so the pad actually fires.
    for stem in stems:
        sample = {
            "jpg": members[f"{stem}.jpg"],
            "txt": members[f"{stem}.txt"].decode("utf-8", "replace").strip(),
        }
        unaligned = _process_mm_sample(dict(sample), tokenizer, per_doc_alignment=1)
        if int(unaligned["input_ids"].numel()) % 2:
            break
    else:
        pytest.skip("no odd-length document in the test tar")

    aligned = _process_mm_sample(dict(sample), tokenizer, per_doc_alignment=2)
    raw_len = int(unaligned["input_ids"].numel())
    # One pad, appended; the real ids are a prefix and the pad is unsupervised.
    assert int(aligned["input_ids"].numel()) == raw_len + 1
    assert aligned["input_ids"][:raw_len].tolist() == unaligned["input_ids"].tolist()
    assert (aligned["labels"][raw_len:] == -100).all()
    assert (~aligned["padding_mask"][:raw_len]).all()
    assert aligned["padding_mask"][raw_len:].all()
    # Positions keep running through the pad, so it stays inside its document.
    assert torch.equal(aligned["positions"], torch.arange(aligned["input_ids"].numel()))


def test_mm_loader_rejects_an_alignment_that_does_not_divide_seq_len(tokenizer):
    with pytest.raises(ValueError, match="per_doc_alignment"):
        _loader(tokenizer, alignment=3)
    with pytest.raises(ValueError, match="per_doc_alignment"):
        _loader(tokenizer, alignment=0)


def test_recipe_passes_the_model_alignment_to_the_loader():
    """The recipes derive the loader's per-document alignment from the model spec
    (the LCM of its compression ratios), so a packed document never straddles a
    pooled group."""
    from torchtitan_npu.models.deepseek_v4_1 import config_registry as cr

    trainer = cr.deepseek_v4_1_debugmodel_multimodal()
    assert trainer.dataloader.per_doc_alignment == cr._per_doc_alignment(trainer.model_spec) == 2
