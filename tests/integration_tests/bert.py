# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""BERT launch, checkpoint transfer and validation with offline fixtures."""

import json
import sys
from pathlib import Path

from tests.integration_tests import OverrideDefinitions


def build_bert_test_list() -> list[OverrideDefinitions]:
    return [
        OverrideDefinitions(
            test_name=f"bert_base_squad_{version}" + ("_w8a8" if quantized else ""),
            test_descr=f"BERT Base SQuAD {version} {'W8A8' if quantized else 'BF16'} eager",
            ngpu=1,
            env_vars={
                "CONFIG": f"bert_base_squad_{version}",
                "BERT_QUANTIZED_TRAINING": "1" if quantized else "0",
                "BERT_QUANTIZATION_RECIPE": "W8A8_INT" if quantized else "",
                "BERT_EAGER": "1",
            },
            train_script="tests/integration_tests/bert_train.sh",
            check_loss=False,
        )
        for version, quantized in (("v1", False), ("v2", True))
    ]


def _write_assets(root: Path, *, qa: bool) -> None:
    import torch
    from transformers import BertConfig, BertForQuestionAnswering, BertModel

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "alpha", "beta", "what", "follows", "train", "dev", "?"]
    (root / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    (root / "tokenizer_config.json").write_text('{"do_lower_case": true}', encoding="utf-8")
    config = BertConfig(vocab_size=len(vocab))
    torch.manual_seed(42)
    model = BertForQuestionAnswering(config) if qa else BertModel(config)
    model.to(torch.bfloat16).save_pretrained(root)


def _write_squad(path: Path, split: str, version: str) -> None:
    context = f"{split} alpha beta"
    questions = [
        {
            "id": f"{split}-q1",
            "question": f"what follows {split} alpha?",
            "answers": [{"text": "beta", "answer_start": context.index("beta")}],
        }
    ]
    if version == "v2":
        questions.append({"id": f"{split}-q2", "question": "where is the film?", "is_impossible": True, "answers": []})
    path.write_text(
        json.dumps(
            {
                "version": "2.0" if version == "v2" else "1.1",
                "data": [{"title": "fixture", "paragraphs": [{"context": context, "qas": questions}]}],
            }
        ),
        encoding="utf-8",
    )


def _verify(root: Path, version: str, steps: list[int]) -> None:
    from tests.integration_tests.loss_compare import extract_losses_from_tensorboard, extract_scalar_from_tensorboard

    losses = extract_losses_from_tensorboard(root, "tb")
    counts = extract_scalar_from_tensorboard(root, "tb", "validation_metrics/examples")
    exact_match = extract_scalar_from_tensorboard(root, "tb", "validation_metrics/exact_match")
    f1 = extract_scalar_from_tensorboard(root, "tb", "validation_metrics/f1")
    if (
        set(losses) != set(steps)
        or counts != dict.fromkeys(steps, 2 if version == "v2" else 1)
        or set(exact_match) != set(steps)
        or set(f1) != set(steps)
    ):
        raise ValueError(
            f"Unexpected SQuAD metrics: loss={losses}, examples={counts}, exact_match={exact_match}, f1={f1}"
        )
    # The v2 case forces null predictions for one answerable and one impossible question.
    if version == "v2" and any(exact_match[step] != 50 or f1[step] != 50 for step in steps):
        raise ValueError(f"Expected 50% EM and F1 for all-null predictions, got {exact_match}, {f1}")


def _verify_ffn_update(root: Path, assets: Path) -> None:
    import torch
    import torch.distributed.checkpoint as dcp
    from safetensors import safe_open
    from torchao_npu.wrapper_tensors.int8_wrapper_tensor import Int8TrainingWeightWrapperTensor  # noqa: F401

    key = "bert.encoder.layer.0.intermediate.dense.weight"
    with safe_open(assets / "model.safetensors", framework="pt", device="cpu") as weights:
        initial = weights.get_tensor(key).float()
    state = {key: torch.empty_like(initial)}
    dcp.load(state, checkpoint_id=root / "checkpoint/step-1", no_dist=True)
    trained = state[key]
    # Weight decay alone cannot increase the magnitude of an initially finite weight.
    if not torch.isfinite(trained).all() or not (trained.abs() > initial.abs()).any():
        raise AssertionError("The first W8A8 update must change the FFN projection beyond weight decay")


def _compare_resume(baseline: Path, resumed: Path) -> None:
    import torch
    import torch.distributed.checkpoint as dcp

    from tests.integration_tests.loss_compare import TB_LOSS_TAG, extract_scalar_from_tensorboard

    for tag in (TB_LOSS_TAG, "grad_norm"):
        original = extract_scalar_from_tensorboard(baseline, "tb", tag)
        restored = extract_scalar_from_tensorboard(resumed, "tb", tag)
        if restored != {2: original[2]}:
            raise AssertionError(f"Step 2 {tag} differs: continuous={original[2]}, resumed={restored}")

    def weights(root, step, *, head_only=False):
        reader = dcp.FileSystemReader(root / "checkpoint" / f"step-{step}")
        metadata = reader.read_metadata().state_dict_metadata
        state = {
            name: torch.empty(entry.size, dtype=entry.properties.dtype)
            for name, entry in metadata.items()
            if name == "qa_outputs.weight" or (not head_only and name.startswith(("bert.", "qa_outputs.")))
        }
        dcp.load(state, storage_reader=reader, no_dist=True)
        return state

    expected = weights(baseline, 2)
    previous = weights(baseline, 1, head_only=True)
    if torch.equal(previous["qa_outputs.weight"], expected["qa_outputs.weight"]):
        raise AssertionError("Step 2 did not update the QA head")
    torch.testing.assert_close(weights(resumed, 2), expected, atol=0, rtol=0)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        _write_assets(Path(sys.argv[2]), qa=sys.argv[3] == "qa")
    elif sys.argv[1] == "write-squad":
        _write_squad(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "verify":
        _verify(Path(sys.argv[2]), sys.argv[3], list(map(int, sys.argv[4].split(","))))
    elif sys.argv[1] == "verify-ffn-update":
        _verify_ffn_update(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "compare-resume":
        _compare_resume(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit(f"Unknown BERT integration action: {sys.argv[1]}")
