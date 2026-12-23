# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Declarative name rules for loading, quantization, and frozen-weight recovery.

These rules identify source tensors: quantization targets/exclusions, vision and
MTP names, and DCP training-state entries. The written artifact -- its names,
dtypes, description entries, and loadability checks -- lives in
``vllm_export_contract``.

Quantization filters match adapter-output tensor names, not model-config paths.
"""

import argparse
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

# Quantization targets.

# Select DeepSeek attention and shared-expert Linear weights by logical-name suffix.
DEEPSEEK_V4_DENSE_WEIGHT_SUFFIXES = (
    ".attn.wq_a.weight",
    ".attn.wq_b.weight",
    ".attn.wkv.weight",
    ".attn.wo_a.weight",
    ".attn.wo_b.weight",
    ".attn.indexer.wq_b.weight",
    ".ffn.shared_experts.w1.weight",
    ".ffn.shared_experts.w2.weight",
    ".ffn.shared_experts.w3.weight",
)
# V4.1 adds the Engram context-gate value projection. The model applies it with
# ``F.linear`` over the fetched memory, and the serving checkpoint stores it
# MXFP8 like every other Linear; the elementwise gate parameters stay dense.
DEEPSEEK_V41_SERVING_ONLY_DENSE_WEIGHT_SUFFIXES = (".engram.wkv.weight",)
DEEPSEEK_V41_DENSE_WEIGHT_SUFFIXES = (
    *DEEPSEEK_V4_DENSE_WEIGHT_SUFFIXES,
    *DEEPSEEK_V41_SERVING_ONLY_DENSE_WEIGHT_SUFFIXES,
)
# Select Qwen3.5 attention and dense MLP Linear weights by HF-name suffix.
QWEN35_DENSE_WEIGHT_SUFFIXES = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)
_QWEN35_CONFIG_TO_HF_WEIGHT_SUFFIXES = (
    (".attention.wq", ".self_attn.q_proj.weight"),
    (".attention.wk", ".self_attn.k_proj.weight"),
    (".attention.wv", ".self_attn.v_proj.weight"),
    (".attention.wo", ".self_attn.o_proj.weight"),
    (".delta_net.in_proj_q", ".linear_attn.in_proj_qkv.weight"),
    (".delta_net.in_proj_k", ".linear_attn.in_proj_qkv.weight"),
    (".delta_net.in_proj_v", ".linear_attn.in_proj_qkv.weight"),
    (".delta_net.in_proj_z", ".linear_attn.in_proj_z.weight"),
    (".delta_net.out_proj", ".linear_attn.out_proj.weight"),
    (".feed_forward.w1", ".mlp.gate_proj.weight"),
    (".feed_forward.w2", ".mlp.down_proj.weight"),
    (".feed_forward.w3", ".mlp.up_proj.weight"),
)
_QWEN35_FUSED_DELTA_QKV_HF_SUFFIX = ".linear_attn.in_proj_qkv.weight"
_QWEN35_DELTA_QKV_CONFIG_PARTS = {
    ".delta_net.in_proj_q": "q",
    ".delta_net.in_proj_k": "k",
    ".delta_net.in_proj_v": "v",
}


def parse_fqn_list(text: str) -> list[str]:
    """Parse CLI suffixes; an empty string explicitly disables a bucket."""
    if not text.strip():
        return []
    patterns = [item.strip() for item in text.split(",")]
    if any(not item for item in patterns):
        raise argparse.ArgumentTypeError("expected comma-separated non-empty FQN suffixes")
    return patterns


def _strip_pattern(pattern: str, *, field: str) -> str:
    stripped = pattern.strip()
    if not stripped:
        raise ValueError(f"{field} contains an empty pattern; list dotted FQN suffixes only")
    return stripped


def _hf_suffix_for_pattern(pattern: str, *, field: str) -> str:
    """Translate one training-side suffix pattern to its exported HF weight suffix.

    Accepts either the config-tree spelling (``feed_forward.w1``,
    ``layers.3.attention.wq``) or the exported HF spelling
    (``mlp.gate_proj.weight``), so an ``--extension.quantization.w4a8-fqns``
    value can be copied verbatim into the export command. Any leading layer
    scope is preserved, so ``layers.3.feed_forward.w1`` only selects layer 3.
    """
    dotted = "." + pattern.lstrip(".")
    for config_suffix, hf_suffix in _QWEN35_CONFIG_TO_HF_WEIGHT_SUFFIXES:
        if dotted.endswith(config_suffix):
            return dotted[: -len(config_suffix)] + hf_suffix
    for hf_suffix in QWEN35_DENSE_WEIGHT_SUFFIXES:
        if dotted.endswith(hf_suffix):
            return dotted
    raise ValueError(
        f"{field} pattern {pattern!r} does not name a Qwen3.5 dense projection; expected a "
        "config-tree suffix such as 'feed_forward.w1' / 'attention.wq' / 'delta_net.out_proj' "
        "or an HF weight suffix such as 'mlp.gate_proj.weight' / 'self_attn.q_proj.weight'."
    )


def qwen35_hf_weight_suffixes(patterns: Sequence[str], *, field: str) -> tuple[str, ...]:
    """Translate a mixed-precision FQN list into deduplicated HF weight suffixes.

    ``to_hf`` fuses GatedDeltaNet's ``in_proj_q``/``in_proj_k``/``in_proj_v``
    into one ``linear_attn.in_proj_qkv.weight`` tensor, so selecting only some of
    the three cannot be expressed in the exported checkpoint; that is rejected
    here instead of silently quantizing the fused tensor.
    """
    hf_suffixes: list[str] = []
    delta_parts: dict[str, set[str]] = {}
    for raw in patterns:
        pattern = _strip_pattern(raw, field=field)
        dotted = "." + pattern.lstrip(".")
        for config_suffix, part in _QWEN35_DELTA_QKV_CONFIG_PARTS.items():
            if dotted.endswith(config_suffix):
                scope = dotted[: -len(config_suffix)]
                delta_parts.setdefault(scope, set()).add(part)
                break
        hf_suffix = _hf_suffix_for_pattern(pattern, field=field)
        if hf_suffix not in hf_suffixes:
            hf_suffixes.append(hf_suffix)
    for scope, parts in delta_parts.items():
        missing = sorted({"q", "k", "v"} - parts)
        if missing:
            layer = scope.lstrip(".") or "all layers"
            raise ValueError(
                f"{field} selects only {sorted(parts)} of GatedDeltaNet's q/k/v projections "
                f"({layer}); the HF checkpoint fuses them into one "
                f"'{_QWEN35_FUSED_DELTA_QKV_HF_SUFFIX}' weight, so select all three or none."
            )
    return tuple(hf_suffixes)


# Select DeepSeek routed-expert w1/w2/w3 weights; fused w13 is split before matching.
ROUTED_WEIGHT_PATTERN = r".*\.ffn\.experts\.\d+\.w[123]\.weight"


@dataclass(frozen=True)
class QuantizationExportRule:
    """HF-name filters needed to quantize one exported model family."""

    dense_weight_suffixes: tuple[str, ...]
    dense_filter_key: str
    routed_weight_pattern: str | None = ROUTED_WEIGHT_PATTERN
    routed_filter_key: str | None = "routed_expert"
    # Training-namespace templates that ``to_hf`` fuses into one HF tensor.
    # Training quantizes the split projections separately, so replay applies
    # their shared config to the fused export weight.
    fused_hf_fqns: dict[str, str] = field(default_factory=dict)
    # Dense suffixes the serving format quantizes although training leaves the
    # parameter unwrapped (it is a bare ``nn.Parameter``, not a Linear). Replay
    # reuses the dense config so the artifact matches a recipe-based export.
    serving_only_dense_weight_suffixes: tuple[str, ...] = ()


# ``to_hf`` concatenates the split GatedDeltaNet projections into one HF
# ``in_proj_qkv`` tensor; replay maps each split FQN back to that fused name.
_QWEN35_FUSED_HF_FQNS = {
    f"layers.{{}}.attn.in_proj_{projection}.weight": ("model.language_model.layers.{}.linear_attn.in_proj_qkv.weight")
    for projection in ("q", "k", "v")
}


# Keep model-specific naming in one registry.  Adding a model should require a
# new entry here and a recipe/filter-key declaration in the adaptor config, not
# another conditional branch in the exporter.
QUANTIZATION_EXPORT_RULES: dict[str, QuantizationExportRule] = {
    "deepseek_v4": QuantizationExportRule(DEEPSEEK_V4_DENSE_WEIGHT_SUFFIXES, dense_filter_key="dense"),
    "deepseek_v4_1": QuantizationExportRule(
        DEEPSEEK_V41_DENSE_WEIGHT_SUFFIXES,
        dense_filter_key="dense",
        serving_only_dense_weight_suffixes=DEEPSEEK_V41_SERVING_ONLY_DENSE_WEIGHT_SUFFIXES,
    ),
    "qwen3_5": QuantizationExportRule(
        QWEN35_DENSE_WEIGHT_SUFFIXES,
        dense_filter_key="dense_model",
        routed_weight_pattern=None,
        routed_filter_key=None,
        fused_hf_fqns=_QWEN35_FUSED_HF_FQNS,
    ),
}


def get_quantization_export_rule(model_name: str) -> QuantizationExportRule:
    """Return the HF-name quantization rule for a canonical model name."""
    rule = QUANTIZATION_EXPORT_RULES.get(model_name)
    if rule is None:
        raise ValueError(
            f"unsupported quantized model {model_name!r}; expected one of {tuple(QUANTIZATION_EXPORT_RULES)}"
        )
    return rule


# Quantization exclusions and frozen-weight recovery.

# Vision tower and aligner names, in local and HF spellings. The marker vectors are
# listed separately: a checkpoint carrying only markers is not a complete tower.
VISION_TOWER_PREFIXES = (
    "model.visual.",
    "model.visual_merger.",
    "visual.",
    "vision.",
    "vision_encoder.",
    "aligner.",
)
# V4.1 release checkpoints spell the frozen marker vectors as bare top-level names.
VISION_MARKER_NAMES = ("image_start", "image_end", "image_newline")
# Local namespace of the same marker vectors.
IMAGE_MARKER_PREFIX = "image_marker_embeddings."
# Skip vision quantization and select original HF vision weights for restoration;
# also allow extra vision entries during DCP validation. This is the widest set:
# the tower check deliberately drops the marker entries again (``has_vision_tower``).
VISION_PREFIXES = (*VISION_TOWER_PREFIXES, IMAGE_MARKER_PREFIX, *VISION_MARKER_NAMES)
# Vision-owned routing bias that lives in the language layers' HF namespace. A
# text-only flavor builds no such parameter, but vLLM Ascend builds one per MoE
# layer whenever the served model has a vision tower.
VISION_BIAS_RE = re.compile(r"^layers\.\d+\.ffn\.gate\.bias_vl$")
# Skip MTP quantization even when its weights match the target suffixes.
MTP_PREFIXES = ("mtp.", "mtp_layers.", "mtp.layers.", "model.mtp.")


# DCP load validation.

# Allow these frozen vision weights to be absent from the training checkpoint.
LOCAL_VISION_PREFIXES = ("vision_encoder.", "image_marker_embeddings.")


# Expert layout.

# Extract layer, expert, and projection IDs for DeepSeek expert validation and w13 splitting.
EXPERT_FQN_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.w(13|[123])\.weight$")
