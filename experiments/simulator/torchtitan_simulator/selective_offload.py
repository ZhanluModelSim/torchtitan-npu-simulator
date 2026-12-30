"""Explicit activation policy resolved through native AC/saved-tensor facts.

The policy has three actions:

- ``offload``: native SAC saves the tensor and the activation-transfer plan
  models a D2H/H2D round trip.
- ``retain``: native SAC saves the tensor and it stays resident.
- ``recompute``: native SAC does not save the tensor.

Occurrence numbers are 1-based within each activation layer and count forward
dispatches of ``op``. A rule without ``layer`` matches every layer; a rule
without ``occurrences`` matches every occurrence.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_ACTIONS = frozenset({"offload", "retain", "recompute"})


@dataclass(frozen=True, slots=True)
class ActivationPolicyRule:
    action: str
    op: str
    layer: str | None = None
    occurrences: tuple[int, ...] | None = None

    def matches(self, layer: str, op: str, occurrence: int) -> bool:
        return (
            (self.layer is None or self.layer == layer)
            and (self.op == "*" or self.op == op)
            and (self.occurrences is None or occurrence in self.occurrences)
        )


def normalize_op_type(value: Any) -> str:
    if isinstance(value, str):
        return value
    return str(value)


def parse_activation_policy(value: Mapping[str, Any] | None) -> tuple[ActivationPolicyRule, ...]:
    if value is None:
        return ()
    if not isinstance(value, Mapping):
        raise ValueError("Expected an activation policy object")
    for flag in ("profile", "strict"):
        if flag in value and type(value[flag]) is not bool:
            raise ValueError(f"Expected a boolean {flag}")
    if (value.get("profile") or value.get("strict")) and set(value) - {"profile", "strict", "actions"}:
        raise ValueError("Unknown strict activation policy field")
    actions = value.get("actions")
    if actions is None:
        raise ValueError("activation policy must contain an 'actions' list")
    if not isinstance(actions, list):
        raise ValueError("activation policy 'actions' must be a list")
    rules: list[ActivationPolicyRule] = []
    for index, item in enumerate(actions):
        if not isinstance(item, Mapping):
            raise ValueError(f"activation policy action {index} must be a mapping")
        if value.get("strict") and set(item) != {"action", "layer", "op", "occurrences"}:
            raise ValueError("Strict rules require action, layer, op and occurrences")
        action = item.get("action")
        if action not in _ACTIONS:
            raise ValueError(f"activation policy action {index} must be one of {sorted(_ACTIONS)}")
        op = item.get("op")
        if not isinstance(op, str) or not op:
            raise ValueError(f"activation policy action {index} requires an op")
        layer = item.get("layer")
        if layer is not None and not isinstance(layer, str):
            raise ValueError(f"activation policy action {index} layer must be a string")
        occurrences = item.get("occurrences")
        if occurrences is None:
            parsed_occurrences = None
        elif isinstance(occurrences, int) and not isinstance(occurrences, bool):
            parsed_occurrences = (occurrences,)
        elif isinstance(occurrences, list) and all(
            isinstance(number, int) and not isinstance(number, bool) for number in occurrences
        ):
            parsed_occurrences = tuple(occurrences)
        else:
            raise ValueError(f"activation policy action {index} occurrences must be positive integers")
        if parsed_occurrences is not None and (
            not parsed_occurrences or any(number < 1 for number in parsed_occurrences)
        ):
            raise ValueError(f"activation policy action {index} occurrences must be positive integers")
        rules.append(ActivationPolicyRule(action, op, layer, parsed_occurrences))
    return tuple(rules)


def activation_occurrence(
    events: list[Any],
    *,
    layer: str,
    op: str,
    seq_idx: int,
) -> int:
    """Return the 1-based forward dispatch occurrence within ``layer``."""
    from torchtitan_simulator.memory.layer_scope import activation_layer_scope

    return sum(
        1
        for event in events
        if event.phase == "forward"
        and event.seq_idx <= seq_idx
        and event.raw_op_type == op
        and activation_layer_scope(event.module_path) == layer
    )


def activation_action(
    rules: tuple[ActivationPolicyRule, ...],
    *,
    layer: str,
    op: str,
    occurrence: int,
) -> str | None:
    for rule in rules:
        if rule.matches(layer, op, occurrence):
            return rule.action
    return None


def strict_actions(value: Mapping[str, Any]) -> dict[tuple[str, str, int], str] | None:
    if not value.get("strict"):
        return None
    result = {}
    for rule in parse_activation_policy(value):
        if not rule.layer or rule.op == "*" or not rule.occurrences:
            raise ValueError("Strict SAC requires explicit layer, operator and occurrences")
        for index in rule.occurrences:
            key = (rule.layer, rule.op, index)
            if key in result:
                raise ValueError(f"Duplicate SAC rule: {key}")
            result[key] = rule.action
    if not result:
        raise ValueError("Strict SAC requires a nonempty plan")
    return result
