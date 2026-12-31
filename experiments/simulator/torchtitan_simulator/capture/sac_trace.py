"""Per-call native SAC identities and observed cache reads for one measured step."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

Key = tuple[str, str, int]


@dataclass
class SacTrace:
    rows: dict[Key, dict[str, Any]] = field(default_factory=dict)
    pending: Key | None = None
    reads: dict[Key, int] = field(default_factory=dict)
    hits: set[Key] = field(default_factory=set)
    placement: dict[str, str] = field(default_factory=dict)

    def dispatch(self, key: Key, action: str, event: Any) -> None:
        if key in self.rows:
            raise ValueError(f"Repeated SAC identity {key}; shared checkpoint blocks require invocation IDs")
        layer, op, index = key
        valid = event is not None and event.raw_op_type == op and event.execution_kind == "original_forward"
        outputs = event.outputs if valid else ()
        # Only independent, new tensor outputs can move as a unit. Views,
        # writes and distributed control operations must retain native semantics.
        inputs = {ref.storage_key for ref in event.inputs} if valid else set()
        eligible = bool(
            outputs
            and len({ref.storage_key for ref in outputs}) == len(outputs)
            and not event.mutated_storage_keys
            and not op.startswith(("_c10d", "c10d."))
            and all(
                ref.storage_key
                and ref.storage_key not in inputs
                and ref.num_bytes > 0
                and ref.num_bytes == ref.storage_bytes
                for ref in outputs
            )
        )
        if action != "recompute" and not eligible:
            raise ValueError(f"SAC output cannot be placed independently: {key}")
        if action != "recompute":
            for ref in outputs:
                if ref.storage_key in self.placement:
                    raise ValueError(f"Aliased SAC outputs: {key}")
                self.placement[ref.storage_key] = action
        self.rows[key] = dict(
            layer=layer,
            op=op,
            occurrence=index,
            action=action,
            forward_id=event.op_id if valid else None,
            eligible=eligible,
            outputs=[
                dict(index=n, shape=list(ref.shape), dtype=ref.dtype, bytes=ref.num_bytes)
                for n, ref in enumerate(outputs)
            ],
            bytes=sum(ref.num_bytes for ref in outputs),
        )
        self.pending = key

    def finish(self, memory: Any, expected: set[Key] | None) -> list[dict[str, Any]]:
        if not self.rows or (expected is not None and set(self.rows) != expected):
            raise ValueError("SAC policy does not match the captured forward instance set")
        events = memory.raw_events
        by_id = {e.op_id: e for e in events}
        saved = {s.storage_key for s in memory.autograd_saved_tensors if s.phase == "forward"}
        moved = {t.tensor_id for t in memory._activation_prefetch_records()}
        shipped = {t.storage_key for t in memory.tensor_lifetimes if t.tensor_id in moved}
        mutated = {s for e in events for s in e.mutated_storage_keys}
        excluded = mutated | saved | shipped
        for key, row in self.rows.items():
            event = by_id.get(row["forward_id"])
            storage = {ref.storage_key for ref in event.outputs} if event else set()
            index = self.reads.get(key)
            back = events[index] if index is not None and index < len(events) else None
            hit = key in self.hits
            recomputed = bool(not hit and back and back.raw_op_type == key[1] and back.execution_kind == "recompute")
            row.update(
                transfer_verified=bool(storage and storage <= shipped),
                saved_verified=bool(storage and storage <= saved),
                cache_hit=hit,
                recompute_id=back.op_id if recomputed else None,
                cache_read=index is not None,
            )
            if row["action"] == "recompute":
                if hit or (expected is not None and not recomputed):
                    raise ValueError(f"Missing native SAC replay for {key}")
                row["eligible"] &= recomputed and not bool(storage & excluded)
            elif (
                not hit
                or not storage <= saved
                or (storage & shipped) != (storage if row["action"] == "offload" else set())
            ):
                raise ValueError(
                    f"SAC cache or transfer mismatch {key}: hit={hit} saved={storage <= saved} "
                    f"shipped={bool(storage & shipped)}"
                )
        return list(self.rows.values())


active_trace: ContextVar[SacTrace | None] = ContextVar("native_sac_trace", default=None)

warming_up: ContextVar[bool] = ContextVar("native_sac_warmup", default=False)


@contextmanager
def sac_warmup_scope():
    """Lazy initialization may dispatch extra ops before the measured step."""
    token = warming_up.set(True)
    try:
        yield
    finally:
        warming_up.reset(token)
