"""Whole-group residency contracts for one Meta training iteration."""

from __future__ import annotations

import torch

from torchtitan_simulator.capture.optimizer import _optimizer_owners


def validate_groups(policy):
    if not isinstance(policy, dict) or set(policy) != {"param", "grad", "optimizer", "parts"}:
        raise ValueError("Expected param, grad, optimizer and parts")
    if type(policy["parts"]) is not int or policy["parts"] < 1:
        raise ValueError("parts must be a positive integer")
    for name in ("param", "grad", "optimizer"):
        ids = policy[name]
        if ids == "all":
            continue
        if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids) or len(ids) != len(set(ids)):
            raise ValueError(f"Expected distinct nonnegative {name} group indices or all")


def selected(ids, count):
    if ids == "all":
        return set(range(count))
    if any(i >= count for i in ids):
        raise ValueError(f"Group index outside inventory of {count} groups")
    return set(ids)


def partition_adamw(step, parts):
    """Partition before scheduler construction and warmup. Preserve order and options."""
    if parts == 1:
        return
    owners = _optimizer_owners(step)
    if len(owners) != 1 or not isinstance(owners[0], torch.optim.AdamW):
        raise ValueError("Explicit group splitting requires a single AdamW optimizer")
    owner = owners[0]
    if len(owner.param_groups) != 1 or owner.state:
        raise ValueError("Use parts=1 for an existing optimizer group layout")
    group = owner.param_groups[0]
    n = len(group["params"])
    if n < parts:
        raise ValueError("More groups than parameters")
    groups = []
    for i in range(parts):
        current = group.copy()
        for key in ("params", "param_names"):
            if key in current:
                current[key] = current[key][i * n // parts : (i + 1) * n // parts]
        groups.append(current)
    owner.param_groups[:] = groups


def storage_id(tensor):
    return str(getattr(tensor, "_local_tensor", tensor).untyped_storage()._cdata)


def selected_states(step, ids, manifest, memory):
    groups = [(owner, group) for owner in _optimizer_owners(step) for group in owner.param_groups]
    indexes = selected(ids, len(groups))
    keys = {
        storage_id(tensor)
        for i, (owner, group) in enumerate(groups)
        if i in indexes
        for p in group["params"]
        for tensor in owner.state[p].values()
        if isinstance(tensor, torch.Tensor)
    }
    amount = sum(
        x.resident_num_bytes
        for x in memory.tensor_lifetimes
        if x.kind == "optimizer_state" and x.storage_key.split(":")[0] in keys
    )
    if (
        len(groups) != len(manifest)
        or any(not m.get("state_bytes") for m in manifest)
        or amount != sum(manifest[i]["state_bytes"] for i in indexes)
    ):
        raise ValueError("Native AdamW state inventory does not match selected groups")
    return frozenset(keys)


def inventory(facts):
    groups = {"param": {}, "grad": {}}
    for fact in facts:
        if not fact["offloaded"]:
            continue
        purpose = "param" if fact["kind"] == "param_ag" else "grad"
        entries = groups[purpose].setdefault(fact["group"], {})
        for p in fact["params"]:
            if entries.setdefault(p["fqn"], p["bytes"]) != p["bytes"]:
                raise ValueError("FSDP shard changed size across calls")
    return groups


def project_shards(memory, groups, grad_keys):
    """Keep persistent shards during O. Charge the gradient through its last B read and again in O."""
    from dataclasses import replace

    from torchtitan_simulator.memory.optimizer_offload import refresh_budget

    start = min(e.seq_idx for e in memory.raw_events if e.phase == "optimizer")
    params = {name for g in groups["param"].values() for name in g}
    gradients = {name for g in groups["grad"].values() for name in g}
    storage = {grad_keys[n] for n in gradients}
    if any(k in storage and n not in gradients for n, k in grad_keys.items()):
        raise ValueError("One gradient storage cannot have two placements")
    projected = []
    seen = set()
    for item in memory.tensor_lifetimes:
        if item.kind == "parameter_shard" and item.tensor_id.split(":", 2)[-1] in params:
            seen.add(item.tensor_id.split(":", 2)[-1])
            item = replace(item, birth_seq=start, residency_policy="optimizer_only")
        elif item.kind == "gradient_accumulator" and item.storage_key.split(":")[0] in storage:
            last = max([item.birth_seq, *(s for s in item.consumer_seqs if s < start)])
            projected.append(replace(item, death_seq=last, residency_policy="gradient_before_offload"))
            item = replace(item, birth_seq=start, residency_policy="gradient_reloaded")
        projected.append(item)
    if seen != params:
        raise ValueError(f"Unobserved persistent shards: {params - seen}")
    notes = [
        *memory.notes,
        "Group offload charges device shards in O and gradients through last B use plus O. "
        "Unmatched storage remains resident. Transfers use observed FSDP dtypes. Inline copy staging is omitted.",
    ]
    return refresh_budget(replace(memory, grouped_lifetimes=projected, notes=notes))


def optimizer_copies(nodes, owner, groups, first_id):
    """Reload PG before clipping/update. Return updated parameters after the last update."""
    from torchtitan_simulator.ir.op_node import OpNode

    phase = {k for k, n in nodes.items() if n.annotations.get("phase") == "optimizer"}
    updates = {k for k in phase if nodes[k].annotations.get("optimizer_work_scope") == "actual_updated_parameters"}
    if not updates or len({owner[k] for k in phase}) != 1:
        raise ValueError("Grouped PG requires an observed single optimizer phase")
    step = owner[next(iter(updates))]
    added = []
    for purpose, direction in (("param", "h2d"), ("grad", "h2d"), ("param", "d2h")):
        for index, entries in groups[purpose].items():
            key = first_id + len(added)
            name = f"{purpose}_{direction}"
            params = [{"fqn": n, "bytes": b} for n, b in entries.items()]
            payload = {"params": params, "direction": direction, "bytes": sum(entries.values())}
            write = direction == "d2h"
            nodes[key] = OpNode(
                key,
                name,
                [],
                [],
                {purpose + "_transfer": payload},
                sorted(updates) if write else [],
                [],
                seq_idx=(max if write else min)(nodes[k].seq_idx for k in phase),
                annotations={
                    "raw_op_type": "simulator." + name,
                    "module_path": f"fsdp_group_{index}",
                    "phase": "optimizer",
                    "execution_kind": "optimizer",
                    "comp_type": "OPTIMIZER",
                    "stream_id": key,
                    "modeling_source": "device_optimizer_group_reload",
                },
            )
            if not write:
                for k in phase:
                    if not phase.intersection(nodes[k].predecessors):
                        nodes[k].predecessors.append(key)
            added.append(key)
    return step, added
