# Copyright (c) 2026, jiesihu and contributors.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in bucket planning against the pinned TorchTitan 0.4.0 backend."""

import logging
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import chain
from typing import Any

from torchtitan.components.optim import DistMuon as TorchTitanDistMuon
from torchtitan.config import derive

from torchtitan_npu.extensions.torchtitan.components.optimizer.muon import DistMuon as _DistMuon

from .policy import Work, assign_local, pack, reference_counts

logger = logging.getLogger(__name__)


class DistMuon(_DistMuon):
    """Recipe-selected experiment; native NS, owner assignment and runtime are unchanged."""

    @dataclass(kw_only=True, slots=True)
    class Config(_DistMuon.Config):
        auto_bucket_num_layers: int

    def __init__(self, config: Config, **kwargs) -> None:
        # Plan on the full parameter set before filtering replica owners.
        super().__init__(replace(config, enable_hsdp_replica_dedup=False), **kwargs)
        self.auto_bucket_report = configure(self, num_layers=config.auto_bucket_num_layers)
        if config.enable_hsdp_replica_dedup:
            from torchtitan_npu.patches.torchtitan.distributed.flex_shard.replica_dedup import configure_dist_muon

            configure_dist_muon(self)
        elif self.auto_bucket_report["selected"] is not None:
            self._redistribution_runtime.reserve_buffers(self._bucket_plans, local_tensor_spec=self._local_tensor_spec)


def configure_muon_bucketing(config) -> None:
    """Enable automatic buckets for DistMuon groups in a training recipe."""
    if getattr(getattr(config, "training", None), "enable_cpu_offload", False):
        logger.warning("Automatic Muon bucketing is disabled with CPU offload. Using the recipe buckets.")
        return
    optimizers = config.optim.optimizer.optimizers
    indices = [i for i, opt in enumerate(optimizers) if isinstance(opt, TorchTitanDistMuon.Config)]
    if not indices:
        raise ValueError("Automatic bucketing requires a DistMuon optimizer")
    for i in indices:
        optimizers[i] = derive(optimizers[i], DistMuon.Config, auto_bucket_num_layers=len(config.model.layers))


def _communication_volume(plan):
    schedule = getattr(plan, "storage_to_compute_schedule", None)
    if schedule is None:
        return 0
    sent, received = (
        sum(n for peer, n in zip(schedule.participants, sizes, strict=True) if peer != schedule.local_participant)
        for sizes in (schedule.input_split_sizes, schedule.output_split_sizes)
    )
    return max(sent, received) * plan.compute_dtype.itemsize


def _gather(value):
    import torch.distributed as dist

    gathered: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, value)
    return gathered


def snapshot(optimizer, *, planning=False):
    """Collect metadata only; tensor storage and execution ranks are untouched."""
    from torchtitan.distributed.flex_shard import dist_muon as native

    rows, buckets, groups = [], [], {}
    domain_cache = {}
    for index, plan in enumerate(optimizer._bucket_plans):
        local = getattr(plan, "items", getattr(plan, "unredistributed_items", ()))
        redistributed = getattr(plan, "redistributed_items", ())
        if not planning:
            buckets.append(dict(index=index, volume=_communication_volume(plan)))
        for is_local, items in ((True, local), (False, redistributed)):
            for item in items:
                views = optimizer._matrix_views_by_fqn[item.fqn]
                shapes = [list(view.shape) for view in views]
                ns_steps = optimizer._group(item)["ns_steps"]
                costs = [native._estimate_muon_compute_cost(view.shape, ns_steps) for view in views]
                row = dict(name=item.fqn, bucket=index, local=is_local, shapes=shapes, costs=costs, cost=sum(costs))
                if not is_local:
                    mesh = item.param.device_mesh
                    axis = item.redistribution_storage_mesh_axis
                    participants = plan.group.participants
                    key = (id(mesh), axis, item.compute_dtype, item.param.dtype, participants)
                    if key not in domain_cache:
                        domain = (
                            tuple(mesh.mesh_dim_names),
                            axis,
                            len(participants),
                            str(item.compute_dtype),
                            tuple(mesh.mesh.shape),
                            tuple(mesh.mesh.flatten().tolist()),
                            str(item.param.dtype),
                        )
                        domain_cache[key] = (domain, participants)
                    group = domain_cache[key]
                    if planning:
                        row["group"] = groups.setdefault(group, len(groups))
                    else:
                        domain, participants = group
                        row.update(domain=domain[:-1], participants=participants, storage_dtype=domain[-1])
                rows.append(row)
    if planning:
        return _gather(dict(rows=rows, groups=list(groups)))
    return _gather(dict(rows=rows, buckets=buckets))


def _bucket_volumes(optimizer, device):
    import torch
    import torch.distributed as dist

    volumes = torch.tensor(
        [_communication_volume(plan) for plan in optimizer._bucket_plans], device=device, dtype=torch.int64
    )
    dist.all_reduce(volumes, op=dist.ReduceOp.MAX)
    return volumes.tolist()


def _rank_costs(optimizer, signature):
    from torchtitan.distributed.flex_shard import dist_muon as native

    rows = []
    total = 0
    for item in optimizer._parameter_compute_layouts:
        views_for_item = optimizer._matrix_views_by_fqn[item.fqn]
        ns_steps = optimizer._group(item)["ns_steps"]
        cost = sum(native._estimate_muon_compute_cost(view.shape, ns_steps) for view in views_for_item)
        total += cost
        rows.append(
            (item.fqn, [tuple(view.shape) for view in views_for_item], cost if item.storage_is_compute_ready else None)
        )
    views, local = defaultdict(list), {}
    totals = []
    for rank, (rank_cost, rank_rows) in enumerate(_gather((total, rows))):
        totals.append(rank_cost)
        for name, shapes, local_cost in rank_rows:
            views[name].extend(shapes)
            if local_cost is not None:
                local[name, rank] = (local_cost, shapes)
    if ({name: sorted(shapes) for name, shapes in views.items()}, local) != signature:
        raise ValueError("Automatic recipe changed NS geometry or fixed Local ownership")
    return totals


def geometry(records):
    views, local = defaultdict(list), {}
    for rank, record in enumerate(records):
        for row in record["rows"]:
            views[row["name"]].extend(tuple(s) for s in row["shapes"])
            if row["local"]:
                local[row["name"], rank] = (row["cost"], [tuple(shape) for shape in row["shapes"]])
    return {n: sorted(v) for n, v in views.items()}, local


def install_recipe(optimizer, layouts, recipe):
    from torchtitan.distributed.flex_shard import BucketConfig
    from torchtitan.distributed.flex_shard import dist_muon as native

    selected_names = set(chain.from_iterable(recipe))
    selected = tuple(item for item in layouts if item.fqn in selected_names)
    optimizer._specs = native._bind_bucket_configs(
        tuple(BucketConfig(name=f"auto.{i}", patterns=tuple(bucket)) for i, bucket in enumerate(recipe)),
        selected,
        get_fqn=lambda item: item.fqn,
        get_storage_dtensor=lambda item: item.param,
        requires_redistribution=lambda item: not item.storage_is_compute_ready,
        get_redistribution_storage_mesh_axis=lambda item: item.redistribution_storage_mesh_axis,
    )
    optimizer._initialize_plan(selected)


def configure(optimizer, *, num_layers):
    """Select one complete recipe; native FlexShard determines its true owners."""
    if num_layers < 1:
        raise ValueError("Expected positive num_layers")
    from torchtitan.distributed.flex_shard._optimizer_reshard_runtime import _BucketedRedistributionRuntime

    if type(optimizer._redistribution_runtime) is not _BucketedRedistributionRuntime:
        raise ValueError("Automatic buckets require the native DistMuon runtime")
    if optimizer.state:
        raise ValueError("Automatic buckets must be configured before the first optimizer step")
    started = time.perf_counter()
    layouts = tuple(optimizer._parameter_compute_layouts)
    if not layouts:
        raise ValueError("Automatic buckets require at least one Muon parameter")
    names = {item.fqn for item in layouts}
    original_buckets = len(optimizer._bucket_plans)
    original = snapshot(optimizer, planning=True)
    if any({row["name"] for row in record["rows"]} != names for record in original):
        raise ValueError("Automatic buckets require identical parameter names on all ranks (PP=1)")
    signature = geometry(original)
    # Plan on an isolated shell: candidate plans never replace the live runtime.
    probe = object.__new__(type(optimizer))
    probe.__dict__ = {key: value for key, value in vars(optimizer).items() if key != "_redistribution_runtime"}
    world = len(original)
    local = defaultdict(lambda: [0] * world)
    domains, representative_groups = {}, {}
    for rank, record in enumerate(original):
        for row in record["rows"]:
            if row["local"]:
                local[row["name"]][rank] = row["cost"]
            else:
                domain, group = record["groups"][row["group"]]
                representative_groups[domain] = min(group, representative_groups.get(domain, group))
                domains.setdefault(domain, {})
    for domain in domains:
        representative = representative_groups[domain]
        tasks = defaultdict(list)
        for rank in representative:
            record = original[rank]
            for row in record["rows"]:
                if not row["local"] and record["groups"][row["group"]][0] == domain:
                    tasks[row["name"]].extend(row["costs"])
        domains[domain] = [Work(name, tuple(costs)) for name, costs in sorted(tasks.items())]
    del original, record
    if any(not any(cost for work in work_items for cost in work.tasks) for work_items in domains.values()):
        return dict(
            selected=None,
            candidates=[],
            planning_seconds=time.perf_counter() - started,
            original_buckets=original_buckets,
            ns_geometry_equal=True,
            local_owners_equal=True,
            fallback="zero redistribution compute cost",
        )
    # Storage dtypes need separate buffers within the same communication domain.
    num_domains = len({key[:-1] for key in domains})
    candidates = []
    evaluated = {}
    device = optimizer._redistribution_runtime._device
    best: dict[str, Any] | None = None
    for target, logical in reference_counts(num_layers, max(1, num_domains)):
        if logical not in evaluated:
            packed = {domain: pack(work, domain[2], logical) for domain, work in domains.items()}
            ordered_domains = sorted(packed)
            recipe = [
                tuple(work.name for work in packed[domain][i])
                for i in range(max(map(len, packed.values()), default=0))
                for domain in ordered_domains
                if i < len(packed[domain])
            ]
            if recipe:
                install_recipe(probe, layouts, recipe)
                volumes = _bucket_volumes(probe, device)
                recipe = assign_local(recipe, local, volumes)
            else:
                recipe = [sorted(local)]
            if Counter(chain.from_iterable(recipe)) != Counter(names):
                raise ValueError("Automatic recipe changed parameter coverage")
            install_recipe(probe, layouts, recipe)
            rank_totals = _rank_costs(probe, signature)
            evaluated[logical] = dict(
                logical_target=logical,
                recipe=recipe,
                physical_buckets=len(recipe),
                score=max(rank_totals),
                rank_costs=rank_totals,
            )
        record = dict(evaluated[logical], target=target)
        candidates.append({key: record[key] for key in ("target", "logical_target", "physical_buckets", "score")})
        key = record["score"], record["physical_buckets"], target
        if best is None or key < (best["score"], best["physical_buckets"], best["target"]):
            best = record
    assert best is not None
    install_recipe(optimizer, layouts, best["recipe"])
    optimizer._validate_plan_across_ranks()
    if _rank_costs(optimizer, signature) != best["rank_costs"]:
        raise ValueError("Final automatic bucket plan changed rank costs")
    return dict(
        selected=best,
        candidates=candidates,
        planning_seconds=time.perf_counter() - started,
        original_buckets=original_buckets,
        ns_geometry_equal=True,
        local_owners_equal=True,
    )
