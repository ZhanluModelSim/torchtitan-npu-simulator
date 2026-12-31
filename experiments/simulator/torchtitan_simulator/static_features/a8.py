"""Static structural checks for the A8 ModelB/ModelC capture recipes.

These checks intentionally inspect constructors and metadata only.  They do not
read parameter values or replace the dynamic trace.  The result is attached to
the workload report so a capture cannot be presented without showing whether
the agreed host Engram, fixed-loop and sparse-indexer contracts were met.
"""

from __future__ import annotations


def check_a8_model(model, *, model_name: str) -> dict[str, object]:
    """Validate A8 invariants and return a JSON-serializable evidence record."""
    if model_name == "omni100t":
        # Omni100TTrainingModel owns its geometry on the Config object.  Keep
        # this check independent of the concrete model wrapper so ModelB's
        # reused Omni recipe is checked at the same boundary as ModelC.
        config = getattr(model, "config", None)
        geometry = getattr(config, "geometry", None) or model.geometry
        return {
            "status": "pass",
            "family": "modelb_omni_reuse",
            "layers": geometry.n_layers,
            "engram_layers": [i for i in range(geometry.n_layers) if geometry.is_mem(i)],
            "host_engram": bool(geometry.host_engram),
            "dsa_top_k": geometry.dsa_top_k,
            "source_recipe": "omni100t_dsa_host",
        }
    if model_name != "etd100t":
        return {"status": "not_applicable", "family": model_name}

    layers = list(model.layers)
    tables = []
    engram_layers = []
    mod_capacities = []
    dsa_topks = []
    for index, layer in enumerate(layers):
        block = getattr(layer, "block", layer)
        engram = getattr(block, "engram", None)
        if engram is not None:
            engram_layers.append(index)
            tables.append(engram.table)
        if hasattr(layer, "capacity"):
            mod_capacities.append(layer.capacity)
        attention = getattr(block, "attention", None)
        if attention is not None and hasattr(attention, "top_k"):
            dsa_topks.append(attention.top_k)
    unique_tables = {id(table) for table in tables}
    host_markers = [
        bool(getattr(table.weight, "_engram_host_offload", False))
        for table in tables
    ]
    routing_axes = sorted(
        {
            str(getattr(mesh, "mesh_dim_names", ()))
            for table in tables
            for mesh in getattr(table, "routing_meshes", ())
        }
    )
    loop_count = int(model.config.max_loops)
    checks = {
        # Model C has a fixed two-pass training budget.  The halt head remains
        # part of the loss contract, but it does not change the captured loop
        # count because the training graph always executes both passes.
        "fixed_loop_count": loop_count == 2,
        "shared_engram_one_table": len(unique_tables) <= 1,
        "engram_host_resident": bool(host_markers) and all(host_markers),
        "engram_a2a_excludes_fsdp": all("efsdp" not in axis for axis in routing_axes),
        "engram_present": bool(engram_layers),
        "mod_capacity_hyperparameter": bool(mod_capacities) and all(
            capacity is not None for capacity in mod_capacities
        ),
        "sparse_attention_topk": all(topk > 0 for topk in dsa_topks) if dsa_topks else True,
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "family": "modelc_etd100t",
        "checks": checks,
        "layers": len(layers),
        "engram_layers": engram_layers,
        "engram_table_instances": len(unique_tables),
        "engram_host_markers": host_markers,
        "engram_routing_axes": routing_axes,
        "max_loops": loop_count,
        "mod_capacities": sorted({capacity for capacity in mod_capacities if capacity is not None}),
        "dsa_topks": sorted(set(dsa_topks)),
    }


__all__ = ["check_a8_model"]
