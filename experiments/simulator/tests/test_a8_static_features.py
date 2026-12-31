from types import SimpleNamespace

from torchtitan_simulator.static_features.a8 import check_a8_model


def test_modelc_static_check_reports_fixed_loop_and_host_engram():
    table = SimpleNamespace(weight=SimpleNamespace(_engram_host_offload=True), routing_meshes=())
    engram = SimpleNamespace(table=table)
    block = SimpleNamespace(engram=engram, attention=SimpleNamespace(top_k=4))
    model = SimpleNamespace(
        config=SimpleNamespace(think_loops=2),
        layers=[SimpleNamespace(block=block, capacity=0.5)],
    )
    result = check_a8_model(model, model_name="etd100t")
    assert result["status"] == "pass"
    assert result["checks"]["fixed_loop_count"]
    assert result["checks"]["shared_engram_one_table"]


def test_modelb_static_check_identifies_omni_reuse():
    model = SimpleNamespace(
        geometry=SimpleNamespace(
            n_layers=192,
            host_engram=True,
            dsa_top_k=8192,
            is_mem=lambda index: index % 8 == 7,
        )
    )
    result = check_a8_model(model, model_name="omni100t")
    assert result["status"] == "pass"
    assert result["source_recipe"] == "omni100t_dsa_host"
