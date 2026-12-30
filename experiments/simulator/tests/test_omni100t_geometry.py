"""Direct load checks for the A8 ModelB Omni100T geometry."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_omni_layers():
    root = Path(__file__).resolve().parents[3]
    patch_path = root / "torchtitan_npu" / "patches" / "torchtitan" / "models" / "common" / "token_dispatcher.py"
    spec = importlib.util.spec_from_file_location("omni_dispatcher", patch_path)
    patch_module = importlib.util.module_from_spec(spec)
    sys.modules["omni_dispatcher"] = patch_module
    spec.loader.exec_module(patch_module)
    dotted_names = (
        "torchtitan_npu",
        "torchtitan_npu.patches",
        "torchtitan_npu.patches.torchtitan",
        "torchtitan_npu.patches.torchtitan.models",
        "torchtitan_npu.patches.torchtitan.models.common",
        "torchtitan_npu.patches.torchtitan.models.common.token_dispatcher",
    )
    original_modules = {name: sys.modules.get(name) for name in dotted_names}
    for name in dotted_names:
        if name not in sys.modules:
            sys.modules[name] = ModuleType(name)
    sys.modules["torchtitan_npu.patches.torchtitan.models.common.token_dispatcher"] = patch_module
    layers_path = root / "torchtitan_npu" / "models" / "omni100t" / "layers.py"
    spec = importlib.util.spec_from_file_location("omni_layers", layers_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["omni_layers"] = module
    spec.loader.exec_module(module)
    for name, value in original_modules.items():
        if value is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = value
    return module


def test_omni100t_reference_matches_a8_model_b_workload_mix():
    layers = _load_omni_layers()
    geometry = layers.Omni100TDsaGeometry.reference()
    assert geometry.swa_window == 49152
    assert geometry.dsa_top_k == 8192
    assert geometry.expert_width_avg == 0.45


def test_distributed_meta_experts_charge_expected_width_and_keep_full_weights(monkeypatch):
    import torch

    layers = _load_omni_layers()
    cfg = layers.Omni100TDsaGeometry.reference()
    shapes = []

    def grouped_mm(tokens, matrices, *, offs):
        shapes.append(tuple(matrices.shape))
        assert tokens.shape[-1] == matrices.shape[1]
        return tokens.new_empty(tokens.shape[0], matrices.shape[-1])

    monkeypatch.setattr(torch, "_grouped_mm", grouped_mm)
    with torch.device("meta"):
        moe = layers.MoE(cfg)
        payload = torch.empty(8, cfg.d_model + 1)
        moe._grouped_experts(payload, torch.ones(cfg.n_experts, dtype=torch.long))
    assert moe.w_gate.shape == (cfg.n_experts, 5120, cfg.d_model)
    assert shapes == [(cfg.n_experts, cfg.d_model, 2304)] * 2 + [(cfg.n_experts, 2304, cfg.d_model)]
