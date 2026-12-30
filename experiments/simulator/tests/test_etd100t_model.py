"""CPU/Meta checks for the A8 ETD100T model without NPU runtime imports."""

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch


def _load_etd100t():
    root = Path(__file__).resolve().parents[3] / "torchtitan_npu" / "models" / "etd100t"
    package = ModuleType("etd100t")
    package.__path__ = [str(root)]
    sys.modules["etd100t"] = package
    modules = {}
    for name in ("model", "config_registry"):
        spec = importlib.util.spec_from_file_location(f"etd100t.{name}", root / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"etd100t.{name}"] = module
        spec.loader.exec_module(module)
        modules[name] = module
        if name == "model":
            sys.modules["etd100t.model"] = module
    return modules["model"], modules["config_registry"]


def test_etd100t_cpu_forward_backward_and_protocol():
    model_module, registry = _load_etd100t()
    model = model_module.ETD100TModel(registry._model_config(registry.DEBUG_GEOMETRY))
    model.verify_module_protocol()
    tokens = torch.randint(0, registry.DEBUG_GEOMETRY.vocab_size, (1, 8))
    hidden = model(tokens, positions=torch.arange(8).unsqueeze(0))
    assert hidden.shape == (1, 8, registry.DEBUG_GEOMETRY.vocab_size)
    assert hidden.dtype == torch.float32
    hidden.square().mean().backward()
    gradients = {
        name: parameter.grad is not None
        for name, parameter in model.named_parameters()
    }
    assert len(model.layers[0].moe.shared_experts.experts) == 2
    assert gradients["tok_embeddings.weight"]
    assert model.lm_head.weight is model.tok_embeddings.weight
    assert gradients["norm.weight"]
    assert any(
        name.endswith(".attention.q_proj.weight") and has_grad
        for name, has_grad in gradients.items()
    )


def test_etd100t_full_geometry_matches_a8_parameter_order():
    _, registry = _load_etd100t()
    report = registry.estimate_parameters(registry.Geometry())
    assert report["static_parameters"] == 55_114_809_884_753
    assert report["loop_2_equivalent"] == 101_959_443_937_569
    assert report["loop_3_equivalent"] > report["loop_2_equivalent"]


def test_etd100t_debug_geometry_layout_and_shared_engram():
    model_module, registry = _load_etd100t()
    model = model_module.ETD100TModel(registry._model_config(registry.DEBUG_GEOMETRY))
    assert len(model.layers) == 8
    assert model.config.think_start == 2
    assert model.config.think_end == 6
    attention_kinds = [
        getattr(layer, "block", layer).attention_kind for layer in model.layers
    ]
    assert attention_kinds == ["kda", "kda", "kda", "dsa", "kda", "kda", "kda", "dsa"]
    assert model.layers[2].block.engram is not None
    assert model.layers[3].block.engram is None
    tables = {
        id(getattr(layer, "block", layer).engram.table)
        for layer in model.layers
        if getattr(layer, "block", layer).engram is not None
    }
    assert len(tables) == 1


def test_etd100t_supports_multimodal_projectors_and_spans():
    model_module, registry = _load_etd100t()
    model = model_module.ETD100TModel(registry._model_config(registry.DEBUG_GEOMETRY))
    tokens = torch.randint(0, registry.DEBUG_GEOMETRY.vocab_size, (1, 8))
    features = {
        name: torch.randn(1, 8, feature_dim)
        for name, feature_dim in registry.DEBUG_GEOMETRY.modality_dims.items()
    }
    spans = {}
    for index, name in enumerate(registry.DEBUG_GEOMETRY.modality_dims):
        span = torch.zeros(1, 8, dtype=torch.bool)
        span[:, index] = True
        spans[name] = span
    hidden = model(
        tokens,
        positions=torch.arange(8).unsqueeze(0),
        modality_features=features,
        modality_spans=spans,
    )
    assert hidden.shape == (1, 8, registry.DEBUG_GEOMETRY.vocab_size)
    assert set(model.modality_projectors) == set(registry.DEBUG_GEOMETRY.modality_dims)
    hidden.square().mean().backward()
    projectors = dict(model.modality_projectors.named_parameters())
    assert {name.split(".")[0] for name in projectors} == set(features)
    assert all(parameter.grad is not None for parameter in projectors.values())

    model.zero_grad(set_to_none=True)
    model(tokens, modality_features=features, modality_spans={"image": spans["image"]}).sum().backward()
    inactive = model.inactive_gradient_parameters(8)
    assert inactive == {f"modality_projectors.{n}" for n in projectors if not n.startswith("image.")}
    assert all((p.grad is not None) == n.startswith("image.") for n, p in projectors.items())


def test_etd100t_rejects_overlapping_modality_spans():
    model_module, registry = _load_etd100t()
    model = model_module.ETD100TModel(registry._model_config(registry.DEBUG_GEOMETRY))
    tokens = torch.zeros((1, 8), dtype=torch.int64)
    span = torch.ones(1, 8, dtype=torch.bool)
    features = {
        name: torch.randn(1, 8, feature_dim)
        for name, feature_dim in registry.DEBUG_GEOMETRY.modality_dims.items()
    }
    with pytest.raises(ValueError, match="overlap"):
        model(
            tokens,
            positions=torch.arange(8).unsqueeze(0),
            modality_features=features,
            modality_spans={"image": span, "audio": span},
        )


def test_etd100t_meta_think_loop_keeps_shared_state_and_mod_shape():
    model_module, registry = _load_etd100t()
    with torch.device("meta"):
        model = model_module.ETD100TModel(registry._model_config(registry.DEBUG_GEOMETRY))
    tokens = torch.zeros((1, 8), dtype=torch.int64, device="meta")
    hidden = model(tokens, positions=torch.arange(8, device="meta").unsqueeze(0))
    assert hidden.shape == (1, 8, registry.DEBUG_GEOMETRY.vocab_size)
    assert model.config.think_start == 2
    assert model.config.think_end == 6
    assert sum(
        getattr(layer, "block", layer).engram is not None for layer in model.layers
    ) == 1


def test_etd100t_think_loop_scales_engram_injection():
    model_module, registry = _load_etd100t()
    geometry = registry.Geometry(
        vocab_size=16,
        dim=16,
        encoder_layers=0,
        think_layers=1,
        decoder_layers=0,
        heads=1,
        head_dim=16,
        kda_rank=4,
        dsa_heads=1,
        dsa_head_dim=16,
        dsa_index_dim=4,
        dsa_top_k=1,
        num_experts=1,
        top_k=1,
        moe_dim=8,
        shared_dim=8,
        engram_rows=32,
        engram_heads=1,
        engram_orders=(2,),
        engram_layers=(1,),
        max_loops=2,
    )
    model = model_module.ETD100TModel(registry._model_config(geometry))
    engram = model.layers[0].block.engram
    original_forward = engram.forward
    scales = []

    def forward_with_capture(*args, **kwargs):
        loop_scale = args[3] if len(args) >= 4 else kwargs.get("loop_scale", 1.0)
        scales.append(loop_scale)
        return original_forward(*args, **kwargs)

    engram.forward = forward_with_capture
    tokens = torch.zeros((1, 4), dtype=torch.int64)
    model(tokens, positions=torch.arange(4).unsqueeze(0))

    assert scales == [1.0, 1.0 / math.sqrt(2)]


def test_etd100t_multiple_engram_layers_share_one_table():
    model_module, registry = _load_etd100t()
    geometry = registry.Geometry(
        vocab_size=256,
        dim=64,
        encoder_layers=2,
        think_layers=4,
        decoder_layers=2,
        heads=2,
        head_dim=32,
        kda_rank=8,
        dsa_heads=2,
        dsa_head_dim=32,
        dsa_index_dim=8,
        dsa_top_k=4,
        num_experts=8,
        top_k=2,
        moe_dim=64,
        shared_dim=64,
        shared_experts=2,
        engram_dim=16,
        engram_heads=2,
        engram_rows=64,
        engram_orders=(2,),
        engram_layers=(1, 2),
    )
    model = model_module.ETD100TModel(registry._model_config(geometry))
    tables = {
        id(getattr(layer, "block", layer).engram.table)
        for layer in model.layers
        if getattr(layer, "block", layer).engram is not None
    }
    assert len(tables) == 1


def test_full_model_shares_table_and_uses_local_think_ids():
    module, registry = _load_etd100t()
    with torch.device("meta"):
        model = module.ETD100TModel(registry._model_config(registry.Geometry()))
    assert sum(p.numel() for p in model.parameters()) == 55_114_809_884_753
    tables = [layer.block.engram for layer in model.layers if hasattr(layer, "block") and layer.block.engram]
    assert [e.layer_id for e in tables] == [1, 27, 54, 80]
    assert len({id(e.table) for e in tables}) == 1


def test_think_consumes_previous_state_and_hashes_before_selection():
    module, registry = _load_etd100t()
    model = module.ETD100TModel(registry._model_config(registry.DEBUG_GEOMETRY))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.uniform_(-0.1, 0.1)
    tokens = torch.arange(8).view(1, 8)
    first, last = model.layers[2], model.layers[5]
    inputs, keys, outputs = [], [], []

    def inject(layer, args, state):
        value = state + 1 if not outputs else state
        outputs.append(value)
        return value

    first.register_forward_pre_hook(lambda layer, args: inputs.append(args[0]))
    first.block.engram.register_forward_pre_hook(lambda layer, args: keys.append(args[1]))
    last.register_forward_hook(inject)
    model(tokens)
    assert len(inputs) == len(outputs) == len(keys) == 3
    assert all(torch.equal(key, tokens) for key in keys)
    for loop in (1, 2):
        torch.testing.assert_close(inputs[loop], outputs[loop - 1] + model.loop_embedding.weight[loop])
    grad = torch.autograd.grad(inputs[1].sum(), outputs[0])[0]
    torch.testing.assert_close(grad, torch.ones_like(grad))


def test_kda_batched_padding_and_unbalanced_cpu_routing():
    module, registry = _load_etd100t()
    model = module.ETD100TModel(registry._model_config(registry.DEBUG_GEOMETRY))
    layer = model.layers[0]
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.uniform_(-0.1, 0.1)
    x = torch.randn(2, 8, 64, requires_grad=True)
    valid = torch.zeros(2, 8, dtype=torch.bool)
    valid[0, :4] = True
    y = layer.attention(x, valid)
    assert torch.count_nonzero(y[~valid]) == 0
    y.sum().backward()
    assert torch.count_nonzero(x.grad[~valid]) == 0
    torch.testing.assert_close(layer.attention(x[:1, :4]), y[:1, :4])
    router = layer.moe.router
    with torch.no_grad():
        router.gate.weight.zero_()
        router.gate.bias.copy_(torch.arange(router.num_experts))
        _, ids, scores = router(x.detach())
    assert torch.equal(ids.sort().values, scores.topk(router.top_k).indices.sort().values)
