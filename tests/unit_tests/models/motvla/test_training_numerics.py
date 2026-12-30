"""Smoke-level numerical contracts for the two MotVLA training objectives."""

import pytest
import torch

from torchtitan_npu.models.motvla.model import get_config
from torchtitan_npu.models.motvla.training import MotVLATraining


@pytest.mark.parametrize("distillation", [False, True])
def test_tiny_training_objective_has_student_gradients_without_teacher_gradients(distillation):
    config = MotVLATraining.Config(
        geometry=get_config("tiny"),
        distillation=distillation,
        views=3,
        grouped_experts=False,
    )
    model = MotVLATraining(config)
    tokens = torch.randint(0, config.vocab_size, (1, 100))
    inputs, _, valid_tokens = model.prepare_simulation_inputs(tokens, tokens)

    loss = model.forward(**inputs)
    assert valid_tokens == 93
    assert torch.isfinite(loss)
    loss.backward()

    assert any(parameter.grad is not None for parameter in model.student.parameters())
    if model.teacher is not None:
        assert all(parameter.grad is None for parameter in model.teacher.parameters())
    if model.distiller is not None:
        assert any(parameter.grad is not None for parameter in model.distiller.parameters())
