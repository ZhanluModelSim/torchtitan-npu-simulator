"""The encoder FA Meta bridge must fail loudly, not degrade to a missing capture."""

import pytest
import torch_npu  # noqa: F401 -- ops must register before Library is stubbed

from torchtitan_npu.override.common import fusion_attention  # noqa: F401 -- ditto


class _RefusingLibrary:
    """Stand-in for a torch_npu build that refuses duplicate Meta impls."""

    def __init__(self, namespace, kind):
        self.namespace = namespace

    def impl(self, op_name, fn, dispatch_key):
        raise RuntimeError(f"a Meta implementation for {op_name} already exists")


class _UnusedScope:
    def replace(self, *args, **kwargs):
        raise AssertionError("scope.replace must not run when registration is refused")


def test_install_npu_fusion_attention_raises_when_registration_refused(monkeypatch):
    from torchtitan_simulator.compat.attention import install_npu_fusion_attention_autograd

    monkeypatch.setattr("torch.library.Library", _RefusingLibrary)
    with pytest.raises(RuntimeError) as info:
        install_npu_fusion_attention_autograd(_UnusedScope())
    message = str(info.value)
    assert "npu_fusion_attention" in message and "npu_fusion_attention_grad" in message
    assert "capture" in message
