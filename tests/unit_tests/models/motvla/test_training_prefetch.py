from __future__ import annotations

import torch.nn as nn

from torchtitan_npu.models.motvla.training import _nested_prefetch_targets, _set_motvla_prefetch_chain


class _PrefetchModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.forward_targets = None
        self.backward_targets = None
        self.reduce_scatter_buffers = None

    def set_modules_to_forward_prefetch(self, modules):
        self.forward_targets = modules

    def set_modules_to_backward_prefetch(self, modules):
        self.backward_targets = modules

    def set_reduce_scatter_max_input_buffers(self, buffers):
        self.reduce_scatter_buffers = buffers


def test_motvla_prefetch_chain_follows_forward_and_reverse_order():
    root, first, second, third = (_PrefetchModule() for _ in range(4))
    _set_motvla_prefetch_chain(root, (first, second, third))

    assert root.forward_targets == [first]
    assert root.backward_targets == [third]
    assert root.reduce_scatter_buffers == 2
    assert first.forward_targets == [second]
    assert second.forward_targets == [third]
    assert third.backward_targets == [second, first]
    assert second.backward_targets == [first]


def test_nested_prefetch_targets_find_grouped_experts_inside_checkpoint_wrapper():
    class _Experts(_PrefetchModule):
        def _get_fsdp_state(self):
            return object()

    inner = _PrefetchModule()
    inner.ffn = nn.Module()
    inner.ffn.grouped = nn.Module()
    inner.ffn.grouped.experts = _Experts()
    block = _PrefetchModule()
    block._checkpoint_wrapped_module = inner

    assert _nested_prefetch_targets(block) == [block, inner.ffn.grouped.experts]
