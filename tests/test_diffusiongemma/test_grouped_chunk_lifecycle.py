"""Reproduce storage release around fused expert operations without CUDA."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from colossalai.moe import GroupedMMExperts
from colossalai.tensor.colo_parameter import ColoParameter
from colossalai.tensor.param_op_hook import ColoParamOpHook, ColoParamOpHookManager


class ReleasingHook(ColoParamOpHook):
    def __init__(self, parameters):
        self.saved = {id(p): p.detach().clone() for p in parameters}
        self.calls = []

    def restore(self, parameters):
        with torch.no_grad(), torch._C.DisableTorchFunction():
            for parameter in parameters:
                saved = self.saved[id(parameter)]
                parameter.untyped_storage().resize_(saved.numel() * saved.element_size())
                parameter.data.copy_(saved)

    def release(self, parameters):
        with torch._C.DisableTorchFunction():
            for parameter in parameters:
                parameter.untyped_storage().resize_(0)

    def pre_forward(self, parameters):
        self.calls.append(("pre_forward", tuple(id(p) for p in parameters)))
        self.restore(parameters)

    def post_forward(self, parameters):
        self.calls.append(("post_forward", tuple(id(p) for p in parameters)))
        self.release(parameters)

    def pre_backward(self, parameters):
        self.calls.append(("pre_backward", tuple(id(p) for p in parameters)))
        self.restore(parameters)

    def post_backward(self, parameters):
        self.calls.append(("post_backward", tuple(id(p) for p in parameters)))
        self.release(parameters)


def grouped_reference(tokens, weights, *, offs):
    boundaries = [0] + offs.tolist()
    return torch.cat([tokens[begin:end] @ weights[i] for i, (begin, end) in enumerate(zip(boundaries, boundaries[1:]))])


@pytest.mark.parametrize("split_gate_up", [False, True])
def test_grouped_weights_are_gathered_before_saved_views_are_unpacked(split_gate_up):
    torch.manual_seed(17)
    tokens = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
    gate_up = torch.randn(2, 6, 4, dtype=torch.float64, requires_grad=True)
    down = torch.randn(2, 4, 3, dtype=torch.float64, requires_grad=True)
    counts = torch.tensor([3, 2])
    inputs = [
        tokens.detach().clone().requires_grad_(),
        ColoParameter(gate_up.detach().clone()),
        ColoParameter(down.detach().clone()),
    ]
    hook = ReleasingHook(inputs[1:])
    with patch.object(torch, "_grouped_mm", grouped_reference, create=True):
        # Explicit math without parameter hooks or private production helpers.
        offsets = counts.cumsum(0).to(torch.int32)
        if split_gate_up:
            gate_weight, up_weight = gate_up.chunk(2, 1)
            gate = grouped_reference(tokens, gate_weight.transpose(1, 2), offs=offsets)
            up = grouped_reference(tokens, up_weight.transpose(1, 2), offs=offsets)
        else:
            gate, up = grouped_reference(tokens, gate_up.transpose(1, 2), offs=offsets).chunk(2, -1)
        expected = grouped_reference(F.silu(gate) * up, down.transpose(1, 2), offs=offsets)
        expected.square().sum().backward()
        try:
            with ColoParamOpHookManager.use_hooks(hook):
                actual = GroupedMMExperts._mlp(inputs[0], counts, inputs[1], inputs[2], F.silu, split_gate_up)
                with torch._C.DisableTorchFunction():
                    assert all(p.untyped_storage().nbytes() == 0 for p in inputs[1:])
                actual.square().sum().backward()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for candidate, reference in zip(inputs, (tokens, gate_up, down)):
                torch.testing.assert_close(candidate.grad, reference.grad, rtol=0, atol=0)
            # main's shared wrapper gathers one expert weight at a time.
            assert all(len(parameters) == 1 for _, parameters in hook.calls)
            for parameter in inputs[1:]:
                assert [event for event, parameters in hook.calls if id(parameter) in parameters] == [
                    "pre_forward",
                    "post_forward",
                    "pre_backward",
                    "post_backward",
                ]
        finally:
            hook.restore(inputs[1:])
