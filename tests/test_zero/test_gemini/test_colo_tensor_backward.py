"""Regression tests for ColoTensor.backward() under TorchDispatchMode (e.g. FlopCounterMode)."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint
from torch.utils.flop_counter import FlopCounterMode

from colossalai.tensor.colo_parameter import ColoParameter
from colossalai.tensor.colo_tensor import ColoTensor
from colossalai.tensor.param_op_hook import ColoParamOpHook, ColoParamOpHookManager


class _RecordingHook(ColoParamOpHook):
    def __init__(self):
        self.events = []

    def pre_forward(self, params):
        self.events.append(("pre_fwd", len(params)))

    def post_forward(self, params):
        self.events.append(("post_fwd", len(params)))

    def pre_backward(self, params):
        self.events.append(("pre_bwd", len(params)))

    def post_backward(self, params):
        self.events.append(("post_bwd", len(params)))


def test_colo_tensor_backward_under_flop_counter_mode():
    x_ref = torch.randn(4, 8, requires_grad=True)
    w_ref = torch.randn(8, 6, requires_grad=True)
    loss_ref = (x_ref @ w_ref).pow(2).sum()
    loss_ref.backward()

    x = x_ref.detach().clone().requires_grad_(True)
    w = ColoTensor(w_ref.detach().clone().requires_grad_(True))
    with FlopCounterMode(display=False) as counter:
        loss = (x @ w).pow(2).sum()
        assert isinstance(loss, ColoTensor)
        loss.backward()

    assert counter.get_total_flops() > 0
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(w.grad, w_ref.grad)

    # Also verify explicit gradient kwarg wrapped in ColoTensor.
    x2 = x_ref.detach().clone().requires_grad_(True)
    w2 = ColoTensor(w_ref.detach().clone().requires_grad_(True))
    grad_out = ColoTensor(torch.ones(4, 6))
    with FlopCounterMode(display=False) as counter2:
        out = x2 @ w2
        assert isinstance(out, ColoTensor)
        out.backward(gradient=grad_out)

    assert counter2.get_total_flops() > 0
    assert x2.grad is not None and w2.grad is not None


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_colo_tensor_backward_under_flop_counter_preserves_checkpoint_hooks(use_reentrant):
    x = torch.randn(4, 8, requires_grad=True)
    w = ColoParameter(torch.randn(8, 6), requires_grad=True)
    hook = _RecordingHook()

    def block(inp):
        return torch.relu(inp @ w)

    with ColoParamOpHookManager.use_hooks(hook), FlopCounterMode(display=False) as counter:
        out = checkpoint(block, x, use_reentrant=use_reentrant)
        loss = out.pow(2).sum()
        assert isinstance(loss, ColoTensor)
        loss.backward()

    # Forward + checkpoint recomputation inside backward must both trigger ColoParameter pre/post forward hooks.
    assert hook.events.count(("pre_fwd", 1)) >= 2
    assert hook.events.count(("post_fwd", 1)) >= 2
    assert counter.get_total_flops() > 0
    assert x.grad is not None and w.grad is not None
