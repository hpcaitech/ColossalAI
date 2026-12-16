"""Shared-layer selection tests; CPU doubles do not validate NPU kernels."""

import pytest
import torch

from colossalai.moe import EPMoELayer, ReferenceExperts
from colossalai.moe.dispatcher import NCCLAllToAllDispatcher


def test_default_backend_remains_torch():
    layer = EPMoELayer(4, 8, 4, experts=ReferenceExperts(), device="cpu")
    assert layer.backend == "torch"
    assert isinstance(layer.dispatcher, NCCLAllToAllDispatcher)


def test_unknown_backend_fails():
    with pytest.raises(ValueError, match="backend"):
        EPMoELayer(4, 8, 4, backend="unknown")


def test_explicit_backend_keeps_injected_components():
    dispatcher = NCCLAllToAllDispatcher(4)
    experts = ReferenceExperts()
    layer = EPMoELayer(4, 8, 4, dispatcher=dispatcher, experts=experts, device="cpu", backend="npu")
    assert layer.dispatcher is dispatcher
    assert layer.experts is experts


def test_npu_selection_uses_shared_layer_and_original_parameters(monkeypatch):
    import colossalai.moe.npu_dispatcher as dispatch_module
    import colossalai.moe.npu_experts as experts_module

    # Substitute only device backends. The layer, parameter ownership, optimizer,
    # router weights and gradient path remain real PyTorch implementations.
    monkeypatch.setattr(dispatch_module, "NPUAllToAllDispatcher", NCCLAllToAllDispatcher)
    monkeypatch.setattr(experts_module, "NPUExperts", ReferenceExperts)
    torch.manual_seed(12)
    layer = EPMoELayer(4, 8, 4, device="cpu", backend="npu")
    reference = EPMoELayer(4, 8, 4, experts=ReferenceExperts(), device="cpu")
    reference.load_state_dict(layer.state_dict())
    params = tuple(layer.parameters())
    optimizer = torch.optim.SGD(params, lr=0.01)
    x = torch.randn(5, 8, requires_grad=True)
    idx = torch.tensor([[0, 1], [1, 1], [3, 0], [0, 3], [1, 0]])
    probs = torch.rand(5, 2, requires_grad=True)
    x_ref, probs_ref = x.detach().clone().requires_grad_(), probs.detach().clone().requires_grad_()
    output = layer(x, idx, probs)
    expected = reference(x_ref, idx, probs_ref)
    torch.testing.assert_close(output, expected)
    output.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(probs.grad, probs_ref.grad)
    for actual, ref in zip(params, reference.parameters()):
        torch.testing.assert_close(actual.grad, ref.grad)
    before = [param.detach().clone() for param in params]
    optimizer.step()
    assert all(actual is original for actual, original in zip(layer.parameters(), params))
    assert all(actual is original for actual, original in zip(optimizer.param_groups[0]["params"], params))
    assert any(not torch.equal(old, new) for old, new in zip(before, params))
