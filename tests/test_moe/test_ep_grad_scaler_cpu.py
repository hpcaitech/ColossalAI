"""CPU regression test for EPGradScalerIn and EPGradScalerOut out-of-place backward scaling."""

import torch

from colossalai.moe._operation import EPGradScalerIn, EPGradScalerOut


def test_ep_grad_scalers_do_not_mutate_expanded_or_caller_grad():
    """EPGradScalerIn/Out backward must not mutate stride-0 expanded or caller-owned grad tensors in place."""
    x1 = torch.randn(4, 4, requires_grad=True)
    EPGradScalerIn.apply(x1, 2).sum().backward()
    assert torch.equal(x1.grad, torch.full_like(x1, 2.0))

    x2 = torch.randn(4, 4, requires_grad=True)
    EPGradScalerOut.apply(x2, 2).sum().backward()
    assert torch.equal(x2.grad, torch.full_like(x2, 0.5))

    x3 = torch.randn(4, 4, requires_grad=True)
    g = torch.ones(4, 4)
    EPGradScalerIn.apply(x3, 4).backward(g)
    assert torch.equal(g, torch.ones(4, 4))
    assert torch.equal(x3.grad, torch.full_like(x3, 4.0))
