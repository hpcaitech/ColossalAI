"""CPU wiring contracts; the kernel boundary double is not NPU acceptance."""

import pytest
import torch

import colossalai.moe.npu_dispatcher as module
from tests.test_moe.test_npu_dispatcher import _ContractOps


def _hf_eager(slots, indices, weights):
    result = slots.new_zeros(slots.shape[0], slots.shape[2])
    for expert in torch.unique(indices, sorted=True):
        slot, token = torch.where(indices.T == expert)
        value = slots[token, slot] * weights[token, slot, None]
        result.index_add_(0, token, value.to(result.dtype))
    return result


@pytest.mark.parametrize("top_k", [2, 8])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_hf_eager_restores_slots_before_fused_combine(monkeypatch, top_k, weight_dtype):
    ops = _ContractOps()
    monkeypatch.setattr(module, "_load_npu_ops", lambda device: ops)
    indices = torch.stack([torch.arange(top_k).flip(0), torch.arange(top_k).roll(1)])
    slots = (torch.arange(2 * top_k * 3).reshape(2, top_k, 3) / 17).to(torch.bfloat16).requires_grad_()
    weights = (torch.arange(2 * top_k).reshape(2, top_k) / 13 + 0.1).to(weight_dtype).requires_grad_()
    reference_slots = slots.detach().clone().requires_grad_()
    reference_weights = weights.detach().clone().requires_grad_()
    calls = []

    def fused_boundary(restored, ids, probs):
        calls.append((restored.detach().clone(), ids, probs))
        return _hf_eager(restored, ids, probs)

    monkeypatch.setattr(module, "_hf_eager_combine", fused_boundary, raising=False)
    dispatcher = module.NPUAllToAllDispatcher(16, local_only=True, combine_mode="hf_eager")
    dispatched = dispatcher.dispatch(torch.ones(2, 3, dtype=torch.bfloat16), indices, weights)
    order = torch.argsort(indices.flatten(), stable=True)
    output = dispatcher.combine(slots.flatten(0, 1)[order], dispatched)
    expected = _hf_eager(reference_slots, indices, reference_weights)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    assert len(calls) == 1 and dispatcher.combine_mode == "hf_eager"
    torch.testing.assert_close(calls[0][0], slots, atol=0, rtol=0)
    assert calls[0][1] is indices and calls[0][2] is weights
    assert ops.calls[-1] == ("unpermute", torch.bfloat16, None), "restore must not pre-weight/round in fp32"
    upstream = torch.arange(output.numel()).reshape(output.shape).to(output.dtype) / 7
    output.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(slots.grad, reference_slots.grad, atol=0, rtol=0)
    torch.testing.assert_close(weights.grad, reference_weights.grad, atol=0, rtol=0)


def test_hf_eager_kernel_error_propagates_without_fp32_fallback(monkeypatch):
    ops = _ContractOps()
    monkeypatch.setattr(module, "_load_npu_ops", lambda device: ops)

    def fail(*args):
        raise RuntimeError("diagnostic fused combine unavailable")

    monkeypatch.setattr(module, "_hf_eager_combine", fail, raising=False)
    dispatcher = module.NPUAllToAllDispatcher(4, local_only=True, combine_mode="hf_eager")
    dispatched = dispatcher.dispatch(torch.ones(1, 3), torch.tensor([[2, 0]]), torch.ones(1, 2))
    with pytest.raises(RuntimeError, match="fused combine unavailable"):
        dispatcher.combine(dispatched.tokens, dispatched)
    assert ops.calls[-1] == ("unpermute", torch.float32, None)


def test_invalid_combine_mode_is_rejected_before_device_use():
    with pytest.raises(ValueError, match="combine_mode"):
        module.NPUAllToAllDispatcher(4, local_only=True, combine_mode="unknown")


def test_hf_eager_topk_over_eight_is_explicitly_rejected(monkeypatch):
    def fail(device):
        raise AssertionError("unsupported top-k must fail before resolving operators")

    monkeypatch.setattr(module, "_load_npu_ops", fail)
    dispatcher = module.NPUAllToAllDispatcher(16, local_only=True, combine_mode="hf_eager")
    with pytest.raises(ValueError, match="top-k"):
        dispatcher.dispatch(torch.ones(1, 3), torch.arange(9).view(1, 9), torch.ones(1, 9))
