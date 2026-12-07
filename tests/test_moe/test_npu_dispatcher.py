"""NPU dispatcher contracts. CPU op doubles do not validate Ascend kernels or HCCL."""

import sys
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import colossalai.moe.npu_dispatcher as npu_dispatcher
from colossalai.moe.dispatcher import NCCLAllToAllDispatcher
from colossalai.moe.npu_dispatcher import NPUAllToAllDispatcher
from tests.kit.numerics.scenarios._distributed import destroy_worker_process_group


class _ContractOps:
    """Differentiable CPU doubles of the documented NPU inverse-index contract."""

    def __init__(self):
        self.calls = []

    def npu_moe_token_permute(self, tokens, indices, num_out_tokens=None, padded_mode=False):
        assert num_out_tokens is None and not padded_mode
        self.calls.append(("permute", tokens.dtype, indices.dtype))
        top_k = indices.shape[-1] if indices.ndim == 2 else 1
        order = torch.argsort(indices.reshape(-1), stable=True)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device=order.device)
        return tokens[order // top_k], inverse.to(torch.int32)

    def npu_moe_token_unpermute(
        self, permuted_tokens, sorted_indices, probs=None, padded_mode=False, restore_shape=None
    ):
        assert not padded_mode and restore_shape is None
        assert sorted_indices.dtype == torch.int32
        self.calls.append(("unpermute", permuted_tokens.dtype, None if probs is None else probs.dtype))
        restored = permuted_tokens[sorted_indices.to(torch.int64)]
        if probs is None:
            return restored
        return (restored.reshape(*probs.shape, restored.shape[-1]) * probs.unsqueeze(-1)).sum(1)


@pytest.fixture
def contract_ops(monkeypatch):
    ops = _ContractOps()
    monkeypatch.setattr(npu_dispatcher, "_load_npu_ops", lambda device: ops)
    return ops


@pytest.mark.parametrize(
    "indices",
    [
        [[2, 0], [2, 2], [0, 1]],  # duplicate choices, non-self-inverse routing permutation
        [[3, 3], [3, 3], [3, 3]],  # cold experts and maximal skew
        [[0], [0], [2]],
        [],
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dispatch_combine_matches_reference(contract_ops, indices, dtype):
    idx = torch.tensor(indices, dtype=torch.int64).reshape(-1, 2 if not indices else len(indices[0]))
    tokens = (torch.arange(idx.shape[0] * 3).reshape(-1, 3) / 7).to(dtype).requires_grad_()
    weights = (torch.arange(idx.numel()).reshape(idx.shape).float() / 11 + 0.2).requires_grad_()
    ref_tokens = tokens.detach().clone().requires_grad_()
    ref_weights = weights.detach().clone().requires_grad_()
    dispatcher = NPUAllToAllDispatcher(4, local_only=True)
    reference = NCCLAllToAllDispatcher(4, local_only=True)
    actual = dispatcher.dispatch(tokens, idx, weights)
    expected = reference.dispatch(ref_tokens, idx, ref_weights)
    torch.testing.assert_close(actual.tokens, expected.tokens, rtol=0, atol=0)
    torch.testing.assert_close(actual.tokens_per_expert, expected.tokens_per_expert, rtol=0, atol=0)
    assert actual.tokens_per_expert.dtype == torch.int64
    assert actual.tokens_per_expert.device == actual.tokens.device
    assert actual.tokens_per_expert_cpu == expected.tokens_per_expert_cpu
    assert actual.probs is None
    # An expert-specific function catches routing mistakes that identity experts hide.
    expert_scale = torch.arange(1, 5).repeat_interleave(actual.tokens_per_expert)[:, None]
    output = dispatcher.combine(actual.tokens.square() * expert_scale, actual)
    ref_output = reference.combine(expected.tokens.square() * expert_scale, expected)
    torch.testing.assert_close(output, ref_output, rtol=0, atol=0)
    upstream = torch.arange(output.numel()).reshape(output.shape).to(dtype) / 13
    output.backward(upstream)
    ref_output.backward(upstream)
    torch.testing.assert_close(tokens.grad, ref_tokens.grad, rtol=0, atol=0)
    torch.testing.assert_close(weights.grad, ref_weights.grad, rtol=0, atol=0)
    assert [call[0] for call in contract_ops.calls] == ["permute", "unpermute"]
    assert contract_ops.calls[-1][1:] == (torch.float32, torch.float32)


def test_combine_accumulates_and_applies_weights_once_in_fp32(contract_ops):
    dispatcher = NPUAllToAllDispatcher(2, local_only=True)
    tokens = torch.ones(1, 1, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.tensor([[0.12345, 0.54321]], requires_grad=True)
    dispatched = dispatcher.dispatch(tokens, torch.tensor([[1, 0]]), weights)
    expert_output = torch.tensor([[1.125], [19.5]], dtype=torch.bfloat16, requires_grad=True)
    output = dispatcher.combine(expert_output, dispatched)
    expected = (expert_output.float().flip(0).T * weights).sum(1, keepdim=True).to(torch.bfloat16)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    output.float().sum().backward()
    torch.testing.assert_close(weights.grad, torch.tensor([[19.5, 1.125]]), rtol=0, atol=0)


def test_noncontiguous_tokens_indices_and_weights(contract_ops):
    tokens = torch.arange(12).reshape(3, 4).T.float()
    indices = torch.tensor([[2, 1, 0, 3], [0, 1, 2, 3]], dtype=torch.int32).T
    weights = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.9, 0.8, 0.7, 0.6]]).T
    assert not tokens.is_contiguous() and not indices.is_contiguous() and not weights.is_contiguous()
    dispatcher = NPUAllToAllDispatcher(4, local_only=True)
    dispatched = dispatcher.dispatch(tokens, indices, weights)
    output = dispatcher.combine(dispatched.tokens, dispatched)
    torch.testing.assert_close(output, tokens * weights.sum(1, keepdim=True), rtol=0, atol=0)


def test_local_only_does_not_use_default_distributed_group(monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: True)

    def fail(*args):
        raise AssertionError("local_only must not query the default EP group")

    monkeypatch.setattr(dist, "get_world_size", fail)
    assert NPUAllToAllDispatcher(4, local_only=True).ep_size == 1
    with pytest.raises(ValueError, match="local_only"):
        NPUAllToAllDispatcher(4, object(), local_only=True)


def test_expert_count_must_divide_ep_size(monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 3)
    with pytest.raises(ValueError, match="divisible"):
        NPUAllToAllDispatcher(4)


@pytest.mark.parametrize("num_experts", [0, -1, 1.5, True, 16777216])
def test_rejects_invalid_num_experts(num_experts):
    with pytest.raises((ValueError, TypeError), match="num_experts"):
        NPUAllToAllDispatcher(num_experts, local_only=True)


@pytest.mark.parametrize(
    "tokens,indices,weights,message",
    [
        (torch.ones(2, 2, 1), torch.zeros(2, 1, dtype=torch.int64), torch.ones(2, 1), "hidden_states"),
        (torch.ones(2, 2), torch.zeros(2, dtype=torch.int64), torch.ones(2, 1), "topk_idx"),
        (torch.ones(2, 2), torch.zeros(1, 1, dtype=torch.int64), torch.ones(1, 1), "token"),
        (torch.ones(2, 2), torch.zeros(2, 0, dtype=torch.int64), torch.ones(2, 0), "top-k"),
        (torch.ones(2, 2), torch.zeros(2, 513, dtype=torch.int64), torch.ones(2, 513), "top-k"),
        (torch.ones(2, 2), torch.zeros(2, 1), torch.ones(2, 1), "integer"),
        (torch.ones(2, 2), torch.zeros(2, 1, dtype=torch.int64), torch.ones(2, 2), "topk_weights"),
        (torch.ones(2, 2), torch.zeros(2, 1, dtype=torch.int64), torch.ones(2, 1, dtype=torch.int64), "floating"),
        (torch.ones(2, 2, dtype=torch.float64), torch.zeros(2, 1, dtype=torch.int64), torch.ones(2, 1), "dtype"),
        (torch.ones(2, 2), torch.tensor([[-1], [0]]), torch.ones(2, 1), "expert"),
        (torch.ones(2, 2), torch.tensor([[4], [0]]), torch.ones(2, 1), "expert"),
    ],
)
def test_rejects_invalid_routing_contract(contract_ops, tokens, indices, weights, message):
    with pytest.raises((ValueError, TypeError), match=message):
        NPUAllToAllDispatcher(4, local_only=True).dispatch(tokens, indices, weights)


def test_rejects_cpu_without_loading_torch_npu(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch_npu", raising=False)
    with pytest.raises(ValueError, match="NPU"):
        NPUAllToAllDispatcher(4, local_only=True).dispatch(torch.ones(1, 2), torch.tensor([[0]]), torch.ones(1, 1))
    assert "torch_npu" not in sys.modules


def test_missing_fused_operator_is_an_error(monkeypatch):
    monkeypatch.setattr(npu_dispatcher.importlib, "import_module", lambda name: SimpleNamespace())
    with pytest.raises(RuntimeError, match="npu_moe_token_permute"):
        npu_dispatcher._load_npu_ops(torch.device("privateuseone:0"))


def test_fused_kernel_error_is_not_replaced_with_eager(contract_ops):
    def fail(*args, **kwargs):
        raise RuntimeError("unsupported kernel configuration")

    contract_ops.npu_moe_token_permute = fail
    with pytest.raises(RuntimeError, match="unsupported kernel configuration"):
        NPUAllToAllDispatcher(4, local_only=True).dispatch(torch.ones(1, 2), torch.tensor([[0]]), torch.ones(1, 1))


def test_combine_checks_output_contract(contract_ops):
    dispatcher = NPUAllToAllDispatcher(4, local_only=True)
    dispatched = dispatcher.dispatch(torch.ones(1, 2), torch.tensor([[1, 0]]), torch.ones(1, 2))
    with pytest.raises(ValueError, match="expert_output"):
        dispatcher.combine(torch.ones(1, 2), dispatched)
    with pytest.raises(ValueError, match="dispatcher"):
        NPUAllToAllDispatcher(4, local_only=True).combine(torch.ones(2, 2), dispatched)
    with pytest.raises(ValueError, match="dtype"):
        dispatcher.combine(torch.ones(2, 2, dtype=torch.float64), dispatched)


def test_rejects_mixed_devices_before_kernel_call(contract_ops):
    with pytest.raises(ValueError, match="same device"):
        NPUAllToAllDispatcher(4, local_only=True).dispatch(
            torch.ones(1, 2), torch.tensor([[0]], device="meta"), torch.ones(1, 1)
        )
    assert contract_ops.calls == []


def _run_ep2(rank, rendezvous, empty_source):
    # Real Gloo transport and autograd; only the NPU kernel boundary is substituted.
    dist.init_process_group(
        "gloo", store=dist.FileStore(rendezvous, 2), rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        ops = _ContractOps()
        npu_dispatcher._load_npu_ops = lambda device: ops
        idx = torch.tensor([[3, 0], [2, 3], [0, 0]]) if rank == 0 else torch.tensor([[3, 1]])
        if empty_source:
            idx = torch.tensor([[3, 3], [3, 3]]) if rank == 0 else torch.empty((0, 2), dtype=torch.int64)
        tokens = (torch.arange(idx.shape[0] * 3).reshape(-1, 3).float() / 7 + 10 * rank).requires_grad_()
        weights = (torch.arange(idx.numel()).reshape(idx.shape).float() / 11 + 0.2).requires_grad_()
        ref_tokens = tokens.detach().clone().requires_grad_()
        ref_weights = weights.detach().clone().requires_grad_()
        actual_dispatcher = NPUAllToAllDispatcher(4)
        reference = NCCLAllToAllDispatcher(4)
        actual = actual_dispatcher.dispatch(tokens, idx, weights)
        expected = reference.dispatch(ref_tokens, idx, ref_weights)
        torch.testing.assert_close(actual.tokens, expected.tokens, rtol=0, atol=0)
        torch.testing.assert_close(actual.tokens_per_expert, expected.tokens_per_expert, rtol=0, atol=0)
        scale = torch.arange(1 + 2 * rank, 3 + 2 * rank).repeat_interleave(actual.tokens_per_expert)[:, None]
        out = actual_dispatcher.combine(actual.tokens.square() * scale, actual)
        ref_out = reference.combine(expected.tokens.square() * scale, expected)
        torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
        out.sum().backward()
        ref_out.sum().backward()
        torch.testing.assert_close(tokens.grad, ref_tokens.grad, rtol=0, atol=0)
        torch.testing.assert_close(weights.grad, ref_weights.grad, rtol=0, atol=0)
        assert [call[0] for call in ops.calls] == ["permute", "permute", "unpermute", "unpermute"]
    finally:
        destroy_worker_process_group()


@pytest.mark.parametrize("empty_source", [False, True])
@pytest.mark.skipif(sys.platform == "win32", reason="Run the multiprocess Gloo contract on a supported Linux runner")
def test_ep2_gloo_contract_and_backward(tmp_path, empty_source):
    if not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable; this is a CPU transport contract test")
    mp.spawn(_run_ep2, args=(str(tmp_path / "store"), empty_source), nprocs=2, join=True)


def test_real_npu_fused_dispatch_forward_backward():
    """Hardware acceptance: executes actual kernels and asserts profiler evidence, never a CPU double."""
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    tokens = torch.randn(8, 128, device="npu", dtype=torch.bfloat16, requires_grad=True)
    indices = torch.tensor([[3, 0], [2, 2], [0, 1], [3, 1]] * 2, device="npu")
    weights = torch.rand(8, 2, device="npu", dtype=torch.float32, requires_grad=True)
    reference_tokens = tokens.detach().clone().requires_grad_()
    reference_weights = weights.detach().clone().requires_grad_()
    dispatcher = NPUAllToAllDispatcher(4, local_only=True)
    reference = NCCLAllToAllDispatcher(4, local_only=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        dispatched = dispatcher.dispatch(tokens, indices, weights)
        output = dispatcher.combine(dispatched.tokens.square(), dispatched)
        output.float().sum().backward()
        torch.npu.synchronize()
    expected = reference.dispatch(reference_tokens, indices, reference_weights)
    expected_output = reference.combine(expected.tokens.square(), expected)
    expected_output.float().sum().backward()
    torch.testing.assert_close(output, expected_output, rtol=0.02, atol=0.02)
    torch.testing.assert_close(tokens.grad, reference_tokens.grad, rtol=0.02, atol=0.02)
    torch.testing.assert_close(weights.grad, reference_weights.grad, rtol=0.02, atol=0.02)
    keys = [event.key for event in profile.key_averages()]
    assert any("npu_moe_token_permute" in key for key in keys), keys
    assert any("npu_moe_token_unpermute" in key for key in keys), keys
