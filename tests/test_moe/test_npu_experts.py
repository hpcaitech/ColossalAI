"""CPU tests exercise the explicit NPU-op boundary; they do not validate an NPU kernel."""

import importlib

import pytest
import torch
import torch.nn.functional as F

from colossalai.moe._npu_grouped_matmul import NPUGroupedMatmulError, _GroupedMatmulKernel, grouped_linear
from colossalai.moe.dispatcher import DispatchOutput
from colossalai.moe.experts import ReferenceExperts
from colossalai.moe.npu_experts import NPUExperts, _expert_mlp, _validate_inputs


class GroupedMatmulDouble:
    """Only replace torch_npu.npu_grouped_matmul with its independent matrix definition."""

    def __init__(self):
        self.calls = []

    def __call__(self, x, weight, *, group_list, group_type, group_list_type, split_item):
        assert group_list_type == 1
        assert len(x) == len(weight) == 1
        self.calls.append((group_type, split_item))
        counts = group_list.tolist()
        if group_type == 0:
            assert split_item == 2
            rows = x[0].split(counts)
            return [torch.cat([part @ matrix for part, matrix in zip(rows, weight[0])])]
        assert group_type == 2 and split_item == 3
        # K-axis grouping: the first input is a transposed view, not a materialized transpose.
        assert x[0].stride(0) == 1
        left, right = x[0].split(counts, dim=1), weight[0].split(counts, dim=0)
        return [torch.stack([a @ b for a, b in zip(left, right)])]


def _inputs(counts, dtype=torch.float64, device="cpu"):
    torch.manual_seed(701)
    tokens = (torch.randn(sum(counts), 16, dtype=dtype, device=device) / 4).requires_grad_()
    gate_up = (torch.randn(len(counts), 64, 16, dtype=dtype, device=device) / 4).requires_grad_()
    down = (torch.randn(len(counts), 16, 32, dtype=dtype, device=device) / 4).requires_grad_()
    return tokens, gate_up, down, torch.tensor(counts, dtype=torch.int64, device=device)


@pytest.mark.parametrize("counts", [[3, 2], [2, 0, 3], [0, 0, 0], [5], [0]])
@pytest.mark.parametrize("act_fn", [F.silu, F.gelu])
def test_experts_math_and_full_gradients_with_boundary_double(counts, act_fn):
    tokens, gate_up, down, sizes = _inputs(counts)
    reference_inputs = [tensor.detach().clone().requires_grad_() for tensor in (tokens, gate_up, down)]
    dispatched = DispatchOutput(tokens=reference_inputs[0], tokens_per_expert=sizes, tokens_per_expert_cpu=counts)
    expected = ReferenceExperts()(dispatched, *reference_inputs[1:], act_fn)
    op = GroupedMatmulDouble()
    kernel = _GroupedMatmulKernel(op)
    actual = _expert_mlp(tokens, sizes, gate_up, down, act_fn, kernel)
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    expected.backward(upstream)
    for actual_input, reference_input in zip((tokens, gate_up, down), reference_inputs):
        torch.testing.assert_close(actual_input.grad, reference_input.grad)
    if sum(counts):
        assert kernel.calls == {"forward": 2, "backward_input": 2, "backward_weight": 2}
        assert op.calls.count((0, 2)) == 4 and op.calls.count((2, 3)) == 2
    else:
        assert not op.calls and not kernel.calls
    for expert, count in enumerate(counts):
        if count == 0:
            assert torch.count_nonzero(gate_up.grad[expert]) == 0
            assert torch.count_nonzero(down.grad[expert]) == 0


def test_grouped_linear_analytical_gradcheck():
    tokens, gate_up, _, sizes = _inputs([2, 0, 1])
    kernel = _GroupedMatmulKernel(GroupedMatmulDouble())
    assert torch.autograd.gradcheck(lambda x, w: grouped_linear(x, w, sizes, kernel), (tokens, gate_up), fast_mode=True)


@pytest.mark.parametrize("needs_tokens,needs_weights", [(True, False), (False, True)])
def test_backward_only_computes_requested_gradients(needs_tokens, needs_weights):
    tokens, weights, _, sizes = _inputs([1, 0, 2])
    tokens.requires_grad_(needs_tokens)
    weights.requires_grad_(needs_weights)
    kernel = _GroupedMatmulKernel(GroupedMatmulDouble())
    grouped_linear(tokens, weights, sizes, kernel).sum().backward()
    assert kernel.calls.get("backward_input", 0) == int(needs_tokens)
    assert kernel.calls.get("backward_weight", 0) == int(needs_weights)


def test_original_parameter_objects_are_saved_and_optimized_in_place():
    tokens, gate_up_data, down_data, sizes = _inputs([1, 0, 2])
    gate_up = torch.nn.Parameter(gate_up_data.detach())
    down = torch.nn.Parameter(down_data.detach())
    original_ids = id(gate_up), id(down)
    original_values = gate_up.detach().clone(), down.detach().clone()
    saved = []

    def pack(tensor):
        saved.append(tensor)
        return tensor

    kernel = _GroupedMatmulKernel(GroupedMatmulDouble())
    optimizer = torch.optim.SGD([gate_up, down], lr=0.01)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        _expert_mlp(tokens, sizes, gate_up, down, F.silu, kernel).sum().backward()
    assert any(tensor is gate_up for tensor in saved)
    assert any(tensor is down for tensor in saved)
    optimizer.step()
    assert (id(gate_up), id(down)) == original_ids
    for parameter, original in zip((gate_up, down), original_values):
        assert not torch.equal(parameter, original)
        torch.testing.assert_close(parameter[1], original[1], atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_supported_dtype_contract(dtype):
    tokens, gate_up, down, sizes = _inputs([2, 0, 3], dtype=dtype)
    _validate_inputs(tokens, sizes, gate_up, down)


@pytest.mark.parametrize(
    "case,error_type,match",
    [
        ("negative", ValueError, "nonnegative"),
        ("row_sum", ValueError, "sum"),
        ("floating_counts", TypeError, "int32 or int64"),
        ("transposed_weights", ValueError, "layout"),
        ("mixed_dtype", TypeError, "same dtype"),
        ("fp64", TypeError, "float16"),
        ("counts_rank", ValueError, "tokens_per_expert"),
    ],
)
def test_invalid_inputs_are_rejected(case, error_type, match):
    tokens, gate_up, down, sizes = _inputs([2, 1], dtype=torch.float32)
    if case == "negative":
        sizes = torch.tensor([4, -1])
    elif case == "row_sum":
        sizes = sizes + 1
    elif case == "floating_counts":
        sizes = sizes.float()
    elif case == "transposed_weights":
        gate_up = gate_up.transpose(1, 2)
    elif case == "mixed_dtype":
        gate_up = gate_up.bfloat16()
    elif case == "fp64":
        tokens, gate_up, down = tokens.double(), gate_up.double(), down.double()
    elif case == "counts_rank":
        sizes = sizes.unsqueeze(0)
    with pytest.raises(error_type, match=match):
        _validate_inputs(tokens, sizes, gate_up, down)


def test_kernel_error_is_explicit_and_never_falls_back():
    tokens, weights, _, sizes = _inputs([2, 1])

    def missing_k_axis(*args, **kwargs):
        if kwargs["group_type"] == 2:
            raise RuntimeError("group_type currently only support -1 and 0")
        return GroupedMatmulDouble()(*args, **kwargs)

    kernel = _GroupedMatmulKernel(missing_k_axis)
    with pytest.raises(NPUGroupedMatmulError, match="backward_weight.*group_type=2"):
        grouped_linear(tokens, weights, sizes, kernel).sum().backward()


def test_public_backend_rejects_cpu_without_importing_torch_npu(monkeypatch):
    original_import = importlib.import_module

    def import_guard(name, *args, **kwargs):
        assert name != "torch_npu", "CPU use must fail before loading the optional NPU dependency"
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", import_guard)
    backend = NPUExperts()
    tokens, gate_up, down, sizes = _inputs([2, 1], dtype=torch.float32)
    dispatched = DispatchOutput(tokens=tokens, tokens_per_expert=sizes)
    with pytest.raises(ValueError, match="NPU"):
        backend(dispatched, gate_up, down, F.silu)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("routing", [[[2, 0], [2, 2], [0, 1]], [[3, 3], [3, 3], [3, 3]], []])
def test_ep1_shared_layer_contract_with_npu_operator_doubles(monkeypatch, dtype, routing):
    """Real shared layer/dispatch/autograd source; CPU doubles only at native NPU op boundaries."""
    import colossalai.moe.npu_dispatcher as npu_dispatcher
    from colossalai.moe.dispatcher import NCCLAllToAllDispatcher
    from colossalai.moe.layer import EPMoELayer
    from colossalai.moe.npu_dispatcher import NPUAllToAllDispatcher
    from tests.test_moe.test_npu_dispatcher import _ContractOps

    class CPUContractExperts(NPUExperts):
        @staticmethod
        def _check_device(tokens):
            assert tokens.device.type == "cpu"

    torch.manual_seed(703)
    permutation_ops = _ContractOps()
    monkeypatch.setattr(npu_dispatcher, "_load_npu_ops", lambda device: permutation_ops)
    experts = CPUContractExperts()
    experts._kernel = _GroupedMatmulKernel(GroupedMatmulDouble())
    actual_layer = EPMoELayer(
        4,
        16,
        32,
        dispatcher=NPUAllToAllDispatcher(4, local_only=True),
        experts=experts,
        device="cpu",
        dtype=dtype,
    )
    reference_layer = EPMoELayer(
        4,
        16,
        32,
        dispatcher=NCCLAllToAllDispatcher(4, local_only=True),
        experts=ReferenceExperts(),
        device="cpu",
        dtype=dtype,
    )
    reference_layer.load_state_dict(actual_layer.state_dict())
    indices = torch.tensor(routing, dtype=torch.int64).reshape(-1, 2)
    tokens = torch.randn(indices.shape[0], 16, dtype=dtype).requires_grad_()
    weights = torch.rand(indices.shape, dtype=torch.float32).requires_grad_()
    reference_tokens, reference_weights = [value.detach().clone().requires_grad_() for value in (tokens, weights)]
    parameters = list(actual_layer.parameters())
    original_ids = [id(parameter) for parameter in parameters]
    assert parameters == [actual_layer.gate_up_proj, actual_layer.down_proj]
    optimizer = torch.optim.SGD(parameters, lr=0.01)
    reference_optimizer = torch.optim.SGD(reference_layer.parameters(), lr=0.01)
    actual = actual_layer(tokens, indices, weights)
    expected = reference_layer(reference_tokens, indices, reference_weights)
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(tokens.grad, reference_tokens.grad)
    torch.testing.assert_close(weights.grad, reference_weights.grad)
    for parameter, reference_parameter in zip(parameters, reference_layer.parameters()):
        torch.testing.assert_close(parameter.grad, reference_parameter.grad)
    optimizer.step()
    reference_optimizer.step()
    assert [id(parameter) for parameter in actual_layer.parameters()] == original_ids
    for parameter, reference_parameter in zip(parameters, reference_layer.parameters()):
        torch.testing.assert_close(parameter, reference_parameter)
    if indices.numel():
        assert experts.kernel_calls == {"forward": 2, "backward_input": 2, "backward_weight": 2}
    else:
        assert not experts.kernel_calls
    assert [call[0] for call in permutation_ops.calls] == ["permute", "unpermute"]


def _require_npu():
    try:
        import torch_npu
    except ImportError:
        pytest.skip("requires torch_npu and a real Ascend NPU; CPU oracle is separate")
    if not torch.npu.is_available():
        pytest.skip("requires a real Ascend NPU")
    return torch_npu


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_real_npu_probe_records_fused_forward_and_both_gradients(dtype):
    _require_npu()
    evidence = NPUExperts().probe(device="npu:0", dtype=dtype)
    assert evidence["kernel_calls"] == {"forward": 2, "backward_input": 2, "backward_weight": 2}
    assert evidence["device"].startswith("npu")
    assert evidence["torch_npu"]


def test_real_npu_profiler_observes_grouped_matmul_in_forward_and_backward():
    """Count host operator dispatches; a device-kernel trace is separate acceptance evidence."""
    _require_npu()
    tokens, gate_up, down, sizes = _inputs([2, 0, 3], dtype=torch.bfloat16, device="npu:0")
    backend = NPUExperts()
    dispatched = DispatchOutput(tokens=tokens, tokens_per_expert=sizes)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        backend(dispatched, gate_up, down, F.silu).sum().backward()
        torch.npu.synchronize()
    grouped_events = [event for event in prof.key_averages() if "npu_grouped_matmul" in event.key]
    assert sum(event.count for event in grouped_events) >= 6
    assert backend.kernel_calls == {"forward": 2, "backward_input": 2, "backward_weight": 2}


def test_real_npu_ep1_shared_layer_matches_reference_with_sgd():
    """Compose real fused dispatch/experts in the shared layer; no process group is required."""
    _require_npu()
    from colossalai.moe.dispatcher import NCCLAllToAllDispatcher
    from colossalai.moe.layer import EPMoELayer
    from colossalai.moe.npu_dispatcher import NPUAllToAllDispatcher

    torch.manual_seed(704)
    device, dtype = "npu:0", torch.bfloat16
    experts = NPUExperts()
    actual_layer = EPMoELayer(
        4,
        128,
        32,
        dispatcher=NPUAllToAllDispatcher(4, local_only=True),
        experts=experts,
        backend="npu",
        device=device,
        dtype=dtype,
    )
    reference_layer = EPMoELayer(
        4,
        128,
        32,
        dispatcher=NCCLAllToAllDispatcher(4, local_only=True),
        experts=ReferenceExperts(),
        device=device,
        dtype=dtype,
    )
    reference_layer.load_state_dict(actual_layer.state_dict())
    # Experts 1 and 3 stay cold; repeated top-k choices also exercise route accumulation.
    indices = torch.tensor([[2, 0], [2, 2], [0, 0], [2, 0]] * 2, device=device, dtype=torch.int64)
    tokens = torch.randn(8, 128, device=device, dtype=dtype).requires_grad_()
    weights = torch.rand(indices.shape, device=device, dtype=torch.float32).requires_grad_()
    reference_tokens, reference_weights = [value.detach().clone().requires_grad_() for value in (tokens, weights)]
    parameters = list(actual_layer.parameters())
    original_ids = [id(parameter) for parameter in parameters]
    original_values = [parameter.detach().clone() for parameter in parameters]
    assert parameters[0] is actual_layer.gate_up_proj
    assert parameters[1] is actual_layer.down_proj
    optimizer = torch.optim.SGD(parameters, lr=0.01)
    reference_optimizer = torch.optim.SGD(reference_layer.parameters(), lr=0.01)

    actual = actual_layer(tokens, indices, weights)
    expected = reference_layer(reference_tokens, indices, reference_weights)
    # The existing BF16 native-experts probe contract, not a cross-device L2 threshold.
    tolerances = {"atol": 5e-3, "rtol": 5e-2}
    torch.testing.assert_close(actual, expected, **tolerances)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(tokens.grad, reference_tokens.grad, **tolerances)
    torch.testing.assert_close(weights.grad, reference_weights.grad, **tolerances)
    for parameter, reference_parameter in zip(parameters, reference_layer.parameters()):
        torch.testing.assert_close(parameter.grad, reference_parameter.grad, **tolerances)
        for cold_expert in (1, 3):
            torch.testing.assert_close(
                parameter.grad[cold_expert], torch.zeros_like(parameter.grad[cold_expert]), atol=0, rtol=0
            )
    optimizer.step()
    reference_optimizer.step()
    assert [id(parameter) for parameter in actual_layer.parameters()] == original_ids
    assert [id(parameter) for parameter in optimizer.param_groups[0]["params"]] == original_ids
    for parameter, reference_parameter, original in zip(parameters, reference_layer.parameters(), original_values):
        torch.testing.assert_close(parameter, reference_parameter, **tolerances)
        for cold_expert in (1, 3):
            torch.testing.assert_close(parameter[cold_expert], original[cold_expert], atol=0, rtol=0)
    assert any(
        not torch.equal(parameter[expert], original[expert])
        for parameter, original in zip(parameters, original_values)
        for expert in (0, 2)
    ), "SGD must update at least one active expert weight"
    assert experts.kernel_calls == {"forward": 2, "backward_input": 2, "backward_weight": 2}
