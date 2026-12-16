"""Stateless Ascend experts implementing the shared :class:`Experts` protocol."""

import importlib
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from ._npu_grouped_matmul import _GroupedMatmulKernel, grouped_linear
from .dispatcher import DispatchOutput

__all__ = ["NPUExperts"]


def _expert_mlp(tokens, counts, gate_up_proj, down_proj, act_fn, kernel):
    gate, up = grouped_linear(tokens, gate_up_proj, counts, kernel).chunk(2, dim=-1)
    return grouped_linear(act_fn(gate) * up, down_proj, counts, kernel)


def _validate_inputs(tokens, counts, gate_up_proj, down_proj):
    if tokens.ndim != 2 or counts.ndim != 1:
        raise ValueError("NPUExperts requires tokens[S,H] and tokens_per_expert[E]")
    if gate_up_proj.ndim != 3 or down_proj.ndim != 3:
        raise ValueError("NPUExperts requires gate_up_proj[E,2I,H] and down_proj[E,H,I]")
    experts, hidden, intermediate = counts.numel(), tokens.size(1), down_proj.size(2)
    if not 1 <= experts <= 1024:
        raise ValueError("NPUExperts supports between 1 and 1024 local expert groups")
    if hidden == 0 or intermediate == 0:
        raise ValueError("NPUExperts requires positive hidden and intermediate sizes")
    if tuple(gate_up_proj.shape) != (experts, 2 * intermediate, hidden) or tuple(down_proj.shape) != (
        experts,
        hidden,
        intermediate,
    ):
        raise ValueError("NPUExperts weights must retain gate/up [E,2I,H] and down [E,H,I] layout")
    if counts.dtype not in (torch.int32, torch.int64):
        raise TypeError("NPUExperts tokens_per_expert must be int32 or int64")
    if any(tensor.device != tokens.device for tensor in (counts, gate_up_proj, down_proj)):
        raise ValueError("NPUExperts tokens, counts and weights must be on the same NPU")
    if tokens.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("NPUExperts supports unquantized float16, bfloat16 and float32 tensors")
    if gate_up_proj.dtype != tokens.dtype or down_proj.dtype != tokens.dtype:
        raise TypeError("NPUExperts tokens and both weights must have the same dtype; cast explicitly before dispatch")
    # Counts are a correctness boundary. These two scalar checks synchronize the
    # device; a future dispatcher contract can remove them after hardware profiling.
    if bool((counts < 0).any().item()) or int(counts.sum().item()) != tokens.size(0):
        raise ValueError("NPUExperts nonnegative expert counts must sum to the number of dispatched rows")


class NPUExperts:
    """Two non-quantized ND ``npu_grouped_matmul`` calls for the local expert MLP.

    The weights remain owned by ``EPMoELayer`` in its original gate/up/down layout.
    This backend neither applies routing probabilities nor EP gradient scaling.
    FP16, BF16 and FP32 inputs require matching weight dtype. Autocast, NZ weights,
    quantization and higher-order derivatives are not provided by this backend.

    Training requires the installed API to support ``group_type=0`` (M-axis) and
    ``group_type=2`` (K-axis), tensor group sizes (``group_list_type=1``), and cold
    experts. This varies by CANN, torch_npu and chip; run :meth:`probe` in the target
    environment before training. Unsupported operations fail explicitly, without
    falling back to per-expert eager computation. Empty batches are graph-connected
    no-ops, producing zero gradients without launching a grouped-matmul kernel.

    Importing or constructing this backend does not import ``torch_npu``.
    """

    def __init__(self):
        self._kernel = _GroupedMatmulKernel()

    @property
    def kernel_calls(self):
        """Successful native calls by phase; host dispatch evidence, not an NPU profile."""
        return dict(self._kernel.calls)

    @staticmethod
    def _check_device(tokens):
        if tokens.device.type not in ("npu", "privateuseone"):
            raise ValueError(f"NPUExperts requires NPU tensors, received {tokens.device}")

    def __call__(
        self, dispatched: DispatchOutput, gate_up_proj: Tensor, down_proj: Tensor, act_fn: Callable[[Tensor], Tensor]
    ) -> Tensor:
        tokens, counts = dispatched.tokens, dispatched.tokens_per_expert
        self._check_device(tokens)
        _validate_inputs(tokens, counts, gate_up_proj, down_proj)
        return _expert_mlp(tokens, counts.to(dtype=torch.int64), gate_up_proj, down_proj, act_fn, self._kernel)

    @torch.enable_grad()
    def probe(self, *, device="npu:0", dtype=torch.bfloat16):
        """Run a tiny forward/dX/dW comparison, including a cold expert, on a real NPU.

        This is an explicit acceptance entry point, never run automatically. It
        returns version and successful-call evidence; a kernel profile is a
        separate check. It does not certify EP communication, optimizer offload,
        numerical behavior at model scale or the target model's memory capacity.
        """
        from .experts import ReferenceExperts

        torch_npu = importlib.import_module("torch_npu")
        counts = torch.tensor([2, 0, 3], device=device, dtype=torch.int64)
        shapes = [(5, 16), (3, 64, 16), (3, 16, 32)]
        inputs = [(torch.randn(shape, device=device, dtype=dtype) / 8).requires_grad_() for shape in shapes]
        reference_inputs = [tensor.detach().clone().requires_grad_() for tensor in inputs]
        before = self.kernel_calls
        dispatched = DispatchOutput(tokens=inputs[0], tokens_per_expert=counts)
        expected_dispatch = DispatchOutput(
            tokens=reference_inputs[0], tokens_per_expert=counts, tokens_per_expert_cpu=[2, 0, 3]
        )
        actual = self(dispatched, *inputs[1:], F.silu)
        expected = ReferenceExperts()(expected_dispatch, *reference_inputs[1:], F.silu)
        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        atol, rtol = {torch.bfloat16: (5e-3, 5e-2), torch.float16: (1e-3, 1e-2), torch.float32: (1e-4, 1e-3)}[dtype]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        for actual_tensor, expected_tensor in zip(inputs, reference_inputs):
            torch.testing.assert_close(actual_tensor.grad, expected_tensor.grad, atol=atol, rtol=rtol)
        for weight in inputs[1:]:
            torch.testing.assert_close(weight.grad[1], torch.zeros_like(weight.grad[1]), atol=0, rtol=0)
        calls = {phase: count - before.get(phase, 0) for phase, count in self.kernel_calls.items()}
        if calls != {"forward": 2, "backward_input": 2, "backward_weight": 2}:
            raise RuntimeError(f"NPU grouped matmul probe did not execute all required fused paths: {calls}")
        return {
            "device": str(inputs[0].device),
            "dtype": str(dtype),
            "torch": torch.__version__,
            "torch_npu": getattr(torch_npu, "__version__", "unknown"),
            "kernel_calls": calls,
            "atol": atol,
            "rtol": rtol,
        }
