"""First-order autograd for Ascend's non-quantized, ND grouped matmul.

The API's K-axis mode computes weight gradients; native autograd registration is
not assumed. The capability depends on the installed CANN / torch_npu / device.
There is deliberately no eager or MindSpeed fallback.

Primary references (the actual target environment still needs to be probed):
https://github.com/Ascend/op-plugin/blob/0d8de61cbedd4a10d2fe143a092ab7e8473f9976/docs/zh/custom_APIs/torch_npu/torch_npu-npu_grouped_matmul.md
https://github.com/Ascend/MindSpeed/blob/01b0c9396774bfdf185a140af5ade4a98be9fc02/mindspeed/ops/grouped_matmul_mc2.py
"""

import importlib
from collections import Counter
from typing import Callable, Optional

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable


class NPUGroupedMatmulError(RuntimeError):
    """The installed NPU grouped-matmul path cannot implement the requested operation."""


class _GroupedMatmulKernel:
    """Resolve the optional dependency on first use and count successful native calls.

    ``op`` is a private operator boundary for CPU mathematical tests. Production
    ``NPUExperts`` always resolves the real ``torch_npu.npu_grouped_matmul``.
    """

    def __init__(self, op: Optional[Callable] = None):
        self._op = op
        self.calls = Counter()

    def __call__(self, left, right, counts, *, phase, group_type, expected_shape):
        if self._op is None:
            try:
                torch_npu = importlib.import_module("torch_npu")
            except ImportError as error:
                raise NPUGroupedMatmulError("NPUExperts requires a compatible torch_npu installation") from error
            self._op = getattr(torch_npu, "npu_grouped_matmul", None)
            if not callable(self._op):
                raise NPUGroupedMatmulError("torch_npu.npu_grouped_matmul is unavailable in this installation")
        split_item = 3 if group_type == 2 else 2
        try:
            result = self._op(
                [left],
                [right],
                group_list=counts,
                group_type=group_type,
                group_list_type=1,
                split_item=split_item,
            )
        except (RuntimeError, TypeError, ValueError) as error:
            raise NPUGroupedMatmulError(
                f"NPU grouped matmul {phase} failed (group_type={group_type}, "
                f"group_list_type=1, split_item={split_item}). This backend requires "
                "non-quantized ND M-axis and K-axis grouping, including zero-token experts; "
                "run NPUExperts.probe() on the target CANN/torch_npu/device. No fallback was used."
            ) from error
        if not isinstance(result, (tuple, list)) or len(result) != 1 or not isinstance(result[0], Tensor):
            raise NPUGroupedMatmulError(f"NPU grouped matmul {phase} did not return one Tensor")
        output = result[0]
        if tuple(output.shape) != tuple(expected_shape) or output.dtype != left.dtype or output.device != left.device:
            raise NPUGroupedMatmulError(
                f"NPU grouped matmul {phase} returned unexpected shape/dtype/device: "
                f"{tuple(output.shape)}, {output.dtype}, {output.device}; "
                f"expected {tuple(expected_shape)}, {left.dtype}, {left.device}"
            )
        self.calls[phase] += 1
        return output


class _GroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens: Tensor, weight: Tensor, counts: Tensor, kernel: _GroupedMatmulKernel):
        # Save the layer's parameter itself. Its transpose is only an op argument,
        # so checkpoint/ZeRO saved-tensor hooks keep seeing the original layout.
        ctx.save_for_backward(tokens, weight, counts)
        ctx.kernel = kernel
        ctx.empty = tokens.size(0) == 0
        if ctx.empty:
            return tokens.new_empty((0, weight.size(1)))
        return kernel(
            tokens.contiguous(),
            weight.transpose(1, 2),
            counts,
            phase="forward",
            group_type=0,
            expected_shape=(tokens.size(0), weight.size(1)),
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        tokens, weight, counts = ctx.saved_tensors
        grad_tokens = grad_weight = None
        if ctx.empty:
            if ctx.needs_input_grad[0]:
                grad_tokens = torch.zeros_like(tokens)
            if ctx.needs_input_grad[1]:
                grad_weight = torch.zeros_like(weight)
            return grad_tokens, grad_weight, None, None
        grad_output = grad_output.contiguous()
        if ctx.needs_input_grad[0]:
            grad_tokens = ctx.kernel(
                grad_output,
                weight,
                counts,
                phase="backward_input",
                group_type=0,
                expected_shape=tokens.shape,
            )
        if ctx.needs_input_grad[1]:
            # The API requires a transposed *view* on the left for K-axis mode.
            # dY.T @ X directly gives [E, N, K], the layer's original weight layout.
            grad_weight = ctx.kernel(
                grad_output.transpose(0, 1),
                tokens.contiguous(),
                counts,
                phase="backward_weight",
                group_type=2,
                expected_shape=weight.shape,
            )
        return grad_tokens, grad_weight, None, None


def grouped_linear(tokens: Tensor, weight: Tensor, counts: Tensor, kernel: _GroupedMatmulKernel) -> Tensor:
    """Linear per expert with ``weight[E, out_features, in_features]``; counts are sizes."""
    return _GroupedLinear.apply(tokens, weight, counts, kernel)
