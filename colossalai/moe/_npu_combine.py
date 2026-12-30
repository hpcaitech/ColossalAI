"""NPU fused forward for the HF eager MoE combine rounding contract.

This is a forward fusion with first-order autograd, not a fused backward.
The backward deliberately uses PyTorch's promoted multiply and hidden-axis sum:
replacing its low-precision reduction requires a separate device validation.
Triton and its Ascend backend are imported only when a nonempty NPU input runs.
There is no eager fallback when the optional dependency or compilation fails.

Primary API references (the installed toolchain still needs device acceptance):
https://triton-ascend.readthedocs.io/en/v3.6.0/python-api/generated/triton.language.cast.html
https://triton-ascend.readthedocs.io/en/v3.6.0/python-api/generated/triton.language.static_range.html
https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/tutorials/01-vector-add.py
"""

import importlib
from functools import lru_cache

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

__all__ = ["NPU_HF_EAGER_MAX_TOP_K", "npu_hf_eager_combine"]

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
NPU_HF_EAGER_MAX_TOP_K = 8


def _validate_inputs(slot_outputs: Tensor, topk_idx: Tensor, weights: Tensor) -> None:
    if slot_outputs.ndim != 3 or slot_outputs.shape[-1] == 0:
        raise ValueError("slot_outputs must have shape [tokens, top-k, hidden] with hidden > 0")
    if not 1 <= slot_outputs.shape[1] <= NPU_HF_EAGER_MAX_TOP_K:
        raise ValueError(f"NPU HF eager combine supports top-k in [1, {NPU_HF_EAGER_MAX_TOP_K}]")
    if topk_idx.shape != slot_outputs.shape[:2] or weights.shape != topk_idx.shape:
        raise ValueError("topk_idx and weights must have shape [tokens, top-k] matching slot_outputs")
    if topk_idx.dtype not in (torch.int32, torch.int64):
        raise TypeError("topk_idx must have int32 or int64 dtype")
    if slot_outputs.dtype not in _DTYPES or weights.dtype not in _DTYPES:
        raise TypeError("slot_outputs and weights must have float16, bfloat16 or float32 dtype")
    if topk_idx.device != slot_outputs.device or weights.device != slot_outputs.device:
        raise ValueError("slot_outputs, topk_idx and weights must be on the same device")
    if not all(tensor.is_contiguous() for tensor in (slot_outputs, topk_idx, weights)):
        raise ValueError("slot_outputs, topk_idx and weights must be contiguous")


@lru_cache(maxsize=1)
def _load_forward_kernel():
    try:
        triton = importlib.import_module("triton")
        tl = importlib.import_module("triton.language")
        importlib.import_module("triton.backends.ascend")
    except ImportError as error:
        raise RuntimeError("NPU HF eager combine requires triton-ascend; no fallback was used") from error

    @triton.jit
    def forward_kernel(Slots, Indices, Weights, Output, H: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
        # Cast before multiplication: ordinary training shapes can have more
        # than 2**31 elements even though each grid dimension fits in int32.
        token = tl.program_id(0).to(tl.int64)
        offsets = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offsets < H
        output_dtype: tl.constexpr = Output.dtype.element_ty
        result = tl.full((BLOCK,), 0, tl.float32).to(output_dtype)
        previous_expert = tl.full((), -9223372036854775808, tl.int64)
        previous_slot = tl.full((), -1, tl.int32)
        for _ in tl.static_range(K):
            selected_expert = tl.full((), 9223372036854775807, tl.int64)
            selected_slot = tl.full((), K, tl.int32)
            # Select the next (global expert id, original slot) lexicographically.
            # A tie keeps original slot order, including duplicate routes.
            for candidate in tl.static_range(K):
                expert = tl.load(Indices + token * K + candidate).to(tl.int64)
                eligible = (expert > previous_expert) | ((expert == previous_expert) & (candidate > previous_slot))
                earlier = (expert < selected_expert) | ((expert == selected_expert) & (candidate < selected_slot))
                select = eligible & earlier
                selected_expert = tl.where(select, expert, selected_expert)
                selected_slot = tl.where(select, candidate, selected_slot)
            value = tl.load(Slots + (token * K + selected_slot) * H + offsets, mask, other=0).to(tl.float32)
            weight = tl.load(Weights + token * K + selected_slot).to(tl.float32)
            # For the supported input dtypes, the multiplication's promoted dtype
            # is either output_dtype or fp32. Rounding to output_dtype is therefore
            # the same as promoted multiply followed by the HF output cast.
            product = (value * weight).to(output_dtype)
            result = (result.to(tl.float32) + product.to(tl.float32)).to(output_dtype)
            previous_expert = selected_expert
            previous_slot = selected_slot
        tl.store(Output + token * H + offsets, result, mask)

    return triton, forward_kernel


def _forward(slot_outputs: Tensor, topk_idx: Tensor, weights: Tensor) -> Tensor:
    tokens, top_k, hidden = slot_outputs.shape
    output = slot_outputs.new_empty((tokens, hidden))
    if tokens:
        triton, kernel = _load_forward_kernel()
        # Keep separate multiply/add operations even for fp32. Do not catch a
        # compiler/runtime exception: the original diagnostic must reach callers.
        kernel[(tokens, triton.cdiv(hidden, 256))](
            slot_outputs, topk_idx, weights, output, H=hidden, K=top_k, BLOCK=256, enable_fp_fusion=False
        )
    return output


def _combine_backward(grad_output, slot_outputs, weights, need_slots, need_weights):
    promoted_dtype = torch.promote_types(slot_outputs.dtype, weights.dtype)
    # The cast of each weighted product in forward has its own backward cast.
    # In particular fp32 routing weights must never be rounded to slot dtype.
    upstream = grad_output.to(promoted_dtype).unsqueeze(1)
    grad_slots = grad_weights = None
    if need_slots:
        grad_slots = (upstream * weights.to(promoted_dtype).unsqueeze(-1)).to(slot_outputs.dtype)
    if need_weights:
        # Preserve multiply rounding BEFORE reduction. An fp32 multiply followed
        # by one final bf16 cast is a different derivative from HF's bf16 mul.
        products = upstream * slot_outputs.to(promoted_dtype)
        grad_weights = products.sum(dim=-1).to(weights.dtype)
    return grad_slots, grad_weights


class _NPUHFEagerCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, slot_outputs, topk_idx, weights):
        ctx.save_for_backward(slot_outputs, weights)
        return _forward(slot_outputs, topk_idx, weights)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        slot_outputs, weights = ctx.saved_tensors
        grad_slots, grad_weights = _combine_backward(
            grad_output, slot_outputs, weights, ctx.needs_input_grad[0], ctx.needs_input_grad[2]
        )
        return grad_slots, None, grad_weights


def npu_hf_eager_combine(slot_outputs: Tensor, topk_idx: Tensor, weights: Tensor) -> Tensor:
    """Combine ``[T,K,H]`` restored slots in ascending global-expert order.

    Each weighted product and each addition is cast to ``slot_outputs.dtype``.
    Equal expert ids retain original slot order. Caller supplies valid global ids
    (the dispatcher validates their range) and contiguous tensors on one NPU.
    Slots and weights independently support BF16/FP16/FP32, with PyTorch promotion
    in the backward. This first-order implementation supports ``1 <= K <= 8``;
    other shapes or missing Triton-Ascend raise instead of falling back.
    """
    _validate_inputs(slot_outputs, topk_idx, weights)
    if slot_outputs.device.type not in ("npu", "privateuseone"):
        raise ValueError(f"npu_hf_eager_combine requires NPU inputs, got {slot_outputs.device}")
    return _NPUHFEagerCombine.apply(slot_outputs, topk_idx, weights)
