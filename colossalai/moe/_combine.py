"""Shared differentiable combine arithmetic; this module does not provide a fused kernel."""

import torch
from torch import Tensor


def validate_combine_mode(mode: str) -> str:
    if not isinstance(mode, str) or mode not in ("fp32", "hf_eager"):
        raise ValueError(f"Unsupported combine_mode {mode!r}; expected 'fp32' or 'hf_eager'")
    return mode


def hf_eager_combine(slot_outputs: Tensor, topk_idx: Tensor, weights: Tensor) -> Tensor:
    """Combine ``[tokens, top_k, hidden]`` outputs with HF eager rounding.

    Each token's contributions visit global expert ids in stable ascending order.
    Multiplication keeps PyTorch's input type promotion, then rounds to the expert
    output dtype before each addition in that same dtype. There are at most
    ``top_k`` addition rounds, rather than a loop over the global expert count.

    Equal expert ids retain their original slot order. This defines duplicate
    routes deterministically; it does not promise bitwise equivalence to an HF
    ``index_add`` with repeated destination indices and atomic accumulation.
    Autograd retains both the expert-output and routing-weight paths. This is a
    correctness path, not evidence of fused combine or device performance.
    """
    if slot_outputs.ndim != 3 or topk_idx.ndim != 2 or weights.ndim != 2:
        raise ValueError("hf_eager combine requires slot_outputs[T,K,H], topk_idx[T,K] and weights[T,K]")
    if slot_outputs.shape[:2] != topk_idx.shape or weights.shape != topk_idx.shape or topk_idx.shape[1] == 0:
        raise ValueError("hf_eager combine requires matching token/top-k shapes and top-k > 0")
    if not slot_outputs.is_floating_point() or not weights.is_floating_point():
        raise TypeError("hf_eager combine requires floating point outputs and weights")
    if topk_idx.dtype not in (torch.int32, torch.int64):
        raise TypeError("hf_eager combine requires int32 or int64 expert ids")
    if slot_outputs.device != topk_idx.device or weights.device != slot_outputs.device:
        raise ValueError("hf_eager combine outputs, expert ids and weights must be on the same device")
    order = torch.argsort(topk_idx, dim=1, stable=True)
    ordered_outputs = slot_outputs.gather(1, order.unsqueeze(-1).expand_as(slot_outputs))
    ordered_weights = weights.gather(1, order)
    weighted = (ordered_outputs * ordered_weights.unsqueeze(-1)).to(slot_outputs.dtype)
    result = torch.zeros_like(slot_outputs[:, 0])
    for contribution in weighted.unbind(dim=1):
        result = result + contribution
    return result
