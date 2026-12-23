"""Experts backends: the SwiGLU MLPs of the local experts, run on the rows of a :class:`DispatchOutput`.

Backends are stateless; the weights belong to the layer and use the transformers v5 layout:
``gate_up_proj`` ``[E_local, 2 * I, H]`` (gate rows first) and ``down_proj`` ``[E_local, H, I]``.
Outputs are not multiplied by the routing weights: the dispatcher's ``combine`` does that.
"""

from typing import Callable, Protocol, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from colossalai.tensor.composite_param_op import gemini_param_op

from .dispatcher import DispatchOutput

__all__ = ["Experts", "GroupedMMExperts", "ReferenceExperts"]

ActFn = Callable[[Tensor], Tensor]


@gemini_param_op
def _grouped_linear(tokens: Tensor, weight: Tensor, offs: Tensor, *, autocast: bool = False) -> Tensor:
    # _grouped_mm does not follow linear's AMP policy. Cast inside each projection
    # so gate and up also return separate FP32 input gradients to the residual stream.
    if autocast and tokens.dtype != torch.float64 and torch.is_autocast_enabled(tokens.device.type):
        dtype = torch.get_autocast_dtype(tokens.device.type)
        tokens, weight = tokens.to(dtype), weight.to(dtype)
    return torch._grouped_mm(tokens, weight.transpose(1, 2), offs=offs)


@gemini_param_op
def _separate_gate_up(tokens: Tensor, weight: Tensor, offs: Tensor) -> tuple:
    # Keep the packed parameter inside one Gemini hook scope. Separate GEMMs round
    # the two input gradients independently before adding them, as in LLaDA2.
    gate, up = weight.chunk(2, dim=1)
    return _grouped_linear(tokens, gate, offs, autocast=True), _grouped_linear(tokens, up, offs, autocast=True)


@gemini_param_op
def _reference_experts_mlp(
    tokens: Tensor,
    gate_up_proj: Tensor,
    down_proj: Tensor,
    counts: Sequence[int],
    act_fn: ActFn,
    split_gate_up: bool = False,
) -> Tensor:
    outputs = []
    for expert, rows in enumerate(tokens.split(counts)):
        if split_gate_up:
            gate_weight, up_weight = gate_up_proj[expert].chunk(2)
            gate, up = F.linear(rows, gate_weight), F.linear(rows, up_weight)
        else:
            gate, up = F.linear(rows, gate_up_proj[expert]).chunk(2, dim=-1)
        outputs.append(F.linear(act_fn(gate) * up, down_proj[expert]))
    if not outputs:
        return tokens.new_zeros(0, down_proj.size(1))
    output = torch.cat(outputs)
    return output.to(tokens.dtype) if split_gate_up else output


class Experts(Protocol):
    def __call__(self, dispatched: DispatchOutput, gate_up_proj: Tensor, down_proj: Tensor, act_fn: ActFn) -> Tensor:
        """Return ``[S, H]``, one output row per row of ``dispatched.tokens``, in the same order."""


def _torch_version() -> tuple:
    return tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])


class GroupedMMExperts:
    """All local experts in two ``torch._grouped_mm`` calls by default (torch >= 2.8).

    Set ``split_gate_up=True`` to match separate linear projection rounding, including
    autocast, and scatter the down projection into the input dtype before combining.
    Before torch 2.11, ``_grouped_mm`` needs every group's row count to be a multiple of 8 (16 bytes in bf16), so the
    rows are padded per expert and the padding is dropped afterwards.
    """

    def __init__(self, *, split_gate_up: bool = False):
        self.split_gate_up = split_gate_up
        if _torch_version() < (2, 8) or not hasattr(torch, "_grouped_mm"):
            raise RuntimeError(f"GroupedMMExperts needs torch >= 2.8, got {torch.__version__}; use ReferenceExperts")
        self.align = 1 if _torch_version() >= (2, 11) else 8

    def __call__(self, dispatched: DispatchOutput, gate_up_proj: Tensor, down_proj: Tensor, act_fn: ActFn) -> Tensor:
        tokens, counts = dispatched.tokens, dispatched.tokens_per_expert
        if self.align == 1:
            return self._mlp(tokens, counts, gate_up_proj, down_proj, act_fn, self.split_gate_up)
        num_experts = counts.numel()
        padded_counts = (counts + self.align - 1) // self.align * self.align
        start = torch.cumsum(counts, 0) - counts
        padded_start = torch.cumsum(padded_counts, 0) - padded_counts
        row_expert = torch.arange(num_experts, device=tokens.device).repeat_interleave(
            counts, output_size=tokens.size(0)
        )
        dest = torch.arange(tokens.size(0), device=tokens.device) - start[row_expert] + padded_start[row_expert]
        padded = tokens.new_zeros(tokens.size(0) + (self.align - 1) * num_experts, tokens.size(1))
        padded = padded.index_copy(0, dest, tokens)
        return self._mlp(padded, padded_counts, gate_up_proj, down_proj, act_fn, self.split_gate_up)[dest]

    @staticmethod
    def _mlp(
        tokens: Tensor,
        counts: Tensor,
        gate_up_proj: Tensor,
        down_proj: Tensor,
        act_fn: ActFn,
        split_gate_up: bool = False,
    ) -> Tensor:
        offs = torch.cumsum(counts, 0).to(torch.int32)
        if split_gate_up:
            gate, up = _separate_gate_up(tokens, gate_up_proj, offs)
        else:
            gate, up = _grouped_linear(tokens, gate_up_proj, offs).chunk(2, dim=-1)
        output = _grouped_linear(act_fn(gate) * up, down_proj, offs, autocast=split_gate_up)
        return output.to(tokens.dtype) if split_gate_up else output


class ReferenceExperts:
    """Per-expert reference. Use ``split_gate_up=True`` to match separate projection rounding."""

    def __init__(self, *, split_gate_up: bool = False):
        self.split_gate_up = split_gate_up

    def __call__(self, dispatched: DispatchOutput, gate_up_proj: Tensor, down_proj: Tensor, act_fn: ActFn) -> Tensor:
        counts = dispatched.tokens_per_expert_cpu
        if counts is None:
            counts = dispatched.tokens_per_expert.tolist()
        return _reference_experts_mlp(dispatched.tokens, gate_up_proj, down_proj, counts, act_fn, self.split_gate_up)
