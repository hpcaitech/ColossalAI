"""Counting the FLOPs a model runs: the matmuls through ``torch.utils.flop_counter.FlopCounterMode``, attention from
its shapes through ``AttentionCounter``.

Two ways to count, both used by the tool:

- on the meta device, before measuring (``metrics.compute.count_flops``): attention is replaced by a stand-in that
  computes nothing, so a model of any size is counted in seconds and without memory;
- on the devices, in one extra, untimed step of a measurement (``count_on_device``), for a model whose computation
  depends on values the meta device does not have: a MoE layer routes each token by its router's scores, and only a
  real step with real weights runs the experts it picks. Attention then runs for real and is counted on the side.

In both, attention is counted as its module declares it (causal, sliding window), not as the kernel's own FLOPs
formula would: a fused causal kernel skips half the score matrix, which ``FlopCounterMode``'s formulas do not know.
"""

import contextlib
from math import prod
from typing import Any, Callable, Dict, Mapping, Optional, Tuple
from unittest import mock

import torch
from torch.utils.flop_counter import FlopCounterMode, flop_registry


class _GlobalOnlyTracker:
    """The tracker protocol used by Torch 2.5 and 2.13, without module or autograd hooks."""

    def __init__(self):
        self.parents = {"Global"}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def __getattr__(self, name):
        # Fail if another runtime needs more tracker state; never return a partial count.
        raise RuntimeError(f"torch {torch.__version__} FlopCounterMode requires unsupported tracker attribute {name!r}")


def _global_flop_counter(custom_mapping: Mapping[Any, Callable[..., int]]) -> FlopCounterMode:
    """Keep Torch's dispatch/formulas and Global/operator counts, without module attribution.

    ``mod_tracker`` is an internal Torch protocol. Validate it explicitly instead of falling back to hooks or
    reduced FLOP coverage when an installed runtime does not support this adapter.
    """
    counter = _FlopCounter(display=False, custom_mapping=custom_mapping)
    try:
        tracker = counter.mod_tracker
        if (
            "Global" not in tracker.parents
            or not callable(tracker.__enter__)
            or not callable(tracker.__exit__)
            or not callable(counter._count_flops)
            or not callable(counter.get_total_flops)
        ):
            raise TypeError("missing Global tracker protocol")
        counter.mod_tracker = _GlobalOnlyTracker()
    except (AttributeError, TypeError) as error:
        raise RuntimeError(
            f"torch {torch.__version__} FlopCounterMode does not support benchmark Global FLOP counting"
        ) from error
    return counter


def attended_pairs(q_len: int, kv_len: int, causal: bool, window: Optional[int] = None) -> float:
    """Query-key pairs an attention computes: all of them; half for a causal mask; for a causal sliding window of
    ``window`` keys, ``q_len · window − window² / 2`` (the first ``window`` queries see fewer keys), which is half of
    the full matrix when the window covers the whole sequence."""
    if not causal:
        return q_len * kv_len
    if window is None or window >= kv_len:
        return q_len * kv_len / 2
    return q_len * window - window * window / 2


class _Attention(torch.autograd.Function):
    """Stands in for attention on the meta device: outputs and gradients of the right shapes, no computation."""

    @staticmethod
    def forward(ctx, counter, causal, window, query, key, value):
        ctx.counter, ctx.causal, ctx.window = counter, causal, window
        ctx.shapes = (query.shape, key.shape, value.shape)
        counter.add(*ctx.shapes, causal=causal, window=window, backward=False)
        return query.new_empty(*query.shape[:-1], value.shape[-1])

    @staticmethod
    def backward(ctx, grad):
        ctx.counter.add(*ctx.shapes, causal=ctx.causal, window=ctx.window, backward=True)
        return (None, None, None, *(grad.new_zeros(shape) for shape in ctx.shapes))


class _FlopCounter(FlopCounterMode):
    """``FlopCounterMode`` that can pause counting around operations accounted for separately (such as math SDPA)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._paused = 0

    @contextlib.contextmanager
    def paused(self):
        self._paused += 1
        try:
            yield
        finally:
            self._paused -= 1

    def _count_flops(self, func_packet, out, args, kwargs):
        if self._paused:
            return out
        return super()._count_flops(func_packet, out, args, kwargs)


def _detach_leaf(tensor: Any) -> Any:
    if not isinstance(tensor, torch.Tensor):
        return tensor
    detached = tensor.detach()
    if tensor.requires_grad:
        detached.requires_grad_(True)
    return detached


class _UncountedSDPA(torch.autograd.Function):
    """Run ``scaled_dot_product_attention`` with ``FlopCounterMode`` paused in both forward and backward so a
    math-SDPA fallback (which decomposes into ``bmm``) is not counted on top of :class:`AttentionCounter`."""

    @staticmethod
    def forward(ctx, counter, sdpa_fn, kwargs, query, key, value, attn_mask):
        detached = tuple(_detach_leaf(t) for t in (query, key, value, attn_mask))
        with torch.enable_grad(), counter.paused():
            out = sdpa_fn(detached[0], detached[1], detached[2], attn_mask=detached[3], **kwargs)
        ctx.counter = counter
        ctx.req_indices = [i for i, t in enumerate(detached) if isinstance(t, torch.Tensor) and t.requires_grad]
        ctx.req_tensors = tuple(detached[i] for i in ctx.req_indices)
        ctx.out = out
        return out.detach()

    @staticmethod
    def backward(ctx, grad_out):
        grads = [None, None, None, None]
        if ctx.req_tensors and ctx.out.requires_grad:
            with torch.enable_grad(), ctx.counter.paused():
                computed = torch.autograd.grad(ctx.out, ctx.req_tensors, grad_out)
            for idx, grad in zip(ctx.req_indices, computed):
                grads[idx] = grad
        ctx.out = None
        ctx.req_tensors = None
        return (None, None, None, *grads)


class AttentionCounter:
    """Adds up the FLOPs of attention's score and value products from each call's shapes:
    ``2 · batch · heads · pairs · (head_dim + v_dim)`` forward, twice that backward, where ``pairs`` is
    ``attended_pairs``.

    It replaces two entry points (``patched``):

    - ``hf_attention``, the ``"sdpa"`` attention of transformers (``AttentionInterface``), which is given the
      attention module: causality and the sliding window come from the module's own ``is_causal`` and
      ``sliding_window``, as transformers itself decides them, whatever mask tensor it passes;
    - ``sdpa``, ``torch.nn.functional.scaled_dot_product_attention`` called directly: only ``is_causal`` tells. A call
      with a mask tensor and ``is_causal=False`` is counted whole, as the mask's values are not looked at, and counted
      in ``unseen_masks``, so that the report can say the count may overstate it.

    With ``compute=False`` (the meta device) the calls are replaced by a stand-in; with ``compute=True`` (a real step)
    they run, and their backward is counted when the gradient reaches their output. Under gradient checkpointing the
    recomputed forward then counts once more and its backward does not: the hardware FLOPs."""

    def __init__(self, compute: bool = False, counter: Optional[_FlopCounter] = None):
        self.compute, self.flops, self.unseen_masks = compute, 0, 0
        self._counter = counter
        self._hf_sdpa: Optional[Callable] = None
        # inside transformers' own sdpa, which calls scaled_dot_product_attention: counted once, by hf_attention
        self._inside_hf = False
        self._sdpa = torch.nn.functional.scaled_dot_product_attention

    def _run_sdpa(self, query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        sdpa_kwargs = {"dropout_p": dropout_p, "is_causal": is_causal, **kwargs}
        if self._counter is None:
            return self._sdpa(query, key, value, attn_mask=attn_mask, **sdpa_kwargs)
        tensors = (query, key, value, attn_mask)
        if torch.is_grad_enabled() and any(isinstance(t, torch.Tensor) and t.requires_grad for t in tensors):
            return _UncountedSDPA.apply(self._counter, self._sdpa, sdpa_kwargs, query, key, value, attn_mask)
        with self._counter.paused():
            return self._sdpa(query, key, value, attn_mask=attn_mask, **sdpa_kwargs)

    def hf_attention(self, module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
        causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
        window = kw.get("sliding_window") or getattr(module, "sliding_window", None)
        if not self.compute:
            # transformers returns (batch, q_len, heads, v_dim) and no weights
            return _Attention.apply(self, causal, window, query, key, value).transpose(1, 2), None
        extra = {} if is_causal is None else {"is_causal": is_causal}
        self._inside_hf = True
        try:
            output, weights = self._hf_sdpa(
                module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **extra, **kw
            )
        finally:
            self._inside_hf = False
        self._count_running(query.shape, key.shape, value.shape, causal, window, output)
        return output, weights

    def sdpa(self, query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        if self._inside_hf:
            return self._run_sdpa(
                query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs
            )
        if attn_mask is not None and not is_causal:
            self.unseen_masks += 1
        if not self.compute:
            return _Attention.apply(self, is_causal, None, query, key, value)
        output = self._run_sdpa(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs
        )
        self._count_running(query.shape, key.shape, value.shape, is_causal, None, output)
        return output

    def add(self, query, key, value, causal: bool, window: Optional[int], backward: bool):
        *batch, q_len, head_dim = query
        products = 2 * attended_pairs(q_len, key[-2], causal, window) * (head_dim + value[-1])
        for size in batch:
            products *= size
        self.flops += int(2 * products if backward else products)

    def _count_running(self, query, key, value, causal, window, output):
        self.add(query, key, value, causal, window, backward=False)
        if output.requires_grad:
            output.register_hook(lambda grad: self.add(query, key, value, causal, window, backward=True))

    def patched(self):
        """Replaces both entry points for every model while counting."""
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(torch.nn.functional, "scaled_dot_product_attention", self.sdpa))
        try:
            from transformers.modeling_utils import AttentionInterface
        except ImportError:
            return stack
        self._hf_sdpa = AttentionInterface._global_mapping["sdpa"]
        stack.enter_context(mock.patch.dict(AttentionInterface._global_mapping, {"sdpa": self.hf_attention}))
        return stack


def _zero(*args, **kwargs) -> int:
    return 0


# the attention kernels FlopCounterMode knows: counted by AttentionCounter instead, as the module declares them
_KERNEL_ATTENTION = {op: _zero for op in flop_registry if "attention" in str(op)}


def grouped_mm_flops(a_shape, b_shape, *args, out_shape=None, **kwargs) -> int:
    """FLOPs of ``torch._grouped_mm``, which FlopCounterMode does not know: one matmul per group, the groups
    splitting the rows (2-D x 3-D, as the experts of a MoE layer each take their tokens), the reduced dimension
    (2-D x 2-D, their weight gradients) or the columns (3-D x 2-D), or a batch of them (3-D x 3-D)."""
    if len(a_shape) == 2 and len(b_shape) == 3:
        return 2 * a_shape[0] * a_shape[1] * b_shape[2]
    if len(a_shape) == 2 and len(b_shape) == 2:
        return 2 * a_shape[0] * a_shape[1] * b_shape[1]
    if len(a_shape) == 3 and len(b_shape) == 3:
        return 2 * a_shape[0] * a_shape[1] * a_shape[2] * b_shape[2]
    return 2 * a_shape[1] * a_shape[2] * b_shape[1]


# operators FlopCounterMode does not know, counted for every model
BUILTIN_FORMULAS = {torch.ops.aten._grouped_mm: grouped_mm_flops} if hasattr(torch.ops.aten, "_grouped_mm") else {}


def npu_grouped_mm_flops(
    x_shapes, weight_shapes, *, group_type=None, group_list_type=0, split_item=0, out_shape=None, **kwargs
) -> int:
    """The single-tensor ND layouts used by N2's GMM forward, dInput and dWeight.

    Expert groups partition M (forward/dInput) or K (dWeight), so the expert
    count must not multiply the total routed-row count a second time. Other
    layouts fail explicitly; their work must not be guessed into an MFU check.
    """
    quantization = (
        "scale",
        "offset",
        "antiquant_scale",
        "antiquant_offset",
        "per_token_scale",
        "activation_quant_scale",
        "activation_quant_offset",
        "x_dtype",
        "weight_dtype",
    )
    if (
        len(x_shapes) != 1
        or len(weight_shapes) != 1
        or group_list_type != 1
        or any(kwargs.get(name) is not None for name in quantization)
    ):
        raise ValueError("NPU grouped matmul FLOPs require N2's single-tensor, non-quantized size-list layout")
    left, right = x_shapes[0], weight_shapes[0]
    if group_type == 0 and split_item == 2 and len(left) == 2 and len(right) == 3 and left[1] == right[1]:
        output = (left[0], right[2])
        flops = 2 * left[0] * left[1] * right[2]
    elif group_type == 2 and split_item == 3 and len(left) == len(right) == 2 and left[1] == right[0]:
        output = None  # Its leading expert dimension is determined by the size list's values.
        flops = 2 * left[0] * left[1] * right[1]
        if out_shape is not None and (
            len(out_shape) != 1 or len(out_shape[0]) != 3 or tuple(out_shape[0][1:]) != (left[0], right[1])
        ):
            raise ValueError("NPU grouped matmul dWeight returned an unsupported output shape")
    else:
        raise ValueError("NPU grouped matmul FLOPs do not cover this grouping or tensor layout")
    if output is not None and out_shape is not None and (len(out_shape) != 1 or tuple(out_shape[0]) != output):
        raise ValueError("NPU grouped matmul returned an unsupported output shape")
    return flops


def matmul_backward_flops(grad_shape, self_shape, other_shape, mask, *, out_shape=None, **kwargs) -> int:
    """Matrix products in an opaque ``aten.matmul_backward``, including batched linear inputs.

    Each requested input gradient costs one product with the forward's M/K/N
    dimensions. Broadcast reductions, like other elementwise work, are excluded.
    Vector matmul is a different contract and is deliberately not guessed here.
    """
    if (
        len(self_shape) < 2
        or len(other_shape) < 2
        or self_shape[-1] != other_shape[-2]
        or len(mask) != 2
        or any(not isinstance(value, bool) for value in mask)
    ):
        raise ValueError("matmul backward FLOPs require matrix inputs and a two-boolean gradient mask")
    try:
        batch = torch.broadcast_shapes(self_shape[:-2], other_shape[:-2])
    except RuntimeError as error:
        raise ValueError("matmul backward input batches do not broadcast") from error
    if tuple(grad_shape) != (*batch, self_shape[-2], other_shape[-1]):
        raise ValueError("matmul backward output gradient has an unsupported shape")
    if out_shape is not None and (
        len(out_shape) != 2
        or any(
            requested and (actual is None or tuple(actual) != tuple(expected))
            for requested, actual, expected in zip(mask, out_shape, (self_shape, other_shape))
        )
    ):
        raise ValueError("matmul backward returned an unsupported requested-gradient shape")
    return 2 * prod(batch) * self_shape[-2] * self_shape[-1] * other_shape[-1] * sum(mask)


def builtin_flop_formulas() -> Dict[Any, Callable[..., int]]:
    """Built-in FLOP formulas, including custom ops registered lazily when transformers MoE modules are imported."""
    formulas = dict(BUILTIN_FORMULAS)
    transformers_ops = getattr(torch.ops, "transformers", None)
    fallback = getattr(transformers_ops, "grouped_mm_fallback", None) if transformers_ops is not None else None
    if fallback is not None:
        formulas[fallback] = grouped_mm_flops
    # Discover native operators without importing optional device extensions.
    npu_grouped_mm = getattr(torch.ops.npu, "npu_grouped_matmul", None)
    if npu_grouped_mm is not None:
        formulas[npu_grouped_mm] = npu_grouped_mm_flops
    # Some device implementations keep backward opaque instead of exposing mm/bmm.
    # Let an upstream formula take precedence when a newer runtime supplies one.
    matmul_backward = getattr(torch.ops.aten, "matmul_backward", None)
    if matmul_backward is not None and matmul_backward not in flop_registry:
        formulas[matmul_backward] = matmul_backward_flops
    return formulas


def count_on_device(run_step: Callable[[], Any], flop_formulas: Mapping[Any, Callable[..., int]]) -> Tuple[int, int]:
    """The FLOPs ``run_step()`` runs on this rank, and the attention calls whose masks were not looked at."""
    counter = _global_flop_counter({**_KERNEL_ATTENTION, **builtin_flop_formulas(), **flop_formulas})
    attention = AttentionCounter(compute=True, counter=counter)
    with counter, attention.patched():
        run_step()
    return counter.get_total_flops() + attention.flops, attention.unseen_masks
