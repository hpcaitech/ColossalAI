"""Utilities for an experimental flattened ZeRO-2 parameter partition.

All offsets and sizes are measured in tensor elements, not bytes.  These helpers
make no assumptions about optimizer state or parameter ownership outside a plan.
"""

import math
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
from torch import Tensor


@dataclass
class FlatPartitionPlan:
    """Deterministic parameter ownership and per-rank flat-buffer layout."""

    owner_by_pid: Dict[int, int]
    rank_params: List[List[Tensor]]
    rank_spans: List[Dict[int, Tuple[int, int]]]
    rank_valid_lengths: List[int]
    partition_size: int


def assign_balanced_rank_owners(
    ordered_params: Iterable[Tensor],
    world_size: int,
    lpt_tail_fraction: float = 0.15,
    alignment: int = 16,
) -> FlatPartitionPlan:
    """Assign the ordered prefix greedily, then the tail largest-first.

    Ties in load are resolved by rank; equal-sized tail tensors retain their
    input order.  Within each rank the final parameters remain in input order.
    Each span is a half-open ``(start, end)`` pair in that rank's partition.
    """
    if not isinstance(world_size, int) or isinstance(world_size, bool) or world_size <= 0:
        raise ValueError("world_size must be a positive integer")
    if not isinstance(alignment, int) or isinstance(alignment, bool) or alignment <= 0:
        raise ValueError("alignment must be a positive integer")
    if not math.isfinite(lpt_tail_fraction) or not 0 <= lpt_tail_fraction <= 1:
        raise ValueError("lpt_tail_fraction must be between 0 and 1")

    params = list(ordered_params)
    if len({id(param) for param in params}) != len(params):
        raise ValueError("ordered_params must not contain duplicate tensor objects")
    prefix_end = int(len(params) * (1 - lpt_tail_fraction))
    tail = sorted(range(prefix_end, len(params)), key=lambda i: (-params[i].numel(), i))
    loads = [0] * world_size
    owner_by_pid = {}
    for index in list(range(prefix_end)) + tail:
        rank = min(range(world_size), key=lambda r: (loads[r], r))
        param = params[index]
        owner_by_pid[id(param)] = rank
        loads[rank] += param.numel()

    rank_params: List[List[Tensor]] = [[] for _ in range(world_size)]
    rank_spans: List[Dict[int, Tuple[int, int]]] = [{} for _ in range(world_size)]
    lengths = [0] * world_size
    for param in params:
        pid = id(param)
        rank = owner_by_pid[pid]
        start = lengths[rank]
        lengths[rank] += param.numel()
        rank_params[rank].append(param)
        rank_spans[rank][pid] = (start, lengths[rank])
    largest = max(lengths)
    partition_size = ((largest + alignment - 1) // alignment) * alignment
    return FlatPartitionPlan(owner_by_pid, rank_params, rank_spans, lengths, partition_size)


def pop_flat_elements(tensors: Deque[Tensor], count: int) -> List[Tensor]:
    """Remove exactly ``count`` elements from the front as flat tensor slices.

    A partially consumed tensor is replaced at the front by its remaining flat
    slice.  Insufficient elements raise ``ValueError`` without modifying the
    deque.  Tensors should be contiguous when slices must share their storage.
    """
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("count must be a non-negative integer")
    if sum(tensor.numel() for tensor in tensors) < count:
        raise ValueError("not enough tensor elements")
    parts = []
    remaining = count
    while remaining:
        flat = tensors.popleft().reshape(-1)
        size = flat.numel()
        take = min(size, remaining)
        if take:
            parts.append(flat[:take])
            remaining -= take
        if take < size:
            tensors.appendleft(flat[take:])
    return parts


def compute_ds_style_grad_norm(
    gradients: Iterable[Tensor],
    process_groups: Iterable,
    device: Union[str, torch.device],
    weights: Optional[Sequence[float]] = None,
) -> Tuple[Optional[float], Optional[Tensor]]:
    """Compute a distributed FP32 L2 norm; invalid or zero norms return None.

    Every member of each process group must participate, including ranks with
    no gradients.  Groups are reduced sequentially in the supplied order.
    Returns the Python value and the one-element device tensor of the norm.
    """
    gradients = list(gradients)
    if gradients:
        if weights is not None and len(weights) != len(gradients):
            raise ValueError("weights must match gradients")
        detached = [grad.detach() for grad in gradients]
        try:
            norms = torch._foreach_norm(detached, 2)
        except (RuntimeError, TypeError, NotImplementedError):
            # This is a local computation; all ranks still execute the same
            # collectives below even when only one rank needs this fallback.
            norms = [torch.linalg.vector_norm(grad) for grad in detached]
        squares = torch.stack([norm.to(device=device, dtype=torch.float32) for norm in norms]).square()
        if weights is not None and any(weight != 1.0 for weight in weights):
            local_squares = (squares * torch.tensor(weights, dtype=torch.float32, device=device)).sum()
        else:
            local_squares = squares.sum()
        total = local_squares.reshape(1)
    else:
        total = torch.zeros(1, dtype=torch.float32, device=device)
    for group in process_groups:
        dist.all_reduce(total, op=dist.ReduceOp.SUM, group=group)
    norm = torch.linalg.vector_norm(total.sqrt()).reshape(1)
    value = norm.item()
    if not math.isfinite(value) or value == 0.0:
        return None, None
    return value, norm


def clip_grads_ds_style(
    gradients: Iterable[Tensor], norm: Union[float, Tensor], clip_norm: float, div_scale: float = 1.0
) -> None:
    """Unscale and clip gradients in place using DeepSpeed's combined factor."""
    if not math.isfinite(clip_norm) or clip_norm <= 0:
        raise ValueError("clip_norm must be positive and finite")
    if not math.isfinite(div_scale) or div_scale <= 0:
        raise ValueError("div_scale must be positive and finite")
    gradients = [grad.detach() for grad in gradients]
    if not gradients:
        return
    if isinstance(norm, Tensor):
        if norm.numel() != 1:
            raise ValueError("norm must have one element")
        factor = (((norm.detach().reshape(()) / div_scale) + 1e-6) / clip_norm).clamp(min=1) * div_scale
        scale = 1.0 / factor
    else:
        scale = 1.0 / (max(((norm / div_scale) + 1e-6) / clip_norm, 1.0) * div_scale)

    def scale_for(grad):
        return scale.to(device=grad.device, dtype=grad.dtype) if isinstance(scale, Tensor) else scale

    if len(gradients) == 1:
        gradients[0].mul_(scale_for(gradients[0]))
        return
    same_placement = all(g.dtype == gradients[0].dtype and g.device == gradients[0].device for g in gradients)
    if same_placement:
        try:
            torch._foreach_mul_(gradients, scale_for(gradients[0]))
            return
        except (RuntimeError, TypeError, NotImplementedError):
            pass
    for grad in gradients:
        grad.mul_(scale_for(grad))


@dataclass(frozen=True)
class ContiguousParamSlice:
    """Part of one parameter within a contiguous data-parallel partition.

    Offsets and ``numel`` are in elements. ``param_offset`` addresses the
    flattened parameter, and ``partition_offset`` addresses this rank's flat
    partition. A parameter spanning ranks has a distinct slice on each rank.
    """

    param: Tensor
    param_offset: int
    partition_offset: int
    numel: int


@dataclass(frozen=True)
class ContiguousFlatPartitionPlan:
    """DeepSpeed-style contiguous partitions for a single parameter group.

    The input parameter order is retained. Padding occurs only at the end of
    the global flat buffer; rank slices never include padding. Tuple fields
    keep the layout metadata immutable, although the parameter tensors are
    themselves mutable.
    """

    params: Tuple[Tensor, ...]
    rank_slices: Tuple[Tuple[ContiguousParamSlice, ...], ...]
    rank_valid_lengths: Tuple[int, ...]
    partition_size: int
    total_numel: int
    padded_numel: int


def build_ds_contiguous_partition_plan(
    ordered_params: Iterable[Tensor], world_size: int
) -> ContiguousFlatPartitionPlan:
    """Plan one non-round-robin DeepSpeed ZeRO-2 parameter group.

    DeepSpeed 0.19 aligns the global flat buffer to ``2 * world_size``
    elements, then divides it into equal contiguous partitions. Empty groups
    and zero-element parameters are rejected because their hook and norm
    semantics are outside this helper's supported scope.
    """
    if not isinstance(world_size, int) or isinstance(world_size, bool) or world_size <= 0:
        raise ValueError("world_size must be a positive integer")
    params = tuple(ordered_params)
    if len({id(param) for param in params}) != len(params):
        raise ValueError("ordered_params must not contain duplicate tensor objects")
    if not params or any(param.numel() == 0 for param in params):
        raise ValueError("ordered_params must contain only non-empty tensors")
    total = sum(param.numel() for param in params)
    alignment = 2 * world_size
    padded = ((total + alignment - 1) // alignment) * alignment
    partition_size = padded // world_size
    rank_slices: List[List[ContiguousParamSlice]] = [[] for _ in range(world_size)]
    offset = 0
    for param in params:
        end = offset + param.numel()
        if end > offset:
            first_rank = offset // partition_size
            last_rank = (end - 1) // partition_size
            for rank in range(first_rank, last_rank + 1):
                start = max(offset, rank * partition_size)
                stop = min(end, (rank + 1) * partition_size)
                rank_slices[rank].append(
                    ContiguousParamSlice(param, start - offset, start - rank * partition_size, stop - start)
                )
        offset = end
    valid = tuple(min(partition_size, max(0, total - rank * partition_size)) for rank in range(world_size))
    return ContiguousFlatPartitionPlan(
        params, tuple(tuple(slices) for slices in rank_slices), valid, partition_size, total, padded
    )


def plan_ds_ipg_subbuckets(
    plan: ContiguousFlatPartitionPlan,
    ordered_params: Iterable[Tensor],
    bucket_size: int,
    use_multi_rank_bucket_allreduce: bool = True,
) -> Tuple[Tuple[Tuple[Tuple[int, int, int], ...], ...], ...]:
    """Plan ZeRO-2 contiguous IPG reductions for one DP group and dtype.

    ``ordered_params`` must be the actual gradient-ready order. Each result is
    an IPG bucket, containing collective subbuckets. Each subbucket contains
    ``(destination_rank, offset_in_ipg, numel)`` ranges in collective order.
    Consecutive ranges for a rank are merged before grouping. In multi-rank
    mode each collective is an all-reduce; otherwise each subbucket has one
    destination rank and is a reduce. These metadata do not schedule hooks,
    handle mixed communication dtypes, or perform collectives.

    DeepSpeed flushes the current IPG *before* adding a parameter if it would
    exceed the limit; oversized parameters occupy their own IPG. Its inner
    subbucket logic appends a whole rank range and flushes only when the sum
    is strictly greater than the limit.
    """
    if not isinstance(bucket_size, int) or isinstance(bucket_size, bool) or bucket_size <= 0:
        raise ValueError("bucket_size must be a positive integer")
    if not isinstance(use_multi_rank_bucket_allreduce, bool):
        raise ValueError("use_multi_rank_bucket_allreduce must be a bool")
    param_slices = {id(param): [] for param in plan.params}
    for rank, slices in enumerate(plan.rank_slices):
        for part in slices:
            param_slices[id(part.param)].append((rank, part.param_offset, part.numel))
    params = tuple(ordered_params)
    if len({id(param) for param in params}) != len(params):
        raise ValueError("ordered_params must not contain duplicate tensor objects")
    if any(id(param) not in param_slices for param in params):
        raise ValueError("ordered_params contains a parameter outside the plan")

    ipg_buckets = []
    current = []
    current_numel = 0
    for param in params:
        size = param.numel()
        if current and current_numel + size > bucket_size:
            ipg_buckets.append(current)
            current = []
            current_numel = 0
        current.append(param)
        current_numel += size
    if current:
        ipg_buckets.append(current)

    result = []
    for bucket in ipg_buckets:
        ranges = []
        offset = 0
        for param in bucket:
            for rank, param_offset, numel in param_slices[id(param)]:
                start = offset + param_offset
                if ranges and ranges[-1][0] == rank and ranges[-1][1] + ranges[-1][2] == start:
                    previous_rank, previous_offset, previous_numel = ranges[-1]
                    ranges[-1] = (previous_rank, previous_offset, previous_numel + numel)
                else:
                    ranges.append((rank, start, numel))
            offset += param.numel()
        grouped = {}
        for item in ranges:
            key = None if use_multi_rank_bucket_allreduce else item[0]
            grouped.setdefault(key, []).append(item)
        subbuckets = []
        for group in grouped.values():
            subbucket = []
            size = 0
            for item in group:
                subbucket.append(item)
                size += item[2]
                if size > bucket_size:
                    subbuckets.append(tuple(subbucket))
                    subbucket = []
                    size = 0
            if subbucket:
                subbuckets.append(tuple(subbucket))
        result.append(tuple(subbuckets))
    return tuple(result)


def compute_ds_slice_grad_norm(
    gradients: Iterable[Tensor],
    process_groups: Iterable,
    device: Union[str, torch.device],
    mask_nonfinite: bool = True,
) -> Tensor:
    """Return the DeepSpeed 0.19 single-group scaled global L2 norm tensor.

    Pass the local parameter-aligned gradient slices in parameter order,
    excluding flat padding. Each is normed in FP64 on CPU/CUDA and FP32 on
    NPU, where FP64 is unavailable; the sum of squares is converted to FP32
    before sequential SUM reductions. All group members
    must participate, including ranks without slices. This helper assumes one
    ordinary parameter group and no model/pipeline-parallel or MoE exclusions.
    It reproduces DS's nonfinite group-norm mask and its final one-group norm;
    overflow handling itself remains the caller's responsibility.
    """
    norms = []
    for grad in gradients:
        g = grad.detach()
        g = (g if g.dtype == torch.float32 else g.float()) if g.device.type == "npu" else g.double()
        norms.append(torch.linalg.vector_norm(g, ord=2).to(device))
    if norms:
        total = torch.stack(norms).square().sum().float()
    else:
        total = torch.zeros((), dtype=torch.float32, device=device)
    for group in process_groups:
        dist.all_reduce(total, op=dist.ReduceOp.SUM, group=group)
    norm = total.pow(0.5)
    if mask_nonfinite:
        norm.masked_fill_(torch.isnan(norm) | torch.isinf(norm), -1.0)
    return torch.linalg.vector_norm(torch.stack([norm]), ord=2)


def clip_grads_ds_tensor_style(
    gradients: Iterable[Tensor], norm: Tensor, clip_norm: float, div_scale: float = 1.0
) -> None:
    """Apply DeepSpeed's tensor-valued unscale/clip factor in place.

    ``norm`` is the scaled global norm. A non-positive ``clip_norm`` disables
    clipping but still unscales, as in DeepSpeed. Overflow checks are separate.
    """
    if not isinstance(norm, Tensor) or norm.numel() != 1:
        raise ValueError("norm must be a one-element tensor")
    if not math.isfinite(clip_norm):
        raise ValueError("clip_norm must be finite")
    if not math.isfinite(div_scale) or div_scale <= 0:
        raise ValueError("div_scale must be positive and finite")
    combined_scale = div_scale
    if clip_norm > 0:
        clip = torch.clamp(((norm / div_scale) + 1e-6) / clip_norm, min=1.0)
        combined_scale = clip * div_scale
    for grad in gradients:
        grad.detach().mul_(1.0 / combined_scale)
