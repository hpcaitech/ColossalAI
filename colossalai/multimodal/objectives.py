"""Multi-stream loss normalization and Knowledge Insulation primitives for multimodal and world-action models.

Different ranks in packed VLM, omni, video-diffusion and MoT world-action training often supervise unequal
numbers of tokens per modality stream. A plain per-rank mean weights short-pack ranks as heavily as long-pack
ranks; scaling ``local_sum * dp_size / global_tokens`` makes ZeRO/DDP's ``1 / dp_size`` gradient average
reproduce the exact global token mean ``sum_all / tokens_all``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from colossalai.accelerator import get_accelerator
from colossalai.shardformer.modeling.cosmos_mot import all_reduce_supervised_tokens

__all__ = [
    "StreamLossEntry",
    "combine_modality_losses",
    "gather_window_tokens",
    "insulate_prefix_kv",
    "knowledge_insulation",
    "normalise_packed_loss",
    "normalise_vision_token_mean",
    "reduce_multistream_losses",
    "velocity_mse",
]


def velocity_mse(prediction: torch.Tensor, target: torch.Tensor, loss_mask: Optional[torch.Tensor] = None):
    """Return ``(sum, count)`` of a per-element FP32 squared error for global token/element normalization."""
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target must have the same shape, got {tuple(prediction.shape)} and "
            f"{tuple(target.shape)}."
        )
    squared = (prediction.float() - target.float()).square()
    if loss_mask is not None:
        mask = loss_mask.to(device=squared.device, dtype=torch.bool).expand_as(squared)
        squared = squared.masked_select(mask)
    else:
        squared = squared.reshape(-1)
    count = squared.numel()
    if count == 0:
        raise ValueError(
            "The loss mask selected no element. A zero denominator would turn the batch into a NaN; drop the sample "
            "or fix the mask instead."
        )
    return squared.sum(), count


def combine_modality_losses(losses: Iterable[Mapping[str, object]]) -> Dict[str, object]:
    """Sum per-modality ``{"sum": tensor, "count": int}`` entries into one numerator and denominator."""
    total_sum = None
    total_count = 0
    for entry in losses:
        count = int(entry["count"])
        if count <= 0:
            raise ValueError(f"Every modality loss needs a positive count, got {count}.")
        entry_sum = entry["sum"]
        total_sum = entry_sum if total_sum is None else total_sum + entry_sum
        total_count += count
    if total_count == 0 or total_sum is None:
        raise ValueError("No modality loss was provided.")
    return {"sum": total_sum, "count": total_count}


def gather_window_tokens(local_tokens: int, group=None, device: Optional[torch.device] = None) -> int:
    """Sum supervised tokens over the data-parallel group for the current accumulation window."""
    return all_reduce_supervised_tokens(local_tokens, group=group, device=device)


def normalise_vision_token_mean(
    local_sum,
    local_tokens: int,
    global_tokens: int,
    data_parallel_size: int,
):
    """Scale a local loss sum so ZeRO/DDP's data-parallel mean becomes the exact global token mean."""
    if min(local_tokens, global_tokens, data_parallel_size) < 0 or data_parallel_size == 0:
        raise ValueError("Counts must be nonnegative and data_parallel_size positive")
    if local_tokens == 0:
        return local_sum * 0.0
    if global_tokens <= 0 or global_tokens < local_tokens:
        raise ValueError("global_tokens must cover the nonempty local loss")
    return local_sum * (data_parallel_size / global_tokens)


normalise_packed_loss = normalise_vision_token_mean


@dataclass(frozen=True)
class StreamLossEntry:
    """One supervised modality/branch objective before cross-rank normalization.

    Args:
        name: Unique stream identifier (e.g. ``"text_ce"``, ``"video_fm"``, ``"action_fm"``, ``"dino_x0"``).
        local_sum: Differentiable scalar sum of losses on this rank (may be ``0.0 * anchor`` when ``local_count == 0``).
        local_count: Supervised elements/samples on this rank (nonnegative integer).
        weight: Scalar objective weight ``lambda_stream``.
    """

    name: str
    local_sum: torch.Tensor
    local_count: int
    weight: float = 1.0


def reduce_multistream_losses(
    entries: Sequence[StreamLossEntry],
    *,
    dp_group=None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Dict[str, Dict[str, float]]]:
    """Normalize multiple heterogeneous modality losses in a single HCCL/NCCL-safe ``int64`` collective.

    Returns ``(backward_loss, metrics)`` where ``backward_loss`` is scaled by ``dp_size / global_count`` per
    active stream so standard DP/ZeRO gradient averaging produces ``sum_m weight_m * (sum_all_m / count_all_m)``.
    Streams with ``global_count == 0`` across every rank contribute ``0.0 * local_sum`` to preserve autograd ties
    without dividing by zero.
    """
    if not entries:
        raise ValueError("reduce_multistream_losses requires at least one StreamLossEntry")
    seen = set()
    for entry in entries:
        if entry.name in seen:
            raise ValueError(f"Duplicate stream loss name: {entry.name!r}")
        seen.add(entry.name)
        if int(entry.local_count) < 0:
            raise ValueError(f"Stream {entry.name!r} has negative local_count={entry.local_count}")
        if entry.local_sum.ndim != 0:
            raise ValueError(
                f"Stream {entry.name!r} local_sum must be a scalar tensor, got {tuple(entry.local_sum.shape)}"
            )

    if dist.is_available() and dist.is_initialized():
        dp_size = dist.get_world_size(group=dp_group)
        if device is None:
            device = entries[0].local_sum.device
            if device.type == "cpu" and get_accelerator().name != "cpu":
                device = get_accelerator().get_current_device()
        counts_tensor = torch.tensor([int(e.local_count) for e in entries], dtype=torch.int64, device=device)
        sums_tensor = torch.stack([e.local_sum.detach().float().to(device) for e in entries])
        dist.all_reduce(counts_tensor, group=dp_group)
        dist.all_reduce(sums_tensor, group=dp_group)
        global_counts: List[int] = [int(x) for x in counts_tensor.tolist()]
        global_sums: List[float] = [float(x) for x in sums_tensor.tolist()]
    else:
        dp_size = 1
        global_counts = [int(e.local_count) for e in entries]
        global_sums = [float(e.local_sum.detach().float().item()) for e in entries]

    total_loss: Optional[torch.Tensor] = None
    metrics: Dict[str, Dict[str, float]] = {}
    for entry, global_count, global_sum in zip(entries, global_counts, global_sums):
        local_count = int(entry.local_count)
        if global_count == 0 or local_count == 0:
            scaled = entry.local_sum * 0.0
        else:
            scaled = normalise_vision_token_mean(entry.local_sum, local_count, global_count, dp_size) * float(
                entry.weight
            )
        total_loss = scaled if total_loss is None else total_loss + scaled
        global_mean = (global_sum / global_count) if global_count > 0 else 0.0
        metrics[entry.name] = {
            "global_mean": global_mean,
            "weighted_mean": global_mean * float(entry.weight),
            "global_count": float(global_count),
            "local_count": float(local_count),
            "weight": float(entry.weight),
        }

    assert total_loss is not None
    return total_loss, metrics


def knowledge_insulation(tensor: torch.Tensor, *, enabled: bool = True) -> torch.Tensor:
    """Stop gradient flow across a cross-modality conditioning boundary when ``enabled=True``.

    Used in VLM + Action/Generation Expert MoT models (e.g. pi0.5 Knowledge Insulation, LMFusion) so
    continuous diffusion/flow-matching gradients from the action/generation expert do not degrade
    pretrained VLM representations while preserving exact forward activations.
    """
    return tensor.detach() if enabled else tensor


def insulate_prefix_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    prefix_length: int,
    *,
    seq_dim: int = 1,
    enabled: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Detach the first ``prefix_length`` key/value tokens along ``seq_dim`` for suffix cross-reading.

    Call this on the K/V views passed to action/generation suffix queries when the prefix (VLM tokens)
    must only receive gradients from its own causal/autoregressive objective.
    """
    if prefix_length < 0:
        raise ValueError(f"prefix_length must be nonnegative, got {prefix_length}")
    total = k.size(seq_dim)
    if prefix_length > total or v.size(seq_dim) != total:
        raise ValueError(
            f"prefix_length={prefix_length} incompatible with k/v shapes {tuple(k.shape)} and {tuple(v.shape)}"
        )
    if not enabled or prefix_length == 0:
        return k, v
    if prefix_length == total:
        return k.detach(), v.detach()
    k_pre, k_suf = k.split([prefix_length, total - prefix_length], dim=seq_dim)
    v_pre, v_suf = v.split([prefix_length, total - prefix_length], dim=seq_dim)
    return torch.cat((k_pre.detach(), k_suf), dim=seq_dim), torch.cat((v_pre.detach(), v_suf), dim=seq_dim)
