"""Candidate uniform categorical diffusion primitives for the shared 2D2 API.

This extension is pending API consolidation with the 2D2 owner. It does not
implement masked-token diffusion or imply that the shared integration merged.
The linear schedule is alpha(t)=1-t; the objective supervises every selected
valid target, including tokens retained by the corruption draw.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


def _token_ids(ids: Tensor, vocab_size: int, name: str) -> None:
    if ids.dtype != torch.long or ids.ndim != 2 or 0 in ids.shape:
        raise ValueError(f"{name} must be nonempty (batch, length) int64")
    if ((ids < 0) | (ids >= vocab_size)).any():
        raise ValueError(f"{name} must contain IDs in [0, vocab_size)")


def _mask(mask: Tensor, ids: Tensor, name: str) -> None:
    if mask.dtype != torch.bool or mask.shape != ids.shape or mask.device != ids.device:
        raise ValueError(f"{name} must be boolean and match the token shape and device")


def categorical_diffusion_loss(logits: Tensor, labels: Tensor, valid_mask: Tensor) -> Tensor:
    """Return unweighted cross entropy normalized separately for each example.

    ``valid_mask`` selects supervision, independently of the corruption event.
    Rows without targets return differentiable zero. Labels, including masked
    positions, must be int64 vocabulary IDs. FP16/BF16 logits are accumulated in
    FP32; FP64 is retained for numerical references.
    """
    if logits.ndim != 3 or not logits.is_floating_point() or logits.shape[-1] < 1:
        raise ValueError("logits must be floating (batch, length, vocabulary)")
    _token_ids(labels, logits.shape[-1], "labels")
    if logits.shape[:2] != labels.shape or logits.device != labels.device:
        raise ValueError("logits and labels must match batch, length and device")
    _mask(valid_mask, labels, "valid_mask")
    values = logits if logits.dtype == torch.float64 else logits.float()
    losses = F.cross_entropy(values.transpose(1, 2), labels, reduction="none")
    numerator = torch.where(valid_mask, losses, torch.zeros_like(losses)).sum(dim=-1)
    return numerator / valid_mask.sum(dim=-1).clamp_min(1)


def sample_categorical_tokens(
    input_ids: Tensor,
    *,
    vocab_size: int,
    target_mask: Tensor,
    valid_mask: Optional[Tensor] = None,
    timesteps: Optional[Tensor] = None,
    keep_random: Optional[Tensor] = None,
    noise_ids: Optional[Tensor] = None,
    generator: Optional[torch.Generator] = None,
    probability_range: Tuple[float, float] = (1e-4, 1 - 1e-4),
) -> Dict[str, Tensor]:
    """Apply uniform categorical corruption with a linear keep schedule.

    Supply all three explicit draws (``timesteps`` of shape B, ``keep_random``
    of shape BxL, and uniform ``noise_ids`` of shape BxL) for RNG-free replay,
    or supply none and optionally a generator on the input device. Explicit
    draws and a generator are mutually exclusive. Random timesteps use the
    endpoint-safe ``probability_range``; explicit times allow [0, 1].

    Only ``target_mask`` positions are eligible for corruption and supervision;
    it must be a subset of ``valid_mask`` (all tokens are valid by default).
    Each eligible token is retained when keep_random < 1-t, otherwise replaced
    with an independent vocabulary-uniform ID, which may equal its clean ID.
    Therefore ``corruption_mask`` records replacement events, not ID changes.

    Returned labels, masks and all actual draws are independent snapshots for
    replay/checkpointing. The target mask is never inferred from ID changes or
    the corruption mask, and there is no inverse-probability loss weighting.
    """
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 1:
        raise ValueError("vocab_size must be an explicit positive integer")
    _token_ids(input_ids, vocab_size, "input_ids")
    _mask(target_mask, input_ids, "target_mask")
    if valid_mask is None:
        valid_mask = torch.ones_like(input_ids, dtype=torch.bool)
    _mask(valid_mask, input_ids, "valid_mask")
    if (target_mask & ~valid_mask).any():
        raise ValueError("target_mask cannot supervise invalid tokens")
    if len(probability_range) != 2 or not 0 < probability_range[0] < probability_range[1] < 1:
        raise ValueError("probability_range must have 0 < lower < upper < 1")
    explicit = (timesteps is not None, keep_random is not None, noise_ids is not None)
    if any(explicit) and (not all(explicit) or generator is not None):
        raise ValueError("Supply all explicit draws without a generator, or no explicit draws")
    if not any(explicit):
        lower, upper = probability_range
        timesteps = lower + (upper - lower) * torch.rand(
            input_ids.shape[0], device=input_ids.device, generator=generator
        )
        keep_random = torch.rand(input_ids.shape, device=input_ids.device, generator=generator)
        noise_ids = torch.randint(vocab_size, input_ids.shape, device=input_ids.device, generator=generator)
    else:
        if (
            timesteps.shape != (input_ids.shape[0],)
            or not timesteps.is_floating_point()
            or timesteps.device != input_ids.device
            or not torch.isfinite(timesteps).all()
            or ((timesteps < 0) | (timesteps > 1)).any()
        ):
            raise ValueError("timesteps must be finite floating (batch,) values in [0, 1] on the input device")
        if (
            keep_random.shape != input_ids.shape
            or not keep_random.is_floating_point()
            or keep_random.device != input_ids.device
            or not torch.isfinite(keep_random).all()
            or ((keep_random < 0) | (keep_random >= 1)).any()
        ):
            raise ValueError("keep_random must be finite floating token-shaped values in [0, 1) on the input device")
        _token_ids(noise_ids, vocab_size, "noise_ids")
        if noise_ids.shape != input_ids.shape or noise_ids.device != input_ids.device:
            raise ValueError("noise_ids must match the input shape and device")
    corruption_mask = target_mask & (keep_random >= (1 - timesteps[:, None]))
    return dict(
        noisy_input_ids=torch.where(corruption_mask, noise_ids, input_ids),
        labels=input_ids.detach().clone(),
        target_mask=target_mask.detach().clone(),
        valid_mask=valid_mask.detach().clone(),
        timesteps=timesteps.detach().clone(),
        keep_random=keep_random.detach().clone(),
        noise_ids=noise_ids.detach().clone(),
        corruption_mask=corruption_mask,
    )
