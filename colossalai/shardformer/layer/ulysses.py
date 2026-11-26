"""Sequence/head exchanges shared by Ulysses attention adapters."""

import torch

from ._operation import packed_all_to_all_single


def sequence_to_head(x: torch.Tensor, group, size: int) -> torch.Tensor:
    """Exchange `[B, S_local, H, D]` for `[B, S_global, H_local, D]`. B is optional."""
    if size == 1:
        return x
    batch, tokens, heads, dim = (1, *x.shape) if x.ndim == 3 else x.shape
    if heads % size:
        raise ValueError(f"Ulysses attention heads ({heads}) must be divisible by CP size ({size})")
    local_heads = heads // size
    if tokens == 0:
        return x.reshape(*x.shape[:-2], local_heads, dim)
    send = x.reshape(batch, tokens, size, local_heads, dim).permute(2, 0, 1, 3, 4).contiguous()
    received = packed_all_to_all_single(send.view(size, -1), group)
    result = received.view(size, batch, tokens, local_heads, dim).transpose(0, 1)
    return result.reshape(*x.shape[:-3], size * tokens, local_heads, dim)


def head_to_sequence(x: torch.Tensor, group, size: int) -> torch.Tensor:
    """Inverse of sequence_to_head for a padded sequence."""
    if size == 1:
        return x
    batch, tokens, heads, dim = (1, *x.shape) if x.ndim == 3 else x.shape
    if tokens % size:
        raise ValueError(f"Ulysses sequence length ({tokens}) must be divisible by CP size ({size})")
    if tokens == 0:
        return x.reshape(*x.shape[:-2], heads * size, dim)
    local_tokens = tokens // size
    send = x.reshape(batch, size, local_tokens, heads, dim).transpose(0, 1).contiguous()
    received = packed_all_to_all_single(send.view(size, -1), group)
    result = received.view(size, batch, local_tokens, heads, dim).permute(1, 2, 0, 3, 4)
    return result.reshape(*x.shape[:-3], local_tokens, size * heads, dim)
