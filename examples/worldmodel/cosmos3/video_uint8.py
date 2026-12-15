"""uint8 video -> normalised bf16 with the canvas reflect pad, all on the device.

The pixels are the upstream uint8 quantisation and the affine is the same ``x / 127.5 - 1`` the host path applies;
only the float conversion and the pad move to the device. The device division can round one ulp differently from
the host (1.19e-7 in fp32), far below the VAE's own bf16 noise (~2e-2), and the training loss A/B is the gate.

Kept separate from ``video_pad_norm.py`` so the trainer does not import tilelang: on this stack the TileLang
vector kernel for the same op is launch/Cast bound (~5 GB/s) while these aclnn ops do an 8-sample encode batch in
~27 ms.
"""

from __future__ import annotations

import torch


def _replicate_pad(x: torch.Tensor, pad: int, dim: int) -> torch.Tensor:
    """Repeat the last index of ``dim`` ``pad`` times, with positive-step indexing only."""
    edge = x.narrow(dim, x.shape[dim] - 1, 1)
    shape = list(edge.shape)
    shape[dim] = pad
    return torch.cat([x, edge.expand(shape)], dim=dim)


def reflect_pad_last2(x: torch.Tensor, pad_h: int, pad_w: int) -> torch.Tensor:
    """Pad the last two dims (bottom/right) the way the host path does.

    torch_npu's ``F.pad`` rejects this for 5-D bf16 and negative-step slices are unsupported, so the mirror is a
    positive-step slice plus a flip: the first padded row is ``x[H-2]``, never ``x[H-1]`` (reflect does not repeat
    the edge).

    Reflection can only produce ``side - 1`` padded entries, because it never repeats the edge. Asking for more
    silently returned a short tensor: a 360x320 composite on a 640x640 canvas came out 640x639, an odd width that
    the Wan VAE's ``patch_size=2`` rejects. ``resize_and_reflect_pad`` already handles this by falling back to
    edge replication, and it picks one mode for **both** dimensions, so the choice is joint here too -- a
    per-dimension choice would make the two paths disagree on an input that needs the fallback in only one of
    them. Treating an unset ``--vae-content-pad`` as the recipe's full canvas is what first made ``pad_w == W``
    reachable.
    """
    if pad_h < 0 or pad_w < 0:
        raise ValueError("padding must be non-negative")
    if (pad_h and x.shape[-2] == 0) or (pad_w and x.shape[-1] == 0):
        raise ValueError("cannot pad an empty spatial dimension")
    if (pad_h or pad_w) and not (pad_h < x.shape[-2] and pad_w < x.shape[-1]):
        if pad_h:
            x = _replicate_pad(x, pad_h, dim=-2)
        if pad_w:
            x = _replicate_pad(x, pad_w, dim=-1)
        return x
    if pad_h:
        bottom = torch.flip(x[..., -1 - pad_h : -1, :], dims=[-2])
        x = torch.cat([x, bottom], dim=-2)
    if pad_w:
        right = torch.flip(x[..., :, -1 - pad_w : -1], dims=[-1])
        x = torch.cat([x, right], dim=-1)
    return x


def pad_normalize_torch(
    video: torch.Tensor, pad_h: int, pad_w: int, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """[B, C, T, H, W] uint8 on the NPU -> [B, C, T, H+pad_h, W+pad_w] normalised ``dtype``."""
    if video.dtype != torch.uint8:
        raise TypeError(f"expected uint8 video, got {video.dtype}")
    value = video.to(torch.float32) / 127.5 - 1.0
    return reflect_pad_last2(value.to(dtype), pad_h, pad_w)
