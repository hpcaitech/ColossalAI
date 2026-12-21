"""Text-to-audio-video training on cached H3 latents; each example has one shared packed layout."""

import os

import torch
from diffusers import MiniMaxH3Scheduler
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
    patchify_video_latents,
)


def enable_deterministic_replay():
    """Use repeatable backward reductions when comparing an H3 checkpoint with uninterrupted training."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)


def training_batch(
    video, audio, text, patch_size, generator=None, *, logit_normal=False, video_shift=1.0, audio_shift=1.0
):
    """CPU inputs: video [B,C,T,H,W], stereo audio [B,2,L,Ca], text [B,S,Ct]."""
    batch, _, frames, height, width = video.shape
    channels, audio_length = audio.shape[1:3]
    positions, tags, vi, ai, ti, _, _ = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        torch.ones(text.shape[1], dtype=torch.long),
        frames,
        height,
        width,
        audio_length,
        patch_size,
        channels,
        audio_tag=2,
        video_tag=0,
    )
    video = patchify_video_latents(video, patch_size).reshape(batch, len(vi), -1)
    audio = audio.flatten(1, 2)
    # A layout shares its clock across batch items. Draw one independent time per modality.
    if video_shift <= 0 or audio_shift <= 0:
        raise ValueError("Both noise shifts must be positive")
    if logit_normal:
        logits = torch.randn(2, generator=generator)
        tv, ta = (logits - torch.tensor([video_shift, audio_shift]).log()).sigmoid()
    else:
        if video_shift != 1 or audio_shift != 1:
            raise ValueError("Noise shifts require logit-normal sampling")
        tv, ta = torch.rand(2, generator=generator)
    times, rows = MiniMaxH3SetTimestepsStep.build_row_timesteps(vi, ai, 0, 0, len(ti), tv, ta, 1.0, 1.0)
    video_noise = torch.randn(video.shape, dtype=video.dtype, generator=generator)
    audio_noise = torch.randn(audio.shape, dtype=audio.dtype, generator=generator)
    scheduler = MiniMaxH3Scheduler()
    return dict(
        hidden_states=scheduler.scale_noise(video, tv, video_noise),
        audio_hidden_states=scheduler.scale_noise(audio, ta, audio_noise),
        encoder_hidden_states=text,
        position_ids=positions.float(),
        token_tags=tags,
        video_indices=vi,
        audio_indices=ai,
        text_indices=ti,
        timestep=times,
        timestep_indices=rows,
        video_target=video - video_noise,
        audio_target=audio - audio_noise,
    )
