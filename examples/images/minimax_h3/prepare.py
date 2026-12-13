"""Encode one synchronized 24 fps / 32 kHz clip and its caption for H3 t2va training."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
from diffusers.modular_pipelines.minimax_h3.encoders import get_qwen3vl_prompt_embeds
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import audio_latent_num_frames
from safetensors.torch import save_file
from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration


def decode(path, frames, size):
    if frames < 5 or frames % 17 != 5 or size <= 0 or size % 32:
        raise ValueError("H3 requires 17*n + 5 frames and a positive crop size divisible by 32")
    # Anchor both streams to the container timeline, including any leading silence or delayed first frame.
    command = ["ffmpeg", "-v", "error", "-i", str(path)]
    video = subprocess.check_output(
        command
        + [
            "-map",
            "0:v:0",
            "-vf",
            f"fps=24:start_time=0,scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}",
            "-frames:v",
            str(frames),
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    audio = subprocess.check_output(
        command
        + [
            "-map",
            "0:a:0",
            "-ac",
            "2",
            "-af",
            "aresample=32000:first_pts=0",
            "-t",
            str(frames / 24),
            "-f",
            "f32le",
            "-",
        ]
    )
    pixels = torch.from_numpy(np.frombuffer(video, np.uint8).copy()).reshape(frames, size, size, 3)
    waveform = torch.from_numpy(np.frombuffer(audio, np.float32).copy()).reshape(-1, 2).T
    if abs(waveform.shape[1] - round(frames * 32000 / 24)) > 1:
        raise ValueError("The audio stream is shorter than the selected training clip")
    return pixels.permute(3, 0, 1, 2)[None], waveform[:, None]


@torch.inference_mode()
def encode(root, pixels, waveform, caption, device):
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer")
    processor = AutoProcessor.from_pretrained(root / "processor")
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(root / "text_encoder", dtype=torch.bfloat16).to(device)
    token_ids = tokenizer(caption, add_special_tokens=False).input_ids
    text = get_qwen3vl_prompt_embeds(encoder, processor, token_ids, device=device, dtype=torch.bfloat16).cpu()
    del encoder

    vae = AutoencoderKLMiniMaxH3.from_pretrained(root / "vae").to(device)
    pixels = pixels.to(device, torch.float32) / 255
    mean = pixels.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
    std = pixels.new_tensor([0.229, 0.224, 0.225]).view_as(mean)
    # Posterior modes give a deterministic training fixture for both modalities.
    video = vae.encode((pixels - mean) / std).latent_dist.mode().float().cpu()
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view_as(mean)
    video = (video - mean) / std
    del vae

    audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(root / "audio_vae").to(device)
    audio = audio_vae.encode(waveform.to(device)).latent_dist.mode().float().cpu().transpose(1, 2)
    # The VAE pads to the next hop. The generation layout rounds to the nearest audio latent instead.
    audio = audio[:, : audio_latent_num_frames(pixels.shape[2])]
    audio = (audio - torch.tensor(audio_vae.config.latents_mean)) / torch.tensor(audio_vae.config.latents_std)
    return dict(video=video.contiguous(), audio=audio[None].contiguous(), text=text.contiguous())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Local Diffusers-format H3 snapshot")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--caption", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--frames", type=int, default=22, help="17*n + 5 input frames")
    parser.add_argument("--size", type=int, default=256, help="Square pixel crop, multiple of 32")
    args = parser.parse_args()
    pixels, waveform = decode(args.video, args.frames, args.size)
    cache = encode(args.model, pixels, waveform, args.caption, "cuda")
    save_file(cache, args.out, metadata={"caption": args.caption, "model": str(args.model), "source": str(args.video)})
