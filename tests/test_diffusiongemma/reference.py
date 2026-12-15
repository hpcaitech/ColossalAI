"""Test-only formula references; never a production fallback for shared 2D2.

Sources: Google gemma 9e1f7413 hackable_diffusion_adapter/hd/sft_model.py
(EncoderARLoss, SFTDiffusion), google/hackable_diffusion 3d780c6c
lib/training/discrete_loss.py (NoWeightDiscreteLoss). Apache-2.0 upstream.
The formula is independently expressed with logsumexp and gather here.
"""

import torch


def align_cpu_parameter_storage(model):
    """Use the same CPU allocation layout for bitwise serialization checks."""
    # Safetensors mmap offsets need not have the alignment of torch allocations.
    # Torch 2.5 fallback GEMM can then round differently despite exact weights.
    # Copy storage only, after checking the raw loaded state; keep Parameter
    # objects and their encoder/decoder/head ties intact.
    for parameter in model.parameters():
        assert parameter.device.type == "cpu"
        parameter.data = parameter.detach().clone()


def official_per_example_loss(logits, labels, mask):
    values = logits if logits.dtype == torch.float64 else logits.float()
    losses = values.logsumexp(-1) - values.gather(-1, labels[..., None]).squeeze(-1)
    numerator = torch.where(mask, losses, torch.zeros_like(losses)).sum(-1)
    return numerator / mask.sum(-1).clamp_min(1)


def tiny_diffusiongemma():
    from transformers import DiffusionGemmaConfig, DiffusionGemmaForBlockDiffusion, DiffusionGemmaTextConfig

    text = DiffusionGemmaTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_experts=8,
        top_k_experts=2,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=16,
        num_global_key_value_heads=1,
        layer_types=["sliding_attention"] * 5 + ["full_attention"],
        sliding_window=4,
        max_position_embeddings=128,
        attention_dropout=0.0,
        pad_token_id=0,
        attn_implementation="eager",
        experts_implementation="eager",
    )
    config = DiffusionGemmaConfig(
        text_config=text,
        # HF 5.17 constructs vision_tower unconditionally, despite the config
        # documentation accepting None. Keep a small frozen native vision tower.
        vision_config=dict(
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=1,
            intermediate_size=32,
            image_size=20,
            patch_size=5,
        ),
        canvas_length=4,
        self_conditioning_size=16,
        image_token_id=61,
        boi_token_id=62,
        eoi_token_id=63,
        attn_implementation="eager",
        experts_implementation="eager",
    )
    return DiffusionGemmaForBlockDiffusion(config)


def training_batch():
    # Second example selects a later canvas; future clean tokens are present in
    # the encoder for AR supervision but must be invisible to the denoiser.
    clean = torch.tensor([[2, 7, 11, 13, 17, 19, 23, 29, 31, 37], [2, 5, 9, 12, 16, 18, 22, 26, 0, 0]])
    prefix = torch.tensor([2, 4])
    labels = clean.gather(1, prefix[:, None] + torch.arange(4)[None])
    noisy = labels.clone()
    noisy[:, 1::2] = torch.tensor([[41, 43], [47, 53]])
    encoder_labels = torch.cat((clean[:, 1:], clean[:, -1:]), dim=1)
    enc_mask = torch.cat((clean[:, 1:].ne(0), torch.zeros(2, 1, dtype=torch.bool)), dim=1)
    return dict(
        clean_input_ids=clean,
        valid_mask=clean.ne(0),
        prefix_lengths=prefix,
        noisy_canvas_ids=noisy,
        canvas_labels=labels,
        canvas_mask=torch.ones_like(labels, dtype=torch.bool),
        encoder_labels=encoder_labels,
        encoder_target_mask=enc_mask,
        self_conditioning=torch.tensor([True, False]),
    )


def replay_batch(generator):
    """Test-only uniform categorical draw, not a second production sampler.

    The linear schedule has alpha(t)=1-t. A Bernoulli keep decision is
    independent of uniform vocabulary noise, which may equal the clean token.
    """
    batch = training_batch()
    labels = batch["canvas_labels"]
    times = 1e-4 + (1 - 2e-4) * torch.rand(labels.shape[0], generator=generator)
    keep = torch.rand(labels.shape, generator=generator) < (1 - times[:, None])
    noise = torch.randint(64, labels.shape, generator=generator)
    batch["noisy_canvas_ids"] = torch.where(keep, labels, noise)
    batch["self_conditioning"] = torch.rand(labels.shape[0], generator=generator) < 0.5
    return batch
