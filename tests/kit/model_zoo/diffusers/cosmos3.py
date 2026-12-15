"""Tiny Cosmos 3 for the model zoo (L1 passability: fwd/bwd/step under the four plugins).

The real model is diffusers' ``Cosmos3OmniTransformer`` (shipped from diffusers 0.40.0). The repository-wide
pin is older, so registration is gated on the class being importable: under the repo pin this file registers
nothing and the plugin tests simply do not see the entry, exactly like a skipped model.

The plugin kit moves only top-level tensors of the data dict to the device, so the forward contract here is
flat: list-valued kwargs of the diffusers forward (per-sample token lists, shapes, domain ids) are built
inside the wrapper from the flat tensors. Dimensions mirror
``tests/test_shardformer/test_model/test_cosmos3_policy.py``'s ``_tiny_cosmos3``/``_single_sample_pack``, the
reference for what the policy and processor touch.

The scalar loss pulls on both towers: ``sample`` (DM) and ``action`` carry gradients into the generation
expert and the action heads, and the two-way attention carries them into the AR tower.
"""

import diffusers
import torch

from ..registry import ModelAttribute, model_zoo

_TRANSFORMER_CLS = getattr(diffusers, "Cosmos3OmniTransformer", None)

HIDDEN = 32
NUM_HEADS = 4
NUM_KV_HEADS = 2
LATENT_CHANNEL = 4
LATENT_PATCH = 2
PATCH_LATENT_DIM = LATENT_CHANNEL * LATENT_PATCH**2
ACTION_DIM = 8
LATENT_HW = 4
N_TEXT = 3
FRAMES = 2
N_ACT = 2
H_PATCHES = LATENT_HW // LATENT_PATCH
W_PATCHES = LATENT_HW // LATENT_PATCH
N_VIS = FRAMES * H_PATCHES * W_PATCHES
SEQUENCE_LENGTH = N_TEXT + N_VIS + N_ACT


class TinyCosmos3OmniTransformer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.transformer = _TRANSFORMER_CLS(
            hidden_size=HIDDEN,
            intermediate_size=2 * HIDDEN,
            head_dim=16,
            num_attention_heads=NUM_HEADS,
            num_key_value_heads=NUM_KV_HEADS,
            num_hidden_layers=2,
            latent_channel=LATENT_CHANNEL,
            latent_patch_size=LATENT_PATCH,
            patch_latent_dim=PATCH_LATENT_DIM,
            action_dim=ACTION_DIM,
            action_gen=True,
            num_embodiment_domains=2,
            vocab_size=64,
            hidden_act="silu",
            qk_norm_for_text=True,
            use_und_k_norm_for_gen=False,
            rope_axes_dim=[4, 2, 2],
        )
        # The final layer's AR-expert branch feeds only the text logits, and this forward never returns
        # logits (``Cosmos3OmniTransformerOutput`` carries ``sample``/``action`` only), so those weights can
        # receive no gradient from any loss on the outputs. Freezing them mirrors the SFT recipe, where the
        # AR tower is frozen, and keeps every trainable parameter in the autograd graph -- which is what DDP
        # without ``find_unused_parameters`` requires. ``to_k``/``to_v`` stay trainable: the DM tokens attend
        # to AR keys and values even in the final layer.
        last = len(self.transformer.layers) - 1
        for name, parameter in self.transformer.named_parameters():
            if name in ("norm.weight", "lm_head.weight") or (
                name.startswith(f"layers.{last}.")
                and any(
                    name.endswith(suffix)
                    for suffix in (
                        "self_attn.to_q.weight",
                        "self_attn.to_out.weight",
                        "self_attn.norm_q.weight",
                        "mlp.gate_proj.weight",
                        "mlp.up_proj.weight",
                        "mlp.down_proj.weight",
                        "post_attention_layernorm.weight",
                    )
                )
            ):
                parameter.requires_grad_(False)

    def forward(
        self,
        input_ids,
        text_indexes,
        position_ids,
        vision_tokens,
        vision_sequence_indexes,
        vision_mse_loss_indexes,
        vision_timesteps,
        vision_noisy_frame_indexes,
        action_tokens,
        action_sequence_indexes,
        action_mse_loss_indexes,
        action_timesteps,
        action_noisy_frame_indexes,
        action_domain_ids,
    ):
        out = self.transformer(
            input_ids=input_ids,
            text_indexes=text_indexes,
            position_ids=position_ids,
            und_len=N_TEXT,
            sequence_length=SEQUENCE_LENGTH,
            vision_tokens=[vision_tokens],
            vision_token_shapes=[(FRAMES, H_PATCHES, W_PATCHES)],
            vision_sequence_indexes=vision_sequence_indexes,
            vision_mse_loss_indexes=vision_mse_loss_indexes,
            vision_timesteps=vision_timesteps,
            vision_noisy_frame_indexes=[vision_noisy_frame_indexes],
            action_tokens=[action_tokens],
            action_token_shapes=[(N_ACT, 1, 1)],
            action_sequence_indexes=action_sequence_indexes,
            action_mse_loss_indexes=action_mse_loss_indexes,
            action_timesteps=action_timesteps,
            action_noisy_frame_indexes=[action_noisy_frame_indexes],
            action_domain_ids=[action_domain_ids],
        )
        return dict(sample=torch.cat([out.sample[0].flatten(), out.action[0].flatten()]))


def data_gen_cosmos3():
    generator = torch.Generator().manual_seed(1)
    vision_indexes = torch.arange(N_TEXT, N_TEXT + N_VIS)
    action_indexes = torch.arange(N_TEXT + N_VIS, SEQUENCE_LENGTH)

    text_positions = torch.arange(N_TEXT).expand(3, -1)
    frame_positions = torch.arange(FRAMES).repeat_interleave(H_PATCHES * W_PATCHES) + N_TEXT
    row_positions = torch.arange(H_PATCHES).repeat_interleave(W_PATCHES).repeat(FRAMES)
    column_positions = torch.arange(W_PATCHES).repeat(H_PATCHES * FRAMES)
    vision_positions = torch.stack((frame_positions, row_positions, column_positions))
    action_time_positions = torch.arange(N_ACT) + N_TEXT + FRAMES
    action_spatial_positions = torch.zeros(N_ACT, dtype=torch.long)
    action_positions = torch.stack((action_time_positions, action_spatial_positions, action_spatial_positions))
    position_ids = torch.cat((text_positions, vision_positions, action_positions), dim=1)

    return dict(
        input_ids=torch.randint(0, 64, (N_TEXT,), generator=generator),
        text_indexes=torch.arange(N_TEXT),
        position_ids=position_ids,
        vision_tokens=torch.randn(1, LATENT_CHANNEL, FRAMES, LATENT_HW, LATENT_HW, generator=generator),
        vision_sequence_indexes=vision_indexes,
        vision_mse_loss_indexes=vision_indexes,
        vision_timesteps=torch.full((N_VIS,), 500.0),
        vision_noisy_frame_indexes=torch.arange(FRAMES),
        action_tokens=torch.randn(N_ACT, ACTION_DIM, generator=generator),
        action_sequence_indexes=action_indexes,
        action_mse_loss_indexes=action_indexes,
        action_timesteps=torch.full((N_ACT,), 500.0),
        action_noisy_frame_indexes=torch.arange(N_ACT),
        action_domain_ids=torch.tensor(0),
    )


if _TRANSFORMER_CLS is not None:
    model_zoo.register(
        name="diffusers_cosmos3_omni_transformer_tiny",
        model_fn=TinyCosmos3OmniTransformer,
        data_gen_fn=data_gen_cosmos3,
        output_transform_fn=lambda x: x,
        model_attribute=ModelAttribute(has_control_flow=True),
    )
