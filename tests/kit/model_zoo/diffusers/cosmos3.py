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


# ---- L4 benchmark: the real Edge size ----------------------------------------------------------
#
# The benchmark feeds the transformer synthetic packs of the recipe geometry (the pinned DROID window the
# L2 probes use: canvas 528x640 at 15 fps, 33 frames -> a (1, 48, 9, 33, 40) latent, 32 actions of 8 real
# dims plus the initial-state row). The VAE and the dataloader are not part of the measurement, per the
# framework (one fixed-shape batch, built before the first step).
#
# A batch is a LIST of single-sample packs and the loss runs one forward per sample: the stock diffusers
# processor computes single-sample packs only, and the policy's processor needs no TwoWayPackedMeta for
# them either, so both implementations consume the same batch and compute the same mathematics. micro_batch
# scales the list; the sequence is set by the geometry, so only micro_batch is searchable.

from ...benchmark import BenchmarkSpec, HFModel

COSMOS3_EDGE_REPO = "nvidia/Cosmos3-Edge"
COSMOS3_EDGE_REVISION = "344d602b128d1bbdacb43b08d0a3626f46343e29"
BENCH_LATENT = (1, 48, 9, 33, 40)
BENCH_CANVAS = (528, 640)
BENCH_ACTIONS = 32
BENCH_REAL_ACTION_DIM = 8
BENCH_TASK = "pick up the mug and place it on the shelf"


# The published transformer configuration of nvidia/Cosmos3-Edge at the pinned revision, written out so
# that building the size with random weights needs no download (the CI runner has no Hub access); the
# Qwen3 entry does the same. Keys the diffusers class does not take are ignored by from_config with a
# warning, exactly as when read from the repository.
COSMOS3_EDGE_CONFIG = {
    "action_dim": 64,
    "action_gen": True,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "base_fps": 24,
    "enable_fps_modulation": True,
    "head_dim": 128,
    "hidden_act": "relu2",
    "hidden_size": 2048,
    "intermediate_size": 9216,
    "latent_channel": 48,
    "latent_patch_size": 2,
    "num_attention_heads": 16,
    "num_embodiment_domains": 32,
    "num_hidden_layers": 28,
    "num_key_value_heads": 8,
    "patch_latent_dim": 192,
    "qk_norm_for_text": False,
    "rms_norm_eps": 1e-05,
    "rope_axes_dim": [24, 20, 20],
    "rope_scaling": {"mrope_section": [24, 20, 20]},
    "rope_theta": 100000000,
    "sound_dim": None,
    "sound_gen": False,
    "sound_latent_fps": 25,
    "timestep_scale": 0.001,
    "unified_3d_mrope_reset_spatial_ids": True,
    "unified_3d_mrope_temporal_modality_margin": 15000,
    "use_und_k_norm_for_gen": True,
    "vocab_size": 131072,
}


def _bench_pack(model, generator):
    # Resolved to the local snapshot first: the shared offline cache has no .no_exist records, and
    # transformers probes optional files (vocab.json and friends) that raise offline on a bare repo id.
    import os
    from types import SimpleNamespace

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from examples.worldmodel.cosmos3 import packing

    snapshot = snapshot_download(
        COSMOS3_EDGE_REPO,
        revision=COSMOS3_EDGE_REVISION,
        allow_patterns=["text_tokenizer/*"],
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(snapshot, "text_tokenizer"))
    prompt = packing.build_action_json_prompt(
        BENCH_TASK,
        num_frames=BENCH_ACTIONS + 1,
        fps=15.0,
        canvas_hw=list(BENCH_CANVAS),
        aspect="4,3",
        additional_view_description=None,
        idle_frames=0,
        total_action_frames=BENCH_ACTIONS + 1,
    )
    input_ids = packing.tokenize_prompt(prompt, tokenizer, cfg_dropout_rate=0.0)
    cfg = SimpleNamespace(
        latent_patch_size=int(model.config.latent_patch_size), action_dim=int(model.config.action_dim)
    )
    latent = torch.randn(BENCH_LATENT, generator=generator, dtype=torch.float32)
    action = torch.randn(BENCH_ACTIONS, BENCH_REAL_ACTION_DIM, generator=generator, dtype=torch.float32)
    state = torch.randn(BENCH_REAL_ACTION_DIM, generator=generator, dtype=torch.float32)
    inputs, targets = packing.pack_one(
        latent,
        action,
        input_ids,
        cfg,
        state=state,
        fps=15.0,
        resolution="480",
        device="cpu",
        generator=generator,
        payload_dtype=torch.float32,
    )
    return {"inputs": inputs, "targets": targets}


def cosmos3_batch(model, micro_batch, seq_len, generator):
    samples = [_bench_pack(model, generator) for _ in range(micro_batch)]
    built = int(samples[0]["inputs"]["sequence_length"])
    if seq_len != built:
        raise ValueError(
            f"the Cosmos3 sequence is set by the recipe geometry: the pack is {built} tokens, not {seq_len}"
        )
    return {"samples": samples}


def cosmos3_tokens(batch):
    return sum(int(sample["inputs"]["sequence_length"]) for sample in batch["samples"])


def _to(value, device, dtype):
    if torch.is_tensor(value):
        return value.to(device=device, dtype=dtype) if value.is_floating_point() else value.to(device=device)
    if isinstance(value, list):
        return [_to(item, device, dtype) for item in value]
    return value


def cosmos3_loss(model, batch):
    from examples.worldmodel.cosmos3 import packing

    parameter = next(p for p in model.parameters())
    device, dtype = parameter.device, parameter.dtype
    losses = []
    for sample in batch["samples"]:
        inputs = {k: _to(v, device, dtype) for k, v in sample["inputs"].items()}
        # pack_one returns one sample's bare tensors; compute_loss takes the batch contract (lists per sample)
        targets = {
            k: ([_to(v, device, torch.float32)] if torch.is_tensor(v) else v) for k, v in sample["targets"].items()
        }
        losses.append(packing.compute_loss(model(**inputs), targets))
    return torch.stack(losses).mean()


def cosmos3_freeze(model):
    from examples.worldmodel.cosmos3.train_sft import select_trainable_parameters

    select_trainable_parameters(model)


def cosmos3_colossalai(model):
    from colossalai.shardformer import ShardConfig, ShardFormer
    from colossalai.shardformer.policies.cosmos3 import Cosmos3OmniPolicy

    ShardFormer(ShardConfig(enable_tensor_parallelism=False)).optimize(model, policy=Cosmos3OmniPolicy())


def cosmos3_flops_per_token(model, seq_len):
    """Model FLOPs per packed token, PaLM convention: 2 per multiply-add forward, 6 with the backward.

    MoT routes every token through exactly one expert tower, so the per-token weight count is one tower's:
    attention q/k/v/o (GQA) plus the two-matrix MLP. Attention scores are counted whole: the DM block, which
    is most of the pack, attends bidirectionally; halving the AR block's causal share would change the total
    by under 2%. Checked against the on-device count (3.54 GF/token forward, 2026-12-16): +0.6%.
    """
    config = model.config
    heads_dim = int(config.num_attention_heads) * int(config.head_dim)
    kv_dim = int(config.num_key_value_heads) * int(config.head_dim)
    hidden = int(config.hidden_size)
    intermediate = int(config.intermediate_size)
    layers = int(config.num_hidden_layers)
    weights_per_layer = hidden * heads_dim + 2 * hidden * kv_dim + heads_dim * hidden + 2 * hidden * intermediate
    forward = layers * (2 * weights_per_layer + 4 * seq_len * heads_dim)
    return 3 * forward


if _TRANSFORMER_CLS is not None:
    COSMOS3_EDGE_BENCHMARK = BenchmarkSpec(
        models={
            "4b": HFModel(
                COSMOS3_EDGE_REPO,
                COSMOS3_EDGE_REVISION,
                "diffusers.Cosmos3OmniTransformer",
                config=COSMOS3_EDGE_CONFIG,
                subfolder="transformer",
            )
        },
        seq_len=3230,
        micro_batch=1,
        batch_fn=cosmos3_batch,
        tokens_fn=cosmos3_tokens,
        loss_fn=cosmos3_loss,
        prepare_fn=cosmos3_freeze,
        implementations={"colossalai": cosmos3_colossalai},
        flops_fn=cosmos3_flops_per_token,
        searchable=("micro_batch",),
        count_on_device=True,
    )


if _TRANSFORMER_CLS is not None:
    model_zoo.register(
        name="diffusers_cosmos3_omni_transformer_tiny",
        model_fn=TinyCosmos3OmniTransformer,
        data_gen_fn=data_gen_cosmos3,
        output_transform_fn=lambda x: x,
        model_attribute=ModelAttribute(has_control_flow=True, benchmark=COSMOS3_EDGE_BENCHMARK),
    )
