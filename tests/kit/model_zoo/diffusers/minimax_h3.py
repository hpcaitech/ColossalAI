import torch
from diffusers import MiniMaxH3Transformer3DModel

from examples.images.minimax_h3.training import enable_deterministic_replay, training_batch
from tests.kit.benchmark import BenchmarkSpec
from tests.kit.numerics import NumericsSpec

from ..registry import ModelAttribute, model_zoo

TINY = dict(
    num_attention_heads=2,
    attention_head_dim=32,
    num_layers=1,
    num_refiner_layers=1,
    hidden_size=32,
    ffn_dim=64,
    text_dim=12,
    in_channels=4,
    audio_in_channels=8,
    freq_dim=16,
    time_embed_hidden_dim=32,
    time_embed_dim=16,
    rope_freq_dim=4,
)


def tiny_model():
    from colossalai.shardformer.modeling.minimax_h3 import MiniMaxH3TrainingModel

    return MiniMaxH3TrainingModel(**TINY)


class H3Reference(MiniMaxH3Transformer3DModel):
    def forward(self, *, video_target, audio_target, **inputs):
        video, audio = super().forward(**inputs, return_dict=False)
        dtype = torch.promote_types(video.dtype, torch.float32)
        video_loss = (video.to(dtype) - video_target.to(dtype)).square().mean()
        audio_loss = (audio.to(dtype) - audio_target.to(dtype)).square().mean()
        return dict(
            video=video, audio=audio, video_loss=video_loss, audio_loss=audio_loss, loss=(video_loss + audio_loss) / 2
        )


def reference():
    return H3Reference(**TINY)


def sample_batch(micro_batch, video_channels, audio_channels, text_dim, patch_size, generator=None):
    # Three text rows, six audio rows and eight video patches.
    video = torch.randn(micro_batch, video_channels, 2, 4, 4, generator=generator)
    audio = torch.randn(micro_batch, 2, 3, audio_channels, generator=generator)
    text = torch.randn(micro_batch, 3, text_dim, generator=generator)
    return training_batch(video, audio, text, patch_size, generator)


def benchmark_batch(model, micro_batch, seq_len, generator):
    config = model.config
    batch = sample_batch(
        micro_batch, config.in_channels, config.audio_in_channels, config.text_dim, config.patch_size, generator
    )
    tokens = batch["token_tags"].numel()
    if seq_len != tokens:
        raise ValueError(f"The H3 benchmark layout has {tokens} tokens per sample, got seq_len={seq_len}")
    return batch


def tiny_batch():
    return sample_batch(1, TINY["in_channels"], TINY["audio_in_channels"], TINY["text_dim"], (1, 2, 2))


def packed_tokens(batch):
    return batch["token_tags"].numel() * batch["hidden_states"].shape[0]


def bench_loss(model, batch):
    return model(**batch)["loss"]


def use_fa3(model):
    """Swap only the benchmark implementation. The hybrid plugin applies ShardFormer at boost time."""
    from colossalai.shardformer.policies.minimax_h3 import set_attention_backend

    return set_attention_backend(model, "fa3")


benchmark = BenchmarkSpec(
    models={"tiny": tiny_model},
    seq_len=17,
    count_on_device=True,
    batch_fn=benchmark_batch,
    tokens_fn=packed_tokens,
    loss_fn=bench_loss,
    implementations={"fa3": use_fa3},
    searchable=("micro_batch",),
)


def prepare_numerics(model):
    # H3 sums gradients from many rows into shared timestep/modality embeddings.
    enable_deterministic_replay()
    model.enable_gradient_checkpointing()


model_zoo.register(
    "diffusers_minimax_h3",
    tiny_model,
    tiny_batch,
    lambda out: out,
    lambda out: out["loss"],
    ModelAttribute(
        has_control_flow=True,
        benchmark=benchmark,
        numerics=NumericsSpec(
            reference_fn=reference,
            prepare_fn=prepare_numerics,
            use_model_loss=True,
        ),
    ),
)
