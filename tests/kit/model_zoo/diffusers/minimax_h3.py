import torch
import torch.distributed as dist
from diffusers import MiniMaxH3Transformer3DModel

from examples.images.minimax_h3.training import enable_deterministic_replay, training_batch
from tests.kit.benchmark import BenchmarkSpec, HFModel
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


class H3Checkpoint(HFModel):
    def __call__(self, pretrained=False):
        cls = self._cls()
        # Both FSDP paths distribute rank zero's weights. Avoid eight host copies of the checkpoint.
        if dist.is_initialized() and dist.get_rank() != 0:
            with torch.device("meta"):
                return cls()
        if not pretrained:
            return cls()

        from huggingface_hub import constants

        return cls.from_pretrained(
            self.repo,
            revision=self.revision,
            subfolder=self.subfolder,
            torch_dtype=torch.float32,
            local_files_only=constants.HF_HUB_OFFLINE,
        )


def benchmark_batch(model, micro_batch, seq_len, generator):
    from torch._subclasses.fake_tensor import unset_fake_temporarily

    c = model.config
    # Diffusers constructs indices from concrete CPU values, also during meta FLOP counting.
    with unset_fake_temporarily():
        if seq_len == 17:
            return sample_batch(micro_batch, c.in_channels, c.audio_in_channels, c.text_dim, c.patch_size, generator)
        if seq_len != 5912:
            raise ValueError(f"H3 supports layouts with 17 tokens or 5912 tokens per sample, got {seq_len}")
        video = torch.randn(micro_batch, c.in_channels, 37, 24, 24, generator=generator)
        audio = torch.randn(micro_batch, 2, 207, c.audio_in_channels, generator=generator)
        text = torch.randn(micro_batch, 170, c.text_dim, generator=generator)
        return training_batch(video, audio, text, c.patch_size, generator)


def h3_flops_per_token(model, seq_len, micro_batch=1):
    """Per-sample training FLOPs per packed row. The report uses a single sample per device."""
    text, audio, video = {17: (3, 6, 8), 5912: (170, 414, 5328)}[seq_len]
    c = model.config
    hidden = c.hidden_size
    width = c.num_attention_heads * c.attention_head_dim

    def stack(rows, depth):
        projections = 4 * hidden * width + 3 * hidden * c.ffn_dim
        return depth * rows * (6 * projections + 12 * rows * width)

    # The cached inputs have no input gradient. Both heads run on every row before indexing.
    inputs = text * c.text_dim + video * model.proj_in.in_features + audio * c.audio_in_channels
    flops = 4 * hidden * inputs + 6 * seq_len * hidden * (model.proj_out.out_features + c.audio_in_channels)
    flops += stack(text, c.num_refiner_layers) + stack(seq_len, c.num_layers)

    # Two timesteps, six modulations per modality and main block, two more for the final norm.
    table = 4 * c.freq_dim * c.time_embed_hidden_dim
    table += 6 * c.time_embed_dim * (c.time_embed_hidden_dim + (3 * 6 * c.num_layers + 2) * hidden)
    return (micro_batch * flops + 2 * table) / (micro_batch * seq_len)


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
    models={
        "tiny": tiny_model,
        "33b": H3Checkpoint(
            repo="MiniMaxAI/MiniMax-H3",
            revision="42ed227ee7df40d41602854ae760620d6eb651fe",
            model_class="colossalai.shardformer.modeling.minimax_h3.MiniMaxH3TrainingModel",
            subfolder="transformer",
        ),
    },
    seq_len=17,
    flops_fn=h3_flops_per_token,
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
