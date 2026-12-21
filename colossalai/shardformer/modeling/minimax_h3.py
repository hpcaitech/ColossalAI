"""A text-to-audio-video flow-matching objective on the native Diffusers H3 backbone."""

from functools import wraps

import torch
from diffusers import MiniMaxH3Transformer3DModel
from torch.nn import functional as F


class MiniMaxH3TrainingModel(MiniMaxH3Transformer3DModel):
    """Add equally weighted per-modality mean velocity losses to H3's two predictions."""

    @wraps(MiniMaxH3Transformer3DModel.__init__)
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # FSDP exposes linear weights as tensor views during forward. Diffusers 0.40
        # queries each projection's parameters, then buffers, to select its input dtype.
        projections = [
            self.proj_in,
            self.audio_proj_in,
            self.context_embedder,
            self.time_embedder.linear_1,
            self.proj_out,
            self.norm_out.linear,
            *(block.adaln_proj.linear for block in self.transformer_blocks),
        ]
        for projection in projections:
            projection.register_buffer(
                "_compute_dtype", torch.empty(0, dtype=projection.weight.dtype), persistent=False
            )

    def forward(self, *, video_target, audio_target, **model_inputs):
        output = super().forward(**model_inputs)
        video_loss = _velocity_mse(output.sample, video_target)
        audio_loss = _velocity_mse(output.audio_sample, audio_target)
        return dict(
            video=output.sample,
            audio=output.audio_sample,
            video_loss=video_loss,
            audio_loss=audio_loss,
            loss=(video_loss + audio_loss) * 0.5,
        )


def _velocity_mse(prediction, target):
    # Accumulate half-precision errors in FP32 while preserving the numerical tool's FP64 reference.
    if prediction.element_size() < 4:
        prediction = prediction.float()
    return F.mse_loss(prediction, target.to(prediction.dtype))
