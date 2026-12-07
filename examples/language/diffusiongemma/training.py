"""Compatibility imports for the library DiffusionGemma training adapter."""

from colossalai.shardformer.modeling.diffusion_gemma import (
    DiffusionGemmaTrainingModel,
    freeze_non_text,
    parameter_aliases,
)

__all__ = ["DiffusionGemmaTrainingModel", "freeze_non_text", "parameter_aliases"]
