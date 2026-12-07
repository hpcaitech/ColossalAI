"""Compatibility imports for the shared categorical diffusion APIs.

New callers should import the sampler from colossalai.nn.diffusion and the
per-example loss from colossalai.nn.loss.diffusion.
"""

from .diffusion import sample_categorical_tokens
from .loss.diffusion import categorical_diffusion_loss

__all__ = ["categorical_diffusion_loss", "sample_categorical_tokens"]
