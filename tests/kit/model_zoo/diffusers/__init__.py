from importlib.util import find_spec

from .diffusers import *

if find_spec("diffusers.models.transformers.transformer_minimax_h3") is not None:
    from . import minimax_h3
