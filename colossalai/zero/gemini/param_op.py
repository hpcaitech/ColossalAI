"""Route Hugging Face experts through Gemini composite parameter operations."""

from functools import partial
from typing import Any

import torch.nn as nn

from colossalai.tensor.composite_param_op import run_module_as_param_op

__all__ = [
    "GEMINI_EXPERTS_IMPL_NAME",
    "enable_gemini_experts_implementation",
    "restore_gemini_experts_implementation",
]

GEMINI_EXPERTS_IMPL_NAME = "colossalai_gemini"


def _get_hf_experts_registry():
    try:
        from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
    except ImportError:
        return None
    return ALL_EXPERTS_FUNCTIONS


def _is_hf_experts_module(module: nn.Module, registry: Any) -> bool:
    """Return True if ``module`` looks like an HF v5 ``@use_experts_implementation`` module.

    Note:
        This relies on HuggingFace Transformers v5 internals: ``@use_experts_implementation``
        wraps ``forward`` with ``functools.wraps`` (preserving ``__wrapped__``) and references
        ``transformers.integrations.moe.ALL_EXPERTS_FUNCTIONS`` in its globals or closure.

        Known caveats when upgrading ``transformers`` or integrating custom modules:
        - False positive: another ``@functools.wraps`` decorator defined in the same
          ``transformers.integrations.moe`` module (sharing ``ALL_EXPERTS_FUNCTIONS`` in
          ``__globals__``) applied to a non-experts module would also match.
        - False negative: stacking an outer decorator above ``@use_experts_implementation``,
          instance-level monkey-patching of ``module.forward``, or a future HF refactor that
          drops ``__wrapped__`` / changes the dispatch decorator will cause this check to
          return ``False`` (safe for dense models, but HF MoE modules will not be wrapped).

        Verify native HF MoE tests whenever upgrading ``transformers``.
    """
    fwd = getattr(type(module), "forward", None)
    if fwd is None or not hasattr(fwd, "__wrapped__"):
        return False
    fwd_globals = getattr(fwd, "__globals__", None)
    if isinstance(fwd_globals, dict) and fwd_globals.get("ALL_EXPERTS_FUNCTIONS") is registry:
        return True
    for cell in getattr(fwd, "__closure__", None) or ():
        try:
            if cell.cell_contents is registry:
                return True
        except ValueError:
            continue
    return False


def _gemini_experts_forward(self: nn.Module, *args, **kwargs):
    registry = _get_hf_experts_registry()
    orig_impl = getattr(self, "_gemini_orig_experts_impl", None)
    fallback = type(self).forward.__wrapped__
    if registry is not None and orig_impl is not None and orig_impl != GEMINI_EXPERTS_IMPL_NAME:
        inner = registry.get_interface(orig_impl, fallback)
    else:
        inner = fallback
    return run_module_as_param_op(self, partial(inner, self), *args, **kwargs)


def enable_gemini_experts_implementation(model: nn.Module) -> bool:
    """Route HuggingFace v5 ``@use_experts_implementation`` modules through composite param ops."""
    registry = _get_hf_experts_registry()
    if registry is None or not hasattr(model, "set_experts_implementation"):
        return False

    experts_modules = [m for m in model.modules() if _is_hf_experts_module(m, registry)]
    if not experts_modules:
        return False

    model_cfg = getattr(model, "config", None)
    model_orig_impl = getattr(model_cfg, "_experts_implementation", None)
    if model_orig_impl == GEMINI_EXPERTS_IMPL_NAME:
        model_orig_impl = getattr(model, "_gemini_orig_experts_impl", None)

    for submod in experts_modules:
        sub_cfg = getattr(submod, "config", None)
        sub_orig = getattr(sub_cfg, "_experts_implementation", model_orig_impl)
        if sub_orig == GEMINI_EXPERTS_IMPL_NAME:
            sub_orig = getattr(submod, "_gemini_orig_experts_impl", model_orig_impl)
        submod._gemini_orig_experts_impl = sub_orig

    registry[GEMINI_EXPERTS_IMPL_NAME] = _gemini_experts_forward
    model._gemini_wrapped_experts_modules = experts_modules
    model._gemini_orig_experts_impl = model_orig_impl
    model.set_experts_implementation(GEMINI_EXPERTS_IMPL_NAME)
    return True


def restore_gemini_experts_implementation(model: nn.Module) -> None:
    """Restore any HuggingFace experts implementation switched by :func:`enable_gemini_experts_implementation`."""
    experts_modules = getattr(model, "_gemini_wrapped_experts_modules", None)
    if not experts_modules:
        return
    orig_impl = getattr(model, "_gemini_orig_experts_impl", None)
    if orig_impl is not None and hasattr(model, "set_experts_implementation"):
        model.set_experts_implementation(orig_impl)
    else:
        model_cfg = getattr(model, "config", None)
        if model_cfg is not None and getattr(model_cfg, "_experts_implementation", None) == GEMINI_EXPERTS_IMPL_NAME:
            model_cfg._experts_implementation = orig_impl
        for submod in experts_modules:
            sub_cfg = getattr(submod, "config", None)
            sub_orig = getattr(submod, "_gemini_orig_experts_impl", orig_impl)
            if sub_cfg is not None and getattr(sub_cfg, "_experts_implementation", None) == GEMINI_EXPERTS_IMPL_NAME:
                sub_cfg._experts_implementation = sub_orig

    for submod in experts_modules:
        if hasattr(submod, "_gemini_orig_experts_impl"):
            delattr(submod, "_gemini_orig_experts_impl")
    if hasattr(model, "_gemini_wrapped_experts_modules"):
        delattr(model, "_gemini_wrapped_experts_modules")
    if hasattr(model, "_gemini_orig_experts_impl"):
        delattr(model, "_gemini_orig_experts_impl")
