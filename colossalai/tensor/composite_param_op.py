"""Run composite operations within a single parameter hook scope."""

from functools import wraps
from typing import Any, Callable, List

import torch
import torch.nn as nn
from torch.nn.utils.stateless import _reparametrize_module

from .colo_parameter import ColoParameter
from .param_op_hook import ColoParamOpHookManager

__all__ = ["gemini_param_op", "run_module_as_param_op"]


def _collect_dispatch_objs(obj: Any, out: List[Any]) -> None:
    if torch.is_tensor(obj):
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_dispatch_objs(item, out)
    elif isinstance(obj, dict):
        for item in obj.values():
            _collect_dispatch_objs(item, out)


def gemini_param_op(fn: Callable) -> Callable:
    """Wrap a Python function so Gemini treats it as a single composite operator.

    When called with one or more :class:`ColoParameter` arguments while Gemini hooks are active,
    ``pre_op`` / ``post_op`` run once around the entire function body and inner view operations
    (such as slicing, transpose, reshape, or squeeze) execute inside ``DisableTorchFunction``.
    """
    if fn.__name__.startswith("__"):
        raise ValueError(
            f"gemini_param_op cannot wrap dunder function {fn.__name__!r} because "
            "ColoParameter.is_no_hook_op skips dunder names."
        )

    @wraps(fn)
    def wrapper(*args, **kwargs):
        objs: List[Any] = []
        _collect_dispatch_objs(args, objs)
        if kwargs:
            _collect_dispatch_objs(kwargs, objs)
        if objs and torch.overrides.has_torch_function(objs):
            # Pass the unwrapped `fn` so ColoTensor.__torch_function__ executes `fn`
            # directly under DisableTorchFunction without re-entering `wrapper`.
            return torch.overrides.handle_torch_function(fn, objs, *args, **kwargs)
        return fn(*args, **kwargs)

    return wrapper


def run_module_as_param_op(module: nn.Module, inner_fn: Callable, *args, **kwargs):
    """Execute a module invocation as a single composite operator under Gemini.

    Pass the parameters to :meth:`ColoParameter.__torch_function__` and bind the resulting
    views for ``inner_fn``. The outer module call owns the forward hooks.
    """
    if getattr(module, "_gemini_inside", False) or not ColoParamOpHookManager.has_hook():
        return inner_fn(*args, **kwargs)

    named_params = list(module.named_parameters())
    if not named_params or not any(isinstance(p, ColoParameter) for _, p in named_params):
        return inner_fn(*args, **kwargs)

    names = [n for n, _ in named_params]
    params = tuple(p for _, p in named_params)

    def module_as_op(param_views, *call_args, **call_kwargs):
        module._gemini_inside = True
        try:
            with _reparametrize_module(module, dict(zip(names, param_views)), tie_weights=True):
                return inner_fn(*call_args, **call_kwargs)
        finally:
            module._gemini_inside = False

    return ColoParameter.__torch_function__(module_as_op, (ColoParameter,), (params, *args), kwargs)
