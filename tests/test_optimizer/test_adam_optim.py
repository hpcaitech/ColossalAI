from copy import deepcopy
from typing import Type, Union

import pytest
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW

from colossalai.nn.optimizer import CPUAdam, FusedAdam, HybridAdam
from tests.kit.model_zoo import model_zoo
from tests.test_optimizer._utils import force_assign_grad, setup_param_groups

_ALLOWED_OPTIM_DEVICES = [
    (FusedAdam, torch.device("cuda:0")),
    (CPUAdam, torch.device("cpu")),
    (CPUAdam, torch.device("cuda:0")),
    (HybridAdam, torch.device("cpu")),
    (HybridAdam, torch.device("cuda:0")),
]

_ALLOWED_P_G_TYPES = [
    (torch.float, torch.float),  # pure fp32
    (torch.float, torch.half),  # fp16 amp
    (torch.float, torch.bfloat16),  # bfloat16 amp
]

N_STEPS = 3


def set_grad(model: nn.Module, torch_model: nn.Module, g_dtype: torch.dtype) -> None:
    for p, torch_p in zip(model.parameters(), torch_model.parameters()):
        torch_p.grad = torch.rand_like(torch_p)
        # avoid inconsistent grad and param dtype error
        force_assign_grad(p, g_dtype, torch_p.grad)


@pytest.mark.parametrize("optim_cls, device", _ALLOWED_OPTIM_DEVICES)
@pytest.mark.parametrize("adamw", [False, True])
@pytest.mark.parametrize("p_dtype, g_dtype", _ALLOWED_P_G_TYPES)
def test_adam_optim_on_bert(
    optim_cls: Union[Type[FusedAdam], Type[CPUAdam], Type[HybridAdam]],
    device: torch.device,
    adamw: bool,
    p_dtype: torch.dtype,
    g_dtype: torch.dtype,
) -> None:
    model_fn, *_ = next(iter(model_zoo.get_sub_registry("transformers_bert_for_sequence_classification").values()))
    torch_model = model_fn().to(device)
    model = deepcopy(torch_model).to(p_dtype)
    lr = 1e-3
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    torch_optim_cls = AdamW if adamw else Adam
    torch_optim = torch_optim_cls(setup_param_groups(torch_model), lr=lr, betas=(beta1, beta2), eps=eps)
    optim = optim_cls(setup_param_groups(model), lr=lr, betas=(beta1, beta2), eps=eps, adamw_mode=adamw)

    rtol, atol = 1e-5, 1e-5
    if p_dtype is torch.float16 or g_dtype is torch.float16:
        rtol, atol = 2e-3, 2e-3
    if p_dtype is torch.bfloat16 or g_dtype is torch.bfloat16:
        rtol, atol = 4e-3, 4e-3

    for _ in range(N_STEPS):
        set_grad(model, torch_model, g_dtype)
        torch_optim.step()
        optim.step()
        torch_optim.zero_grad()
        optim.zero_grad()
        for p, torch_p in zip(model.parameters(), torch_model.parameters()):
            # if overflow, the weight won't be updated. so there will be no nan in p
            assert not torch.isnan(p).any()
            assert torch.allclose(p.float(), torch_p, rtol=rtol, atol=atol)


_DIV_SCALE_OPTIM_DEVICES = [
    (CPUAdam, torch.device("cpu")),
    (CPUAdam, torch.device("cuda:0")),
    (HybridAdam, torch.device("cpu")),
    (HybridAdam, torch.device("cuda:0")),
]


def _reference_adam_step(param, grad, exp_avg, exp_avg_sq, step, lr, betas, eps, weight_decay, adamw, bias_correction):
    """fp32 Adam(W) step on a gradient that is already divided by ``div_scale``."""
    beta1, beta2 = betas
    if weight_decay != 0:
        if adamw:
            param.mul_(1 - lr * weight_decay)
        else:
            grad = grad + weight_decay * param
    exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    bias_correction1 = 1 - beta1**step if bias_correction else 1.0
    bias_correction2 = 1 - beta2**step if bias_correction else 1.0
    denom = (exp_avg_sq.sqrt() / bias_correction2**0.5).add_(eps)
    param.addcdiv_(exp_avg, denom, value=-lr / bias_correction1)


@pytest.mark.parametrize("optim_cls, device", _DIV_SCALE_OPTIM_DEVICES)
@pytest.mark.parametrize("p_dtype, g_dtype", _ALLOWED_P_G_TYPES)
@pytest.mark.parametrize("adamw", [False, True])
@pytest.mark.parametrize("bias_correction", [True, False])
def test_adam_optim_div_scale(
    optim_cls: Union[Type[CPUAdam], Type[HybridAdam]],
    device: torch.device,
    p_dtype: torch.dtype,
    g_dtype: torch.dtype,
    adamw: bool,
    bias_correction: bool,
) -> None:
    """``step(div_scale=...)`` divides the gradient on every path, including the PyTorch fallback (bf16 gradients on
    CPU, and CPUAdam on CUDA), and leaves the caller's gradient untouched. The scale changes between steps, as with
    gradient clipping: a constant scale largely cancels out in Adam's ``m / sqrt(v)`` and would hide a dropped one."""
    torch.manual_seed(0)
    lr, betas, eps, weight_decay = 1e-2, (0.9, 0.999), 1e-8, 0.1
    div_scales = [8.0, 2.0, 32.0]
    param = nn.Parameter(torch.randn(256, device=device, dtype=p_dtype))
    ref_param = param.detach().float().clone()
    ref_exp_avg, ref_exp_avg_sq = torch.zeros_like(ref_param), torch.zeros_like(ref_param)
    optim = optim_cls(
        [param],
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        bias_correction=bias_correction,
        adamw_mode=adamw,
    )

    rtol, atol = 1e-5, 1e-5
    if g_dtype is torch.float16:
        rtol, atol = 2e-3, 2e-3
    if g_dtype is torch.bfloat16:
        rtol, atol = 4e-3, 4e-3

    for step, div_scale in enumerate(div_scales[:N_STEPS], start=1):
        scaled_grad = (torch.randn(256, device=device) * div_scale).to(g_dtype)
        force_assign_grad(param, g_dtype, scaled_grad)
        grad_before = param.grad.clone()
        optim.step(div_scale=div_scale)
        assert torch.equal(param.grad, grad_before)
        _reference_adam_step(
            ref_param,
            scaled_grad.float() / div_scale,
            ref_exp_avg,
            ref_exp_avg_sq,
            step,
            lr,
            betas,
            eps,
            weight_decay,
            adamw,
            bias_correction,
        )
        optim.zero_grad()
        torch.testing.assert_close(param.detach().float(), ref_param, rtol=rtol, atol=atol)
