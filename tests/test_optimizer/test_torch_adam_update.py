"""CPU checks of the PyTorch fallback update of CPUAdam / HybridAdam.

``CPUAdam`` and ``HybridAdam`` use ``torch_adam_update`` for the cases their compiled kernels do not cover: bf16
gradients on CPU, parameters on NPU, and ``CPUAdam`` parameters on CUDA. Constructing either optimizer needs the
compiled kernels, so these tests call the method through the class; it does not use ``self``.
"""

import math

import pytest
import torch

from colossalai.nn.optimizer import CPUAdam

LR, BETA1, BETA2, EPS = 1e-2, 0.9, 0.999, 1e-8


def _reference(data, grad, exp_avg, exp_avg_sq, weight_decay, use_adamw, div_scale, bias_correction1, bias_correction2):
    grad = grad.float()
    if div_scale > 0:
        grad = grad / div_scale
    if weight_decay != 0:
        if use_adamw:
            data = data * (1 - LR * weight_decay)
        else:
            grad = grad + weight_decay * data
    exp_avg = BETA1 * exp_avg + (1 - BETA1) * grad
    exp_avg_sq = BETA2 * exp_avg_sq + (1 - BETA2) * grad * grad
    denom = exp_avg_sq.sqrt() / math.sqrt(bias_correction2) + EPS
    return data - LR / bias_correction1 * exp_avg / denom, exp_avg, exp_avg_sq


def _update(data, grad, exp_avg, exp_avg_sq, weight_decay, use_adamw, div_scale, bias_correction1, bias_correction2):
    CPUAdam.torch_adam_update(
        None,
        data,
        grad,
        exp_avg,
        exp_avg_sq,
        LR,
        BETA1,
        BETA2,
        EPS,
        weight_decay,
        bias_correction1,
        bias_correction2,
        use_adamw,
        div_scale,
    )


@pytest.mark.parametrize("g_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_adamw", [False, True])
@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
@pytest.mark.parametrize("div_scale", [-1, 8.0])
def test_torch_adam_update_div_scale(g_dtype, use_adamw, weight_decay, div_scale):
    torch.manual_seed(0)
    data = torch.randn(64)
    grad = (torch.randn(64) * 8).to(g_dtype)
    exp_avg, exp_avg_sq = torch.randn(64).abs(), torch.randn(64).abs()
    bias_correction1, bias_correction2 = 1 - BETA1**3, 1 - BETA2**3
    expected = _reference(
        data, grad, exp_avg, exp_avg_sq, weight_decay, use_adamw, div_scale, bias_correction1, bias_correction2
    )
    grad_before = grad.clone()

    _update(data, grad, exp_avg, exp_avg_sq, weight_decay, use_adamw, div_scale, bias_correction1, bias_correction2)

    for actual, ref in zip((data, exp_avg, exp_avg_sq), expected):
        torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-6)
    # the division must not write into the caller's gradient, which ``grad.to(data.dtype)`` returns as is for fp32
    assert torch.equal(grad, grad_before)


@pytest.mark.parametrize("bias_correction", [True, False])
def test_bias_corrections_follow_group_setting(bias_correction):
    group = {"bias_correction": bias_correction}
    corrections = CPUAdam._bias_corrections(group, 3, BETA1, BETA2)
    if bias_correction:
        assert corrections == pytest.approx((1 - BETA1**3, 1 - BETA2**3))
    else:
        assert corrections == (1.0, 1.0)
