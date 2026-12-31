import pytest
import torch
from packaging import version
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from colossalai.kernel.triton import rms_layernorm
from colossalai.testing.utils import parameterize

try:
    import triton  # noqa

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False
    print("please install triton from https://github.com/openai/triton")

TRITON_CUDA_SUPPORT = version.parse(torch.version.cuda) > version.parse("11.4")


@pytest.mark.skipif(
    not TRITON_CUDA_SUPPORT or not HAS_TRITON, reason="triton requires cuda version to be higher than 11.4"
)
@parameterize("M", [2, 4, 8, 16])
@parameterize("N", [64, 128])
def test_layer_norm(M, N):
    dtype = torch.float16
    eps = 1e-5
    x_shape = (M, N)
    w_shape = (x_shape[-1],)
    weight = torch.ones(w_shape, dtype=dtype, device="cuda")
    residual = torch.rand(x_shape, dtype=dtype, device="cuda")
    residual_copy = residual.clone()
    rms_norm = LlamaRMSNorm(hidden_size=N, eps=eps).cuda()
    x = -2.3 + 0.5 * torch.randn(x_shape, dtype=dtype, device="cuda")
    x_copy = x.clone()

    y_triton, _ = rms_layernorm(x, weight, eps=eps)
    y_llama = rms_norm.forward(x).to(dtype)

    assert y_triton.shape == y_llama.shape
    assert torch.allclose(y_triton, y_llama, atol=1e-5, rtol=1e-3)

    y_triton, residual = rms_layernorm(x, weight, eps=eps, residual=residual)

    x = x_copy + residual_copy

    y_llama = rms_norm.forward(x).to(dtype)

    assert y_triton.shape == y_llama.shape
    assert torch.allclose(y_triton, y_llama, atol=1e-5, rtol=1e-3)
    assert torch.allclose(x, residual, atol=1e-5, rtol=1e-3)


def _reference_rmsnorm(x, weight, eps):
    x_fp32 = x.float()
    rstd = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * rstd * weight.float()).to(x.dtype)


@pytest.mark.skipif(
    not TRITON_CUDA_SUPPORT or not HAS_TRITON, reason="triton requires cuda version to be higher than 11.4"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_rmsnorm_non_contiguous_no_oob(dtype):
    torch.manual_seed(0)
    M, N = 4, 48
    eps = 1e-5

    x_buf = torch.randn(M, 2 * N, device="cuda", dtype=dtype)
    x_nc = x_buf[:, :N]
    w = torch.randn(N, device="cuda", dtype=dtype)

    canary = torch.full((2 * M, N), 99.0, device="cuda", dtype=dtype)
    norm_out = canary[:M]
    y_got, _ = rms_layernorm(x_nc, w, eps, norm_output=norm_out)
    y_ref = _reference_rmsnorm(x_nc, w, eps)

    atol, rtol = (1e-2, 1e-2) if dtype == torch.bfloat16 else (1e-3, 1e-3)
    assert torch.allclose(y_got, y_ref, atol=atol, rtol=rtol)
    assert torch.equal(canary[M:], torch.full((M, N), 99.0, device="cuda", dtype=dtype))

    # Default output allocation with non-contiguous input and column-strided view
    x_col = x_buf[:, ::2]
    y_col, _ = rms_layernorm(x_col, w, eps)
    assert torch.allclose(y_col, _reference_rmsnorm(x_col, w, eps), atol=atol, rtol=rtol)

    # Residual kernel with distinct strides across x, norm_output, and residual
    r_buf = torch.randn(M, 3 * N, device="cuda", dtype=dtype)
    r_nc = r_buf[:, :N]
    x_res_buf = torch.randn(M, 2 * N, device="cuda", dtype=dtype)
    x_res_nc = x_res_buf[:, :N]
    x_res_expected = (x_res_nc.float() + r_nc.float()).to(dtype)

    canary.fill_(99.0)
    y_res, x_out = rms_layernorm(x_res_nc, w, eps, norm_output=canary[:M], residual=r_nc)
    y_res_ref = _reference_rmsnorm(x_res_expected, w, eps)

    assert torch.allclose(x_out, x_res_expected, atol=atol, rtol=rtol)
    assert torch.allclose(y_res, y_res_ref, atol=atol, rtol=rtol)
    assert torch.equal(canary[M:], torch.full((M, N), 99.0, device="cuda", dtype=dtype))


@pytest.mark.skipif(
    not TRITON_CUDA_SUPPORT or not HAS_TRITON, reason="triton requires cuda version to be higher than 11.4"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_preserves_fp32_bf16_range_and_precision(dtype):
    eps = 1e-5
    x = torch.full((4, 32), 1.0, device="cuda", dtype=dtype)
    w = torch.full((32,), 100000.0, device="cuda", dtype=dtype)

    y, _ = rms_layernorm(x, w, eps)
    y_ref = _reference_rmsnorm(x, w, eps)
    assert torch.isfinite(y).all()
    assert torch.allclose(y, y_ref, atol=1e-1, rtol=1e-2)

    # Residual sum > fp16 max (65504) must not overflow to inf before normalization
    x_large = torch.full((4, 32), 50000.0, device="cuda", dtype=dtype)
    r_large = torch.full((4, 32), 50000.0, device="cuda", dtype=dtype)
    w_ones = torch.ones((32,), device="cuda", dtype=dtype)
    y_res, x_updated = rms_layernorm(x_large, w_ones, eps, residual=r_large)
    assert torch.isfinite(x_updated).all()
    assert torch.isfinite(y_res).all()
    assert torch.allclose(x_updated, torch.full_like(x_updated, 100000.0), rtol=1e-2, atol=1.0)
    assert torch.allclose(y_res, torch.ones_like(y_res), rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    test_layer_norm()
