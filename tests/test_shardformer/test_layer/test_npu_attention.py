"""Ascend attention acceptance with real kernels and an independent CPU oracle.

Set COLOSSALAI_TEST_NPU_ATTENTION=1 to require NPU availability instead of skipping.
Run with COLOSSALAI_ACCELERATOR=npu and ASCEND_RT_VISIBLE_DEVICES set to an idle device.
"""

import json
import os

import pytest
import torch

from colossalai.shardformer.layer.attn import ColoAttention
from colossalai.shardformer.layer.two_way_attn import (
    TwoWayPackedMeta,
    naive_two_way_flat_attention,
    two_way_flat_attention,
)
from tests.kit.numerics import judge
from tests.test_shardformer.test_layer.test_attention_backends import _reference as _dense_precision_reference


@pytest.fixture(scope="module")
def npu():
    required = os.environ.get("COLOSSALAI_TEST_NPU_ATTENTION") == "1"
    try:
        import torch_npu
    except ImportError:
        if required:
            pytest.fail("NPU acceptance requires torch_npu")
        pytest.skip("torch_npu is unavailable")
    if not torch.npu.is_available():
        if required:
            pytest.fail("NPU acceptance requires an available Ascend device")
        pytest.skip("Ascend device is unavailable")
    torch.npu.set_device(0)
    return torch_npu


@pytest.fixture
def native_calls(npu, monkeypatch):
    # Observe the real kernel without replacing the selector, loader or computation.
    calls = []
    native = npu.npu_fusion_attention

    def recording(*args, **kwargs):
        calls.append((args[4], kwargs))
        return native(*args, **kwargs)

    monkeypatch.setattr(npu, "npu_fusion_attention", recording)
    return calls


def _inputs(shapes, dtype, seed=73, noncontiguous=False):
    generator = torch.Generator().manual_seed(seed)
    values = [torch.randn(shape, generator=generator).to(dtype) for shape in shapes]
    actual = [value.to("npu") for value in values]
    if noncontiguous:
        actual = [torch.stack((value, value), dim=-1).flatten(-2)[..., ::2] for value in actual]
        assert all(value.stride(-1) == 2 for value in actual)
    return [value.detach().requires_grad_() for value in actual], [value.double().requires_grad_() for value in values]


def _dense_reference(q, k, v, *, causal=False, alignment=None, mask=None, scale=0.17):
    # FP64 truth is independent of native SDPA and production mask helpers. The
    # low-precision baseline uses the gradchecked fused rounding recipe: FP32 QK/
    # softmax/dP, rounded P and dS, and delta from the rounded output. Ordinary
    # autograd through low-precision softmax matmuls rounds different intermediates.
    if q.dtype in (torch.float16, torch.bfloat16):
        return _dense_precision_reference(q, k, v, causal=causal, alignment=alignment, mask=mask, scale=scale)
    k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    v = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
    scores = (q @ k.transpose(-1, -2)) * scale
    keep = torch.ones_like(scores, dtype=torch.bool)
    if causal:
        sq, sk = q.shape[-2], k.shape[-2]
        shift = sk - sq if alignment == "lower_right" else 0
        keep &= torch.tensor([[j <= i + shift for j in range(sk)] for i in range(sq)])
    if mask is not None:
        keep &= mask
    has_key = keep.any(dim=-1, keepdim=True)
    scores = scores.masked_fill(~keep, float("-inf"))
    scores = torch.where(has_key, scores, torch.zeros_like(scores))
    probabilities = scores.softmax(dim=-1).masked_fill(~keep, 0)
    return probabilities @ v


def _packed_reference(q, k, v, q_bounds, kv_bounds, causal=False):
    outputs = []
    for qs, qe, ks, ke in zip(q_bounds[:-1], q_bounds[1:], kv_bounds[:-1], kv_bounds[1:]):
        output = _dense_reference(
            q[qs:qe].transpose(0, 1).unsqueeze(0),
            k[ks:ke].transpose(0, 1).unsqueeze(0),
            v[ks:ke].transpose(0, 1).unsqueeze(0),
            causal=causal,
        )
        outputs.append(output.squeeze(0).transpose(0, 1))
    return torch.cat(outputs)


def _two_way_reference(values, meta):
    q_ar, k_ar, v_ar, q_dm, k_dm, v_dm = values[:6]
    k_ar_for_gen = values[6] if len(values) == 7 else k_ar
    ar_outputs, dm_outputs = [], []
    ar_start = dm_start = 0
    for ar_length, dm_length in zip(meta.ar_lens, meta.dm_lens):
        ar = slice(ar_start, ar_start + ar_length)
        dm = slice(dm_start, dm_start + dm_length)
        for outputs, q, k, v, causal in (
            (ar_outputs, q_ar[ar], k_ar[ar], v_ar[ar], True),
            (dm_outputs, q_dm[dm], torch.cat((k_ar_for_gen[ar], k_dm[dm])), torch.cat((v_ar[ar], v_dm[dm])), False),
        ):
            output = _dense_reference(
                *(value.transpose(0, 1).unsqueeze(0) for value in (q, k, v)),
                causal=causal,
                scale=q.shape[-1] ** -0.5,
            )
            outputs.append(output.squeeze(0).transpose(0, 1))
        ar_start += ar_length
        dm_start += dm_length
    return torch.cat((torch.cat(ar_outputs), torch.cat(dm_outputs)))


def _check_forward_backward(actual, expected, inputs, reference_inputs, reference_fn, record_property, names=None):
    # CPU ref/truth avoid unsupported NPU float64. Preserve the tested dtype in
    # the traces so the shared judge uses its unchanged FP16/BF16 multiplier (3).
    baseline_inputs = [value.detach().to(actual.dtype).requires_grad_() for value in reference_inputs]
    baseline = reference_fn(baseline_inputs)
    generator = torch.Generator().manual_seed(91)
    gradient = torch.randn(actual.shape, generator=generator).to(actual.dtype)
    actual_grads = torch.autograd.grad(actual, inputs, gradient.to("npu"))
    reference_grads = torch.autograd.grad(expected, reference_inputs, gradient.double())
    baseline_grads = torch.autograd.grad(baseline, baseline_inputs, gradient)
    names = names or ("q", "k", "v")
    assert len(names) == len(inputs) == len(reference_grads) == len(baseline_grads)

    def trace(output, gradients):
        return {
            "out": output.detach().cpu(),
            **{f"grad/{name}": grad.detach().cpu() for name, grad in zip(names, gradients)},
        }

    report = judge(trace(actual, actual_grads), trace(baseline, baseline_grads), trace(expected, reference_grads))
    record_property(
        "numerics",
        json.dumps(
            {
                "dtype": str(actual.dtype),
                "tensors": {
                    entry.name: {
                        "baseline_rmse": entry.baseline_error,
                        "test_rmse": entry.test_error,
                        "allowed_rmse": entry.allowed_error,
                        "ratio": entry.ratio,
                        "relative_l2": entry.metrics.rel_l2,
                        "max_abs": entry.metrics.max_abs,
                        "passed": entry.passed,
                    }
                    for entry in report.entries
                },
            }
        ),
    )
    report.assert_pass()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@pytest.mark.parametrize("case", ["full", "causal", "upper_left", "lower_right", "empty_row", "strided"])
def test_npu_dense_forward_backward(native_calls, record_property, dtype, kv_heads, case):
    sq, sk = {"causal": (17, 17), "upper_left": (5, 9), "lower_right": (9, 5)}.get(case, (17, 23))
    shapes = [(2, heads, length, 128) for heads, length in ((4, sq), (kv_heads, sk), (kv_heads, sk))]
    inputs, reference_inputs = _inputs(shapes, dtype, noncontiguous=case == "strided")
    mask = None
    if case == "empty_row":
        mask = torch.ones(sq, sk, dtype=torch.bool)
        mask[0] = False
        mask[1:, -2:] = False
    causal = case in ("causal", "upper_left", "lower_right")
    alignment = case if case in ("upper_left", "lower_right") else None
    expected = _dense_reference(*reference_inputs, causal=causal, alignment=alignment, mask=mask)
    actual = ColoAttention.attention(
        *inputs,
        backend="npu",
        attention_mask=None if mask is None else mask.to("npu"),
        is_causal=causal,
        causal_alignment=alignment,
        scale=0.17,
    )
    if case == "empty_row" or case == "lower_right":
        rows = 1 if case == "empty_row" else sq - sk
        assert torch.count_nonzero(actual[:, :, :rows]) == 0
        empty_grads = torch.autograd.grad(actual[:, :, :rows].sum(), inputs, retain_graph=True)
        assert all(torch.count_nonzero(gradient) == 0 for gradient in empty_grads)
    _check_forward_backward(
        actual,
        expected,
        inputs,
        reference_inputs,
        lambda values: _dense_reference(*values, causal=causal, alignment=alignment, mask=mask),
        record_property,
    )
    assert [layout for layout, _ in native_calls] == ["BNSD"]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("tensor_offsets", [False, True])
def test_npu_packed_forward_backward_and_isolation(native_calls, record_property, dtype, causal, tensor_offsets):
    q_bounds = [0, 3, 10, 15]
    kv_bounds = q_bounds if causal else [0, 5, 9, 18]
    inputs, reference_inputs = _inputs([(15, 4, 64), (kv_bounds[-1], 2, 64), (kv_bounds[-1], 2, 64)], dtype)
    offsets = [q_bounds, kv_bounds]
    if tensor_offsets:
        offsets = [torch.tensor(bounds, dtype=torch.int32, device="npu") for bounds in offsets]

    def call(values):
        return ColoAttention.attention_varlen(*values, *offsets, 7, 9, backend="npu", is_causal=causal, scale=0.17)

    expected = _packed_reference(*reference_inputs, q_bounds, kv_bounds, causal)
    actual = call(inputs)
    isolated_grads = torch.autograd.grad(actual[:3].sum(), inputs, retain_graph=True)
    assert torch.count_nonzero(isolated_grads[0][3:]) == 0
    assert all(torch.count_nonzero(gradient[kv_bounds[1] :]) == 0 for gradient in isolated_grads[1:])
    changed = [value.detach().clone() for value in inputs]
    changed[1][: kv_bounds[1]] += 2
    changed[2][: kv_bounds[1]] -= 3
    torch.testing.assert_close(call(changed)[3:], actual[3:], rtol=0, atol=0)
    _check_forward_backward(
        actual,
        expected,
        inputs,
        reference_inputs,
        lambda values: _packed_reference(*values, q_bounds, kv_bounds, causal),
        record_property,
    )
    assert [layout for layout, _ in native_calls] == ["TND", "TND"]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_npu_legacy_padded_gqa_forward_backward(native_calls, record_property, dtype, causal):
    inputs, reference_inputs = _inputs([(2, 4, 9, 64), (2, 2, 9, 64), (2, 2, 9, 64)], dtype)
    lengths = [5, 7]
    padding = torch.tensor([[int(i < length) for i in range(9)] for length in lengths], device="npu")
    kwargs = ColoAttention.prepare_attn_kwargs((2, 1, 9, 9), dtype, inputs[0].device, padding, is_causal=causal)
    actual = ColoAttention.attention(*inputs, scale=0.17, **kwargs)

    def reference(values):
        samples = []
        for index, length in enumerate(lengths):
            sample = _dense_reference(*(value[index : index + 1, :, :length] for value in values), causal=causal)
            samples.append(torch.nn.functional.pad(sample, (0, 0, 0, 9 - length)))
        return torch.cat(samples)

    expected = reference(reference_inputs)
    _check_forward_backward(actual, expected, inputs, reference_inputs, reference, record_property)
    assert [layout for layout, _ in native_calls] == ["TND"]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("normalized_ar_keys", [False, True])
def test_npu_two_way_gqa_forward_backward(native_calls, record_property, dtype, normalized_ar_keys):
    meta = TwoWayPackedMeta([3, 2], [4, 5])
    shapes = [(length, heads, 64) for length in (5, 9) for heads in (4, 2, 2)]
    if normalized_ar_keys:
        shapes.append((5, 2, 64))
    inputs, reference_inputs = _inputs(shapes, dtype)
    options = {"k_ar_for_gen": inputs[-1]} if normalized_ar_keys else {}
    reference_options = {"k_ar_for_gen": reference_inputs[-1]} if normalized_ar_keys else {}
    actual = two_way_flat_attention(*inputs[:6], meta, backend="npu", **options)
    expected = naive_two_way_flat_attention(*reference_inputs[:6], meta, **reference_options)
    # The two-way API uses the usual default D**-0.5 scale.
    actual_flat = torch.cat(actual)
    expected_flat = torch.cat(expected)
    # Verify the baseline's per-sample decomposition against the independent
    # block-mask reference in FP64 before using its low-precision rounding model.
    torch.testing.assert_close(_two_way_reference(reference_inputs, meta), expected_flat)
    names = ("q_ar", "k_ar", "v_ar", "q_dm", "k_dm", "v_dm")
    if normalized_ar_keys:
        names += ("k_ar_for_gen",)
    _check_forward_backward(
        actual_flat,
        expected_flat,
        inputs,
        reference_inputs,
        lambda values: _two_way_reference(values, meta),
        record_property,
        names,
    )
    assert [layout for layout, _ in native_calls] == ["TND", "TND"]
    assert native_calls[0][1]["sparse_mode"] == 3
    assert native_calls[1][1]["sparse_mode"] == 0


def test_npu_auto_and_rejections_use_real_selector(native_calls):
    inputs, _ = _inputs([(1, 4, 5, 64), (1, 2, 5, 64), (1, 2, 5, 64)], torch.bfloat16)
    auto = ColoAttention.attention(*inputs, backend="auto")
    explicit = ColoAttention.attention(*inputs, backend="npu")
    torch.testing.assert_close(auto, explicit, rtol=0, atol=0)
    auto_grads = torch.autograd.grad(auto.sum(), inputs)
    explicit_grads = torch.autograd.grad(explicit.sum(), inputs)
    assert all(torch.equal(first, second) for first, second in zip(auto_grads, explicit_grads))
    with pytest.raises(NotImplementedError, match="float16 or bfloat16"):
        ColoAttention.attention(*(value.float() for value in inputs), backend="npu")
    with pytest.raises(NotImplementedError, match="boolean visibility masks"):
        ColoAttention.attention(*inputs, attention_mask=torch.zeros(5, 5, device="npu"), backend="npu")
    packed = [value.squeeze(0).transpose(0, 1) for value in inputs]
    with pytest.raises(NotImplementedError, match="equal per-sample query and key lengths"):
        ColoAttention.attention_varlen(
            *packed, [0, 2, 5], [0, 3, 5], 3, 3, backend="npu", is_causal=True, causal_alignment="lower_right"
        )
    with pytest.raises(TypeError, match="qkv_layout has been removed"):
        ColoAttention.attention(*inputs, qkv_layout="BSND")
    assert len(native_calls) == 2


def test_npu_execution_errors_propagate(npu, monkeypatch):
    inputs, _ = _inputs([(1, 2, 5, 64)] * 3, torch.bfloat16)

    def fail(*args, **kwargs):
        raise RuntimeError("deliberate NPU execution failure")

    monkeypatch.setattr(npu, "npu_fusion_attention", fail)
    with pytest.raises(RuntimeError, match="deliberate NPU execution failure"):
        ColoAttention.attention(*inputs, backend="npu")
