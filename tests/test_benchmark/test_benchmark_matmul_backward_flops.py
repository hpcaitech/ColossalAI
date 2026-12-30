"""Count native matrix matmul backward without replacing an upstream formula."""

import pytest
import torch

from tests.kit.benchmark.runner import counting


@pytest.mark.parametrize(
    "mask,expected", [((True, True), 1540), ((True, False), 770), ((False, True), 770), ((False, False), 0)]
)
def test_matmul_backward_counts_only_requested_gradients(mask, expected):
    assert counting.matmul_backward_flops((7, 11), (7, 5), (5, 11), mask) == expected


@pytest.mark.parametrize(
    "grad,left,right,expected",
    [((2, 7, 11), (2, 7, 5), (5, 11), 3080), ((3, 7, 11), (1, 7, 5), (3, 5, 11), 4620)],
)
def test_matmul_backward_counts_batched_and_broadcast_linear_inputs(grad, left, right, expected):
    assert counting.matmul_backward_flops(grad, left, right, (True, True)) == expected


@pytest.mark.parametrize(
    "grad,left,right,mask",
    [
        ((7, 12), (7, 5), (5, 11), (True, True)),
        ((7, 11), (7, 6), (5, 11), (True, True)),
        ((11,), (5,), (5, 11), (True, True)),
        ((2, 7, 11), (2, 7, 5), (3, 5, 11), (True, True)),
        ((7, 11), (7, 5), (5, 11), (True,)),
        ((7, 11), (7, 5), (5, 11), (1, 1)),
    ],
)
def test_matmul_backward_rejects_unverified_shapes_or_masks(grad, left, right, mask):
    with pytest.raises(ValueError, match="matmul backward"):
        counting.matmul_backward_flops(grad, left, right, mask)


def test_matmul_backward_rejects_requested_gradient_output_with_wrong_shape():
    with pytest.raises(ValueError, match="matmul backward"):
        counting.matmul_backward_flops((7, 11), (7, 5), (5, 11), (True, True), out_shape=[(7, 5), (5, 12)])


def test_matmul_backward_mapping_is_added_only_when_upstream_has_none(monkeypatch):
    op = torch.ops.aten.matmul_backward
    monkeypatch.delitem(counting.flop_registry, op, raising=False)
    assert counting.builtin_flop_formulas()[op] is counting.matmul_backward_flops
    upstream = lambda *args, **kwargs: 123
    monkeypatch.setitem(counting.flop_registry, op, upstream)
    assert op not in counting.builtin_flop_formulas()


_LIBRARY = torch.library.Library("benchmark_matmul_backward_test", "DEF")
_LIBRARY.define("backward(Tensor grad, Tensor left, Tensor right, bool[2] mask) -> (Tensor?, Tensor?)")


def _cpu_backward(grad, left, right, mask):
    return grad @ right.T if mask[0] else None, left.T @ grad if mask[1] else None


_LIBRARY.impl("backward", _cpu_backward, "CPU")


@pytest.mark.parametrize(
    "mask,expected", [((True, True), 1540), ((True, False), 770), ((False, True), 770), ((False, False), 0)]
)
def test_opaque_backward_operator_uses_real_mask_and_shape_protocol(monkeypatch, mask, expected):
    # A CPU test op reproduces the native op boundary; this is not Ascend execution evidence.
    op = torch.ops.benchmark_matmul_backward_test.backward
    monkeypatch.setattr(torch.ops.aten, "matmul_backward", op)
    grad, left, right = torch.randn(7, 11), torch.randn(7, 5), torch.randn(5, 11)

    def run():
        dx, dw = op(grad, left, right, mask)
        assert (dx is not None) == mask[0] and (dw is not None) == mask[1]

    assert counting.count_on_device(run, {}) == (expected, 0)


def test_existing_cpu_linear_autograd_count_is_unchanged():
    x, weight = torch.randn(7, 5, requires_grad=True), torch.randn(11, 5, requires_grad=True)
    assert counting.count_on_device(lambda: torch.nn.functional.linear(x, weight).sum().backward(), {}) == (2310, 0)
