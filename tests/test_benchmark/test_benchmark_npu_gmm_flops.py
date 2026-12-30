"""Shape counting for the N2 GMM contract; custom test operators run real CPU matmuls."""

from types import SimpleNamespace

import pytest
import torch

from tests.kit.benchmark.runner import counting


@pytest.mark.parametrize(
    "left,right,group_type,split_item,output,expected",
    [
        ((7, 5), (3, 5, 11), 0, 2, (7, 11), 770),
        ((7, 11), (3, 11, 5), 0, 2, (7, 5), 770),
        ((11, 7), (7, 5), 2, 3, (3, 11, 5), 770),
        ((0, 5), (3, 5, 11), 0, 2, (0, 11), 0),
    ],
)
def test_npu_grouped_mm_counts_routed_rows_not_all_experts(left, right, group_type, split_item, output, expected):
    assert (
        counting.npu_grouped_mm_flops(
            [left],
            [right],
            group_list=(3,),
            group_type=group_type,
            group_list_type=1,
            split_item=split_item,
            out_shape=[output],
        )
        == expected
    )


@pytest.mark.parametrize(
    "left,right,group_type,split_item",
    [
        ([(7, 5), (7, 5)], [(3, 5, 11)], 0, 2),
        ([(7, 5)], [(3, 6, 11)], 0, 2),
        ([(7, 5)], [(3, 5, 11)], 1, 2),
        ([(7, 5)], [(3, 5, 11)], 0, 3),
    ],
)
def test_npu_grouped_mm_rejects_unverified_layouts(left, right, group_type, split_item):
    with pytest.raises(ValueError, match="NPU|grouped|GMM"):
        counting.npu_grouped_mm_flops(
            left,
            right,
            group_list=(3,),
            group_type=group_type,
            group_list_type=1,
            split_item=split_item,
        )


_LIBRARY = torch.library.Library("benchmark_npu_gmm_test", "DEF")
_LIBRARY.define(
    "grouped_mm(Tensor[] x, Tensor[] weight, *, Tensor group_list, int group_type, "
    "int group_list_type, int split_item) -> Tensor[]"
)


def _cpu_grouped_mm(x, weight, *, group_list, group_type, group_list_type, split_item):
    counts = group_list.tolist()
    if group_type == 0:
        return [torch.cat([rows @ matrix for rows, matrix in zip(x[0].split(counts), weight[0])])]
    return [torch.stack([a @ b for a, b in zip(x[0].split(counts, dim=1), weight[0].split(counts))])]


_LIBRARY.impl("grouped_mm", _cpu_grouped_mm, "CPU")


@pytest.mark.parametrize(
    "left_shape,right_shape,group_type,split_item,output_shape",
    [
        ((7, 5), (3, 5, 11), 0, 2, (7, 11)),
        ((7, 11), (3, 11, 5), 0, 2, (7, 5)),
        ((11, 7), (7, 5), 2, 3, (3, 11, 5)),
    ],
)
def test_loaded_npu_operator_is_discovered_lazily_and_counted(
    monkeypatch, left_shape, right_shape, group_type, split_item, output_shape
):
    # The same list schema exercises FlopCounterMode's real recursive shape wrapper.
    # This is a CPU test operator, not execution evidence for Ascend kernels.
    op = torch.ops.benchmark_npu_gmm_test.grouped_mm
    monkeypatch.setattr(torch.ops, "npu", SimpleNamespace(npu_grouped_matmul=op))
    x, weight = torch.randn(left_shape), torch.randn(right_shape)
    counts = torch.tensor([2, 0, 5])

    def run():
        result = op([x], [weight], group_list=counts, group_type=group_type, group_list_type=1, split_item=split_item)[
            0
        ]
        assert result.shape == output_shape

    flops, unseen = counting.count_on_device(run, {})
    assert flops == 770 and unseen == 0


def test_absent_npu_operator_keeps_cpu_counting_usable(monkeypatch):
    monkeypatch.setattr(torch.ops, "npu", SimpleNamespace())
    x, weight = torch.randn(7, 5), torch.randn(5, 11)
    assert counting.count_on_device(lambda: x @ weight, {}) == (770, 0)


def test_lazy_discovery_keeps_transformers_fallback_alongside_native_formulas(monkeypatch):
    fallback = torch.ops.benchmark_npu_gmm_test.grouped_mm
    monkeypatch.setattr(torch.ops, "transformers", SimpleNamespace(grouped_mm_fallback=fallback))
    monkeypatch.setattr(torch.ops, "npu", SimpleNamespace(npu_grouped_matmul=torch.ops.aten.neg))
    formulas = counting.builtin_flop_formulas()
    assert formulas[fallback] is counting.grouped_mm_flops
    assert formulas[torch.ops.aten.neg] is counting.npu_grouped_mm_flops
