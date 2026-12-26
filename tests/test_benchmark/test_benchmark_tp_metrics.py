"""Logical training throughput and executed FLOPs with replicated TP inputs."""

import copy

import pytest

from tests.kit.benchmark.metrics import compute
from tests.kit.benchmark.metrics.time import time_metrics


def _rank(dp_rank, tp_rank, *, tokens=32, samples=2, per_token=50.0):
    return {
        "tp_size": 2,
        "tp_rank": tp_rank,
        "dp_rank": dp_rank,
        "tokens": tokens,
        "samples": samples,
        "step_s": [1.0, 1.0],
        "forward_backward_s": [0.8, 0.8],
        "device_count": {"per_token": per_token, "unseen_masks": 0},
    }


def _tp2_dp2():
    return [_rank(0, 0), _rank(0, 1), _rank(1, 0), _rank(1, 1)]


def test_tp_ranks_share_tokens_but_all_devices_set_the_step_time():
    ranks = _tp2_dp2()
    # The slowest rank is not a TP representative; it must still set the pace.
    ranks[3].update(step_s=[2.0, 2.0], forward_backward_s=[1.5, 1.5])
    result = time_metrics({"ranks": ranks})
    assert result["step_time_s"]["median"] == 2.0
    assert result["forward_backward_s"] == 1.5
    assert result["tokens_per_step"] == 64
    assert result["tokens_per_s"] == 32
    assert result["tokens_per_s_per_device"] == 8
    assert result["samples_per_s"] == 2
    assert result["tensor_parallel_size"] == 2
    assert result["data_parallel_size"] == 2


def test_legacy_dp_records_keep_counting_each_rank_once():
    ranks = _tp2_dp2()[:2]
    for rank in ranks:
        for name in ("tp_size", "tp_rank", "dp_rank"):
            del rank[name]
    result = time_metrics({"ranks": ranks})
    assert result["tokens_per_step"] == 64
    assert result["tokens_per_s_per_device"] == 32


def test_explicit_tp1_records_keep_the_dp_protocol():
    ranks = [_rank(0, 0), _rank(1, 0)]
    for rank in ranks:
        rank["tp_size"] = 1
    result = time_metrics({"ranks": ranks})
    assert result["tokens_per_step"] == 64
    assert result["tensor_parallel_size"] == 1
    assert result["data_parallel_size"] == 2


@pytest.mark.parametrize(
    "change",
    [
        lambda ranks: ranks[0].pop("tp_rank"),
        lambda ranks: ranks[0].update(tp_size=1),
        lambda ranks: ranks[1].update(tp_rank=0),
        lambda ranks: ranks.pop(),
        lambda ranks: ranks[1].update(tokens=31),
        lambda ranks: ranks[1].update(samples=1),
        lambda ranks: [rank.update(dp_rank=2) for rank in ranks[2:]],
        lambda ranks: ranks[0].update(tp_rank=True),
    ],
    ids=["partial", "mixed-size", "duplicate", "missing", "tokens", "samples", "dp-gap", "boolean-rank"],
)
def test_inconsistent_tp_records_are_rejected_instead_of_reporting_plausible_throughput(change):
    ranks = _tp2_dp2()
    change(ranks)
    with pytest.raises(ValueError, match="parallel|TP"):
        time_metrics({"ranks": ranks})


def test_device_flops_sum_tp_shards_and_average_independent_dp_work():
    ranks = _tp2_dp2()
    # Each TP pair performs 100 FLOPs per logical token, split differently.
    for rank, flops in zip(ranks, [40, 60, 30, 70]):
        rank["device_count"]["per_token"] = flops
    ranks[2]["device_count"]["unseen_masks"] = 3
    original = copy.deepcopy(ranks)
    result = compute.aggregate_device_count(ranks)
    assert result == {"per_token": 100, "unseen_masks": 3}
    assert ranks == original


def test_device_flops_weight_dp_batches_by_their_logical_token_counts():
    ranks = [_rank(0, 0, tokens=32, per_token=40), _rank(1, 0, tokens=16, per_token=100)]
    for rank in ranks:
        rank["tp_size"] = 1
    assert compute.aggregate_device_count(ranks)["per_token"] == 60


def test_legacy_device_counts_remain_supported():
    ranks = _tp2_dp2()[:2]
    for rank in ranks:
        for name in ("tp_size", "tp_rank", "dp_rank"):
            del rank[name]
    assert compute.aggregate_device_count(ranks)["per_token"] == 50


def test_missing_device_count_fails_with_a_diagnostic():
    ranks = _tp2_dp2()
    ranks[2]["device_count"] = None
    with pytest.raises(ValueError, match="device.*count|FLOPs"):
        compute.aggregate_device_count(ranks)
