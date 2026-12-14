"""Time: step time statistics, throughput, and how a step splits into forward + backward and the optimizer.

All from the median step: one slow step (a stall, a collective that waited) does not move the headline. A step's time
is that of its slowest rank, which sets the pace of all of them.
"""

import math
import statistics
from typing import Any, Dict, List, Sequence, Tuple


def percentile(values: Sequence[float], q: float) -> float:
    """The ``q``-th percentile (0-100), linearly interpolated between the closest ranks (numpy's default)."""
    if not values:
        raise ValueError("percentile of no values")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def slowest_rank_steps(record: Dict[str, Any]) -> Tuple[List[float], List[float]]:
    """Per timed step, the time of its slowest rank and that rank's time to the end of the backward."""
    steps, forward_backward = [], []
    for per_rank in zip(*(zip(r["step_s"], r["forward_backward_s"]) for r in record["ranks"])):
        step, until_backward = max(per_rank)
        steps.append(step)
        forward_backward.append(until_backward)
    return steps, forward_backward


def data_parallel_replicas(ranks: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group the TP ranks that train one logical batch, validating the recorded topology.

    Older records have no TP metadata and describe one independent batch per rank. New records must carry all
    three coordinates on every rank; partial or inconsistent metadata must not turn into plausible throughput.
    """
    if not ranks:
        raise ValueError("parallel records need at least one rank")
    fields = ("tp_size", "tp_rank", "dp_rank")
    if not any(any(name in rank for name in fields) for rank in ranks):
        return [[rank] for rank in ranks]
    if not all(all(name in rank and type(rank[name]) is int for name in fields) for rank in ranks):
        raise ValueError("parallel records require integer tp_size, tp_rank and dp_rank on every rank")
    size = ranks[0]["tp_size"]
    if size < 1 or size > len(ranks) or any(rank["tp_size"] != size for rank in ranks):
        raise ValueError("parallel records disagree about a valid TP size")
    groups = {}
    for rank in ranks:
        dp_rank, tp_rank = rank["dp_rank"], rank["tp_rank"]
        if dp_rank < 0 or not 0 <= tp_rank < size:
            raise ValueError("parallel rank coordinates are out of range")
        group = groups.setdefault(dp_rank, {})
        if tp_rank in group:
            raise ValueError("parallel records repeat a TP coordinate in a DP replica")
        group[tp_rank] = rank
    if set(groups) != set(range(len(groups))) or any(set(group) != set(range(size)) for group in groups.values()):
        raise ValueError("parallel records need complete TP groups and contiguous DP coordinates")
    replicas = [[groups[dp][tp] for tp in range(size)] for dp in range(len(groups))]
    for replica in replicas:
        if any((rank["tokens"], rank["samples"]) != (replica[0]["tokens"], replica[0]["samples"]) for rank in replica):
            raise ValueError("TP ranks must report the same token and sample counts for their shared batch")
    return replicas


def time_metrics(record: Dict[str, Any]) -> Dict[str, Any]:
    """Step time, throughput and the step's split of one completed run (``runner.measure`` record)."""
    replicas = data_parallel_replicas(record["ranks"])
    steps, forward_backward = slowest_rank_steps(record)
    median = statistics.median(steps)
    tokens = sum(replica[0]["tokens"] for replica in replicas)
    samples = sum(replica[0]["samples"] for replica in replicas)
    devices = len(record["ranks"])
    forward_backward_median = statistics.median(forward_backward)
    return {
        "step_time_s": {"median": median, "p10": percentile(steps, 10), "p90": percentile(steps, 90)},
        "tokens_per_step": tokens,
        "tokens_per_s": tokens / median,
        "tokens_per_s_per_device": tokens / median / devices,
        "samples_per_s": samples / median,
        "tensor_parallel_size": len(replicas[0]),
        "data_parallel_size": len(replicas),
        # shares of the median step; the optimizer's is the rest
        "forward_backward_s": forward_backward_median,
        "forward_backward_share": forward_backward_median / median,
        "optimizer_share": 1 - forward_backward_median / median,
    }


def loss_finite(record: Dict[str, Any]) -> bool:
    return all(math.isfinite(loss) for r in record["ranks"] for loss in r["losses"])
