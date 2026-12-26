"""The readable report must identify which MoE and parallel path was measured."""

from tests.kit.benchmark.metrics.summary import summarize
from tests.kit.benchmark.scenarios.report import build_report, render_markdown
from tests.test_benchmark.test_benchmark_core import FLOPS, PEAK, SETUP, record


def test_report_identifies_moe_path_and_logical_parallelism():
    setup = dict(SETUP, config="moe_tp2_zero2_bf16_offload", devices=4)
    run = record([1.0], setup=setup, ranks=4)
    path = dict(
        plugin="MoeHybridParallelPlugin",
        optimizer="MoeHybridParallelZeroOptimizer",
        stage=2,
        tp_size=2,
        dp_size=2,
        ep_size=1,
        cpu_offload=True,
        layers=[dict(backend="npu", experts="NPUExperts", dispatcher="NPUAllToAllDispatcher", combine="hf_eager")],
    )
    for index, rank in enumerate(run["ranks"]):
        rank.update(tp_size=2, tp_rank=index % 2, dp_rank=index // 2, moe_path=path)
    flops = dict(FLOPS, analytic=1e9, counted=1e9, counted_implementation="default")
    peak = dict(PEAK, nominal_source="vendor", measured_source="matmuls")
    measurement = dict(setup=setup, flops=flops, peak=peak, summary=summarize([run], flops, peak), runs=[run])
    markdown = render_markdown(build_report(measurement, {"commit": "abc"}, ["cmd"]))
    assert "TP=2 / DP=2 / EP=1" in markdown
    assert "micro-batch per DP replica" in markdown
    assert "MoeHybridParallelPlugin" in markdown and "MoeHybridParallelZeroOptimizer" in markdown
    assert "NPUExperts" in markdown and "hf_eager" in markdown
    assert "host dispatch" in markdown
