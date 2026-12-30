"""Opt-in native-device MoE benchmark smoke; CPU checks do not replace this gate."""

import os

import pytest

from colossalai.accelerator import get_accelerator
from colossalai.testing import rerun_if_address_is_in_use
from tests.kit.benchmark.config.model import RANDOM
from tests.kit.benchmark.config.plugins import CONFIGS
from tests.kit.benchmark.config.setup import Setup
from tests.kit.benchmark.scenarios.single import run_single

pytestmark = pytest.mark.skipif(
    os.environ.get("COLOSSAL_RUN_MOE_BENCHMARK") != "1", reason="enable COLOSSAL_RUN_MOE_BENCHMARK on allocated devices"
)


@pytest.mark.parametrize(
    "config,devices",
    [
        ("moe_zero1_bf16", 1),
        ("moe_zero2_bf16", 1),
        ("moe_zero2_bf16_offload", 1),
        ("moe_zero2_bf16", 2),
        ("moe_zero2_bf16_offload", 2),
        ("moe_tp2_zero2_bf16_offload", 2),
        ("moe_tp2_zero2_bf16_offload", 4),
    ],
)
@rerun_if_address_is_in_use()
def test_native_moe_benchmark_path(config, devices):
    accelerator = get_accelerator()
    if accelerator.name not in ("cuda", "npu") or accelerator.device_count() < devices:
        pytest.skip(f"needs {devices} allocated CUDA or NPU devices")
    setup = Setup(
        entry="qwen3_moe_tiny",
        size="tiny",
        config=config,
        seq_len=16,
        micro_batch=1,
        devices=devices,
        weights=RANDOM,
        warmup_steps=1,
        timed_steps=2,
        profile_steps=1,
    )
    measurement = run_single(setup, repeats=1)
    tp_size = CONFIGS[config].tp_size
    run = measurement["runs"][0]
    assert measurement["summary"]["time"]["tokens_per_step"] == 16 * devices // tp_size
    hashes = {}
    for rank in run["ranks"]:
        path = rank["moe_path"]
        assert path["tp_size"] == tp_size and path["dp_size"] == devices // tp_size
        assert path["ep_size"] == 1 and path["optimizer"] == "MoeHybridParallelZeroOptimizer"
        assert path["stage"] == (2 if "zero2" in config else 1)
        assert all(layer["combine"] == "hf_eager" for layer in path["layers"])
        hashes.setdefault(rank["dp_rank"], set()).add(rank["batch_sha256"])
        if accelerator.name == "npu":
            assert rank["moe_execution"]
            assert all(all(value > 0 for value in phases.values()) for phases in rank["moe_execution"].values())
    assert all(len(values) == 1 for values in hashes.values())
