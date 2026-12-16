import pytest
import torch
import torch.distributed as dist

from colossalai.accelerator import get_accelerator
from colossalai.booster.plugin import TorchDDPPlugin
from colossalai.testing import rerun_if_address_is_in_use
from tests.kit.numerics.scenarios import data_parallel

ENTRY = "transformers_tiny_qwen3_for_causal_lm"


def _check_equivalence(directory, mixed_precision, bound_dtype):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3Config"):
        pytest.skip("requires Transformers with Qwen3 support")

    # prepare() draws a different, reproducibly seeded microbatch for each rank.
    # The one-rank reference accumulates both microbatches in the same step.
    report = data_parallel.check(
        ENTRY,
        TorchDDPPlugin,
        mixed_precision=mixed_precision,
        world_size=2,
        micro_batches=2,
        bound_dtype=bound_dtype,
        directory=str(directory),
    )
    report.assert_pass()


@rerun_if_address_is_in_use()
def test_tiny_qwen3_ddp_cpu_gloo_fp32_control(tmp_path):
    if get_accelerator().name != "cpu" or not dist.is_gloo_available():
        pytest.skip("CPU/Gloo FP32 control requires the CPU accelerator and Gloo")
    _check_equivalence(tmp_path, mixed_precision=None, bound_dtype=torch.float32)


@rerun_if_address_is_in_use()
def test_tiny_qwen3_ddp_accelerator_bf16(tmp_path, monkeypatch):
    accelerator = get_accelerator()
    if accelerator.name not in ("npu", "cuda") or accelerator.device_count() < 2:
        pytest.skip("BF16 data parallelism requires two NPU or CUDA devices")

    backend = accelerator.communication_backend
    if not dist.is_backend_available(backend):
        pytest.skip(f"BF16 data parallelism requires {backend.upper()}")
    if accelerator.name == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("the CUDA device does not support native BF16")
    if backend == "hccl":
        monkeypatch.setenv("HCCL_DETERMINISTIC", "true")

    _check_equivalence(tmp_path, mixed_precision="bf16", bound_dtype=torch.bfloat16)
