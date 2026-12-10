import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from colossalai.accelerator import get_accelerator
from tests.kit.numerics import NumericsSpec
from tests.kit.numerics.acceptance import format_report, run_acceptance
from tests.kit.numerics.capture import training
from tests.kit.numerics.scenarios.resume import unsharded_optimizer_reloads


def _attribute(spec):
    # all the tool reads from an entry's ModelAttribute; importing tests.kit.model_zoo would need timm, torchvision and
    # torchaudio, which the CPU CI job does not install
    return SimpleNamespace(numerics=spec)


class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 128)
        self.fc2 = nn.Linear(128, 32)

    def forward(self, x):
        return {"y": self.fc2(torch.relu(self.fc1(x)))}


def _data():
    return {"x": torch.randn(16, 64)}


def _identity(output):
    return output


# module-level parts only: the entry is sent to spawned processes
ENTRY = (TinyMLP, _data, _identity, None, _attribute(NumericsSpec()))


def test_acceptance_report():
    report = run_acceptance(
        ENTRY, configs=["ddp_fp32", "ddp_bf16", "zero2_fp32"], checks=["blank_control", "independent_impl", "resume"]
    )
    status = {(r["check"], r["config"]): r["status"] for r in report["results"]}
    assert status.pop(("blank_control", None)) == "passed"
    assert status.pop(("independent_impl", "ddp_fp32")) == "passed"
    # on CPU the optimizer is saved unsharded, which an older torch cannot load back: resume does not run there
    no_resume = get_accelerator().name == "cpu" and not unsharded_optimizer_reloads()
    assert status.pop(("resume", "ddp_fp32")) == ("not_run" if no_resume else "passed")
    # BF16 autocast is implemented by the CUDA/NPU accelerator; CPUAccelerator has no BF16 autocast.
    on_device = "passed" if get_accelerator().name != "cpu" else "not_run"
    assert status.pop(("independent_impl", "ddp_bf16")) == on_device
    assert status.pop(("resume", "ddp_bf16")) == on_device
    # fp32, not bf16: LowLevelZero's bf16 resume is not yet bit-exact, which this report is right to flag
    assert status == {("independent_impl", "zero2_fp32"): on_device, ("resume", "zero2_fp32"): on_device}

    statuses = [r["status"] for r in report["results"]]
    assert report["summary"] == {s: statuses.count(s) for s in report["summary"]} and report["repository"]["commit"]
    passed = next(r for r in report["results"] if r["check"] == "independent_impl" and r["config"] == "ddp_fp32")
    assert passed["l2_item"] == "① ⑤" and passed["failures"] == [] and passed["tensors"] > 0
    json.loads(json.dumps(report))
    assert "unsupported" in format_report(report)


# This file is on the CPU gate, where torch is built without torch_npu and ``torch.device("npu")`` does not
# parse: that name exists only once torch_npu has registered Ascend into the PrivateUse1 slot. ``privateuseone``
# is that slot, so it names an out-of-tree accelerator on any build, and the probe is keyed on the device type.
NO_FLOAT64_MATMUL = torch.device("privateuseone:0")


@pytest.fixture
def probe_cache():
    """The float64-matmul probe memoises per device type; keep one test's answer out of the next."""
    saved = dict(training._FP64_MATMUL)
    yield training._FP64_MATMUL
    training._FP64_MATMUL.clear()
    training._FP64_MATMUL.update(saved)


def test_a_float64_truth_falls_back_to_the_cpu_where_the_accelerator_has_no_float64_matmul(probe_cache):
    # Ascend 910B2 holds float64 tensors but its Cube unit has no float64 matmul.
    probe_cache[NO_FLOAT64_MATMUL.type] = False
    assert training.reference_device(torch.float64, NO_FLOAT64_MATMUL).type == "cpu"


def test_a_float64_truth_stays_on_an_accelerator_that_has_float64_matmul(probe_cache):
    probe_cache["cuda"] = True
    assert training.reference_device(torch.float64, torch.device("cuda:0")) == torch.device("cuda:0")


def test_the_tested_precision_stays_on_the_accelerator_that_has_no_float64_matmul(probe_cache):
    # Load-bearing: only the truth may move. If the ref arm moved too, it would no longer run the recipe under
    # test on the device under test, and independent_impl would be comparing against a different machine.
    probe_cache[NO_FLOAT64_MATMUL.type] = False
    for dtype in (torch.bfloat16, torch.float32, torch.float16, None):
        assert training.reference_device(dtype, NO_FLOAT64_MATMUL) == NO_FLOAT64_MATMUL


def test_the_float64_probe_answers_for_the_cpu(probe_cache):
    probe_cache.pop("cpu", None)
    assert training._supports_float64_matmul(torch.device("cpu")) is True
