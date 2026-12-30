"""Failure evidence survives all benchmark phases and the multiprocessing boundary."""

import importlib
import traceback
from contextlib import nullcontext
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from torch.multiprocessing import spawn as torch_spawn
from torch.multiprocessing.spawn import ProcessRaisedException

from tests.kit.benchmark.config.setup import Setup

runner = importlib.import_module("tests.kit.benchmark.runner.measure")
PHASES = ("training", "profiling", "flops_counting")


class _LegacyOOM(RuntimeError):
    # Exercise the Python 3.10 path even when the test interpreter supports notes.
    add_note = None


def _raise_oom(error_type=RuntimeError):
    try:
        raise ValueError("allocator cause retained")
    except ValueError as cause:
        raise error_type("CUDA out of memory. phase probe allocation") from cause


class _BackwardOOM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.clone()

    @staticmethod
    def backward(ctx, gradient):
        _raise_oom()


class _Model(torch.nn.Module):
    def __init__(self, fail_at):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.calls = 0
        self.fail_at = fail_at

    def forward(self):
        self.calls += 1
        value = self.weight.square()
        return _BackwardOOM.apply(value) if self.calls == self.fail_at else value


def _setup():
    return Setup(
        entry="phase-probe",
        size="tiny",
        config="ddp_fp32",
        seq_len=1,
        micro_batch=1,
        weights="random",
        warmup_steps=1,
        timed_steps=2,
        profile_steps=2,
    )


@pytest.fixture
def train_cpu(monkeypatch):
    """Keep the real training/autograd path, with deterministic time and optional-phase runners."""
    accelerator = SimpleNamespace(name="cpu", get_current_device=lambda: torch.device("cpu"))
    config = SimpleNamespace(plugin_fn=None, wrap_fn=lambda model, device: model.to(device), moe=False, tp_size=1)
    monkeypatch.setattr(runner, "get_accelerator", lambda: accelerator)
    monkeypatch.setattr(runner.dist, "get_rank", lambda: 0)
    monkeypatch.setitem(runner.CONFIGS, "ddp_fp32", config)
    monkeypatch.setattr(runner, "parallel_coordinates", lambda *args: (1, 0, 0))
    monkeypatch.setattr(runner, "build_optimizer", lambda name, parameters, lr: torch.optim.SGD(parameters, lr=lr))
    monkeypatch.setattr(runner, "_host_rss_peak", lambda: 1234)

    def profile(device, steps):
        steps()
        return [{"profile": "retained"}]

    def count(step, formulas):
        step()
        return 40, ["unseen-mask"]

    monkeypatch.setattr(runner.timeline, "profile", profile)
    monkeypatch.setattr(runner, "count_on_device", count)

    def run(fail_at=None, annotate=True, fail_build=False):
        model = _Model(fail_at)

        def build(*args, **kwargs):
            if fail_build:
                _raise_oom()
            return model

        spec = SimpleNamespace(
            build=build,
            batch_fn=lambda *args: {},
            tokens_fn=lambda batch: 1,
            loss_fn=lambda model, batch: model(),
            count_on_device=True,
            flop_formulas=None,
        )
        clock = iter(range(100))
        monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
        train = runner._train if annotate else runner._train.__wrapped__
        if annotate:
            record = train(spec, _setup())
        else:
            with monkeypatch.context() as baseline:
                baseline.setattr(runner, "_failure_phase", lambda phase: nullcontext())
                record = train(spec, _setup())
        return record, model.calls

    return run


@pytest.mark.parametrize("phase,fail_at", list(zip(PHASES, (1, 4, 6))))
def test_training_profile_and_count_backward_failures_keep_their_phase(train_cpu, phase, fail_at):
    with pytest.raises(RuntimeError) as caught:
        train_cpu(fail_at=fail_at)
    formatted = "".join(traceback.format_exception(type(caught.value), caught.value, caught.value.__traceback__))
    assert "allocator cause retained" in formatted
    assert "CUDA out of memory. phase probe allocation" in formatted
    assert "in backward" in formatted
    assert runner._FAILURE_PHASE.findall(formatted) == [phase]


def test_model_construction_failure_is_setup_not_training(train_cpu):
    with pytest.raises(RuntimeError) as caught:
        train_cpu(fail_build=True)
    formatted = "".join(traceback.format_exception(type(caught.value), caught.value, caught.value.__traceback__))
    assert "allocator cause retained" in formatted
    assert "CUDA out of memory. phase probe allocation" in formatted
    assert "in build" in formatted
    assert runner._FAILURE_PHASE.findall(formatted) == ["setup"]


@pytest.mark.parametrize("error_type", (RuntimeError, _LegacyOOM))
def test_phase_context_keeps_original_exception_and_cause(error_type):
    original = error_type("CUDA out of memory. original object")
    cause = ValueError("original cause")
    with pytest.raises(RuntimeError) as caught:
        with runner._failure_phase("training"):
            with runner._failure_phase("flops_counting"):
                raise original from cause
    if callable(getattr(original, "add_note", None)):
        assert caught.value is original
        assert caught.value.__cause__ is cause
    else:
        assert caught.value.__cause__ is original
        assert original.__cause__ is cause
    formatted = "".join(traceback.format_exception(type(caught.value), caught.value, caught.value.__traceback__))
    assert "original cause" in formatted
    assert "original object" in formatted
    assert runner._FAILURE_PHASE.findall(formatted) == ["flops_counting"]


def test_successful_phases_leave_training_record_and_step_count_unchanged(train_cpu):
    expected, expected_calls = train_cpu(annotate=False)
    actual, actual_calls = train_cpu()
    assert actual == expected
    assert actual_calls == expected_calls == 6
    assert actual["step_s"] == [2, 2]
    assert actual["forward_backward_s"] == [1, 1]
    assert len(actual["losses"]) == 3
    assert actual["device_count"] == {"per_token": 40, "unseen_masks": ["unseen-mask"]}


def _spawn_failure(rank, phase, oom):
    with runner._failure_phase("setup"):
        with runner._failure_phase(phase):
            if not oom:
                raise ValueError("not a memory problem")
            value = torch.ones((), requires_grad=True)
            _BackwardOOM.apply(value).backward()


@pytest.mark.parametrize("phase", PHASES)
def test_measure_keeps_real_spawned_oom_traceback_and_legacy_status(monkeypatch, phase):
    def spawn(worker, devices, **kwargs):
        torch_spawn(_spawn_failure, args=(phase, True), nprocs=1, join=True)

    monkeypatch.setattr(runner, "spawn", spawn)
    setup = _setup()
    record = runner.measure(setup)
    assert record["status"] == runner.DEVICE_OUT_OF_MEMORY
    assert record["reason"] == "out of device memory"
    assert record["setup"] == asdict(setup)
    assert record["failure_phase"] == phase
    assert "allocator cause retained" in record["error"]
    assert "CUDA out of memory. phase probe allocation" in record["error"]
    assert "in backward" in record["error"]
    assert "Traceback (most recent call last)" in record["error"]
    with pytest.raises(runner.NotCompleted) as caught:
        runner.require_completed([record])
    assert caught.value.record is record
    assert f"phase: {phase}" in str(caught.value)
    assert record["error"] in str(caught.value)


def test_measure_still_raises_spawned_non_oom_errors(monkeypatch):
    def spawn(worker, devices, **kwargs):
        torch_spawn(_spawn_failure, args=("profiling", False), nprocs=1, join=True)

    monkeypatch.setattr(runner, "spawn", spawn)
    with pytest.raises(ProcessRaisedException, match="not a memory problem") as caught:
        runner.measure(_setup())
    assert runner._FAILURE_PHASE.findall(str(caught.value)) == ["profiling"]


def test_measure_preserves_oom_evidence_without_a_phase(monkeypatch):
    original = ProcessRaisedException("original worker traceback\nRuntimeError: NPU out of memory", 0, 123)

    def spawn(worker, devices, **kwargs):
        raise original

    monkeypatch.setattr(runner, "spawn", spawn)
    record = runner.measure(_setup())
    assert record["status"] == runner.DEVICE_OUT_OF_MEMORY
    assert record["reason"] == "out of device memory"
    assert record["failure_phase"] is None
    assert record["error"] == str(original)


def test_not_completed_accepts_legacy_records_and_completed_records():
    record = {"status": runner.DEVICE_OUT_OF_MEMORY, "reason": "out of device memory", "setup": {"entry": "old"}}
    with pytest.raises(runner.NotCompleted) as caught:
        runner.require_completed([record])
    assert str(caught.value) == "{'entry': 'old'} did not complete: out of device memory"
    assert caught.value.record is record
    assert runner.require_completed([{"status": runner.COMPLETED}]) is None
