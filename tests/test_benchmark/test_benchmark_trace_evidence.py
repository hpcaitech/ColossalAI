"""Keep optional raw profiler evidence and expose post-timing profiling in the CLI."""

import json
from pathlib import Path

import pytest

from tests.kit.benchmark import run
from tests.kit.benchmark.runner import timeline
from tests.test_benchmark.test_benchmark_core import TINY


class Profiler:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def export_chrome_trace(self, path):
        Path(path).write_text(
            json.dumps(
                {
                    "traceEvents": [
                        dict(cat="gpu_user_annotation", name="benchmark/step0", ts=0, dur=10),
                        dict(cat="kernel", name="expert_gmm", ts=1, dur=8),
                    ]
                }
            )
        )


def test_profile_retains_unique_raw_evidence_when_requested(monkeypatch, tmp_path):
    monkeypatch.setenv("COLOSSAL_BENCHMARK_TRACE_DIR", str(tmp_path))
    monkeypatch.setattr(timeline.torch.profiler, "profile", lambda **kwargs: Profiler())
    first = timeline.profile("cuda", lambda: None)
    second = timeline.profile("cuda", lambda: None)
    assert first["compute"] == [(1, 9)]
    assert first["trace_file"] != second["trace_file"]
    assert Path(first["trace_file"]).is_file() and Path(second["trace_file"]).is_file()
    assert Path(first["trace_file"]).is_relative_to(tmp_path)


def test_profile_cleans_temporary_trace_by_default(monkeypatch):
    monkeypatch.delenv("COLOSSAL_BENCHMARK_TRACE_DIR", raising=False)
    exported = []

    class TemporaryProfiler(Profiler):
        def export_chrome_trace(self, path):
            super().export_chrome_trace(path)
            exported.append(Path(path))

    monkeypatch.setattr(timeline.torch.profiler, "profile", lambda **kwargs: TemporaryProfiler())
    spans = timeline.profile("cuda", lambda: None)
    assert spans["compute"] == [(1, 9)]
    assert "trace_file" not in spans
    assert len(exported) == 1 and not exported[0].exists()


def test_cli_passes_profile_steps_outside_the_timed_protocol(monkeypatch):
    monkeypatch.setattr(run, "spec_of", lambda entry: TINY)
    captured = []

    def capture(setup, **kwargs):
        captured.append(setup)
        raise RuntimeError("captured")

    monkeypatch.setattr(run, "run_single", capture)
    with pytest.raises(RuntimeError, match="captured"):
        run.main(
            [
                "--entry",
                "tiny",
                "--size",
                "tiny",
                "--weights",
                "random",
                "--config",
                "ddp_fp32",
                "--profile-steps",
                "2",
                "--timed-steps",
                "3",
            ]
        )
    assert captured[0].profile_steps == 2 and captured[0].timed_steps == 3


def test_cli_initializes_tp_scaling_with_a_valid_physical_device_count(monkeypatch):
    monkeypatch.setattr(run, "spec_of", lambda entry: TINY)
    captured = []

    def capture(setup, counts, **kwargs):
        captured.append((setup, counts))
        raise RuntimeError("captured")

    monkeypatch.setattr(run, "run_scaling", capture)
    with pytest.raises(RuntimeError, match="captured"):
        run.main(
            [
                "--entry",
                "tiny",
                "--size",
                "tiny",
                "--weights",
                "random",
                "--config",
                "moe_tp2_zero2_bf16_offload",
                "--scaling",
                "8,2,4,2",
            ]
        )
    setup, counts = captured[0]
    assert setup.devices == 2 and counts == [2, 4, 8]


@pytest.mark.parametrize("counts", ["2,3", "0,2", "2,invalid"])
def test_cli_rejects_invalid_scaling_topology_before_any_measurement(monkeypatch, counts):
    monkeypatch.setattr(run, "spec_of", lambda entry: TINY)
    started = []
    monkeypatch.setattr(run, "run_scaling", lambda *args, **kwargs: started.append(True))
    with pytest.raises(SystemExit) as error:
        run.main(
            [
                "--entry",
                "tiny",
                "--size",
                "tiny",
                "--weights",
                "random",
                "--config",
                "moe_tp2_zero2_bf16_offload",
                "--scaling",
                counts,
            ]
        )
    assert error.value.code == 2 and not started
