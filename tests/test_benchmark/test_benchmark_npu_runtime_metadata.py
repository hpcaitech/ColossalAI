"""NPU physical-device mapping and profiler outputs, without running a device."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.kit.benchmark.runner import environment, timeline
from tests.test_benchmark.test_benchmark_npu_timeline import one_step


def test_acl_mapping_resolves_container_user_device_to_host_physical_board(monkeypatch):
    calls = []

    def logical(index):
        calls.append(("logical", index))
        return 0, 0

    def physical(index):
        calls.append(("physical", index))
        return 2, 0

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    monkeypatch.setitem(
        sys.modules,
        "acl",
        SimpleNamespace(
            rt=SimpleNamespace(
                get_logic_dev_id_by_user_dev_id=logical,
                get_phy_dev_id_by_logic_dev_id=physical,
            )
        ),
    )
    assert environment._physical_board(0) == 2
    assert calls == [("logical", 0), ("physical", 0)]


@pytest.mark.parametrize("logical_status,physical_status", [(1, 0), (0, 1)])
def test_acl_error_status_uses_legacy_visible_device_mapping(monkeypatch, logical_status, physical_status):
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2,5")
    monkeypatch.setitem(
        sys.modules,
        "acl",
        SimpleNamespace(
            rt=SimpleNamespace(
                get_logic_dev_id_by_user_dev_id=lambda index: (index, logical_status),
                get_phy_dev_id_by_logic_dev_id=lambda index: (7, physical_status),
            )
        ),
    )
    assert environment._physical_board(1) == 5


@pytest.mark.parametrize("acl_module", [None, SimpleNamespace(rt=SimpleNamespace())])
def test_old_or_absent_acl_preserves_legacy_mapping(monkeypatch, acl_module):
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3,6")
    monkeypatch.setitem(sys.modules, "acl", acl_module)
    assert environment._physical_board(1) == 6
    assert environment._physical_board(2) == 2


class FakeNPUProfiler:
    """Model torch_npu's default cwd output and explicit handler directory boundary."""

    ProfilerActivity = SimpleNamespace(CPU="cpu", NPU="npu")

    def __init__(self):
        self.handlers = []
        self.raw_directories = []

    def tensorboard_trace_handler(self, dir_name, *, analyse_flag=True):
        directory = Path(dir_name)
        self.handlers.append((directory, analyse_flag))

        def handler(profiler):
            pass

        handler.directory = directory
        return handler

    def profile(self, *, activities, on_trace_ready=None):
        owner = self

        class Profile:
            def __enter__(self):
                directory = on_trace_ready.directory if on_trace_ready else Path.cwd() / "export_only_prof_dir"
                raw = directory / "raw-profile"
                raw.mkdir(parents=True)
                owner.raw_directories.append(raw)
                return self

            def __exit__(self, *args):
                if on_trace_ready:
                    on_trace_ready(self)

            def export_chrome_trace(self, path):
                Path(path).write_text(json.dumps(one_step()))

        return Profile()


@pytest.mark.parametrize("retain", [False, True])
def test_npu_profiler_raw_outputs_stay_in_selected_trace_directory(monkeypatch, tmp_path, retain):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.chdir(checkout)
    if retain:
        monkeypatch.setenv("COLOSSAL_BENCHMARK_TRACE_DIR", str(tmp_path / "evidence"))
    else:
        monkeypatch.delenv("COLOSSAL_BENCHMARK_TRACE_DIR", raising=False)
    profiler = FakeNPUProfiler()
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(profiler=profiler))
    result = timeline.profile("npu", lambda: None)
    assert result["steps"]
    assert not (checkout / "export_only_prof_dir").exists()
    assert len(profiler.handlers) == 1
    directory, analyse_flag = profiler.handlers[0]
    assert analyse_flag is False  # Chrome export below performs the analysis once.
    assert profiler.raw_directories == [directory / "raw-profile"]
    if retain:
        assert Path(result["trace_file"]).parent == directory
        assert profiler.raw_directories[0].is_dir()
        assert directory.is_relative_to(tmp_path / "evidence")
    else:
        assert "trace_file" not in result
        assert not directory.exists()
