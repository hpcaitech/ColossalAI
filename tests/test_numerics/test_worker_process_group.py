"""Process-group cleanup shared by installed examples and test workers."""

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from colossalai.utils.distributed import destroy_worker_process_group


@pytest.mark.parametrize("initialized, group", [(False, None), (True, dist.GroupMember.NON_GROUP_MEMBER)])
def test_cleanup_no_group(monkeypatch, initialized, group):
    monkeypatch.setattr(dist, "is_initialized", lambda: initialized)
    get_backend, destroy = Mock(), Mock()
    monkeypatch.setattr(dist, "get_backend", get_backend)
    monkeypatch.setattr(dist, "destroy_process_group", destroy)
    destroy_worker_process_group(group)
    get_backend.assert_not_called()
    destroy.assert_not_called()


@pytest.mark.parametrize("backend_name", ["nccl", "hccl"])
def test_non_gloo_cleanup_preserves_target(monkeypatch, backend_name):
    group = SimpleNamespace(_get_backend=Mock(side_effect=AssertionError("must not request a CPU backend")))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    get_backend, destroy = Mock(return_value=backend_name), Mock()
    monkeypatch.setattr(dist, "get_backend", get_backend)
    monkeypatch.setattr(dist, "destroy_process_group", destroy)
    destroy_worker_process_group(group)
    get_backend.assert_called_once_with(group)
    destroy.assert_called_once_with(group)


@pytest.mark.parametrize("fail", [False, True])
def test_gloo_owner_outlives_generic_cleanup(monkeypatch, fail):
    events = []

    class Backend:
        def __del__(self):
            events.append("backend released")

    class Group:
        def __init__(self):
            self.backend = Backend()

        def _get_backend(self, device):
            assert device == torch.device("cpu")
            return self.backend

        def __del__(self):
            events.append("group released")

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda group: "gloo")
    # Avoid an extra reference in the test: WORLD must be the generic holder's only owner.
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=Group()))

    def destroy(group):
        assert group is None
        dist.group.WORLD = None
        assert events == ["group released"]
        events.append("destroy finished")
        if fail:
            raise RuntimeError("cleanup failed")

    monkeypatch.setattr(dist, "destroy_process_group", destroy)
    if fail:
        with pytest.raises(RuntimeError, match="cleanup failed"):
            destroy_worker_process_group()
    else:
        destroy_worker_process_group()
    assert events == ["group released", "destroy finished", "backend released"]


@pytest.mark.parametrize("world_backend", ["gloo", "nccl"])
def test_world_cleanup_retains_registered_gloo_subgroups(monkeypatch, world_backend):
    events = []

    class Backend:
        def __init__(self, name):
            self.name = name

        def __del__(self):
            events.append(f"{self.name} backend released")

    class Group:
        def __init__(self, name):
            self.name = name
            self.backend = Backend(name)

        def _get_backend(self, device):
            assert device == torch.device("cpu")
            events.append(f"{self.name} backend requested")
            return self.backend

        def __del__(self):
            events.append(f"{self.name} released")

    world_group = Group("world")
    subgroup = Group("subgroup")
    pg_map = {world_group: (world_backend, None), subgroup: ("gloo", None)}
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda group: world_backend)
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=world_group))
    monkeypatch.setattr(dist.distributed_c10d, "_world", SimpleNamespace(pg_map=pg_map))
    del world_group, subgroup

    def destroy(group):
        assert group is None
        pg_map.clear()
        dist.group.WORLD = None
        assert "subgroup released" in events
        assert "subgroup backend released" not in events
        if world_backend == "gloo":
            assert "world released" in events
            assert "world backend released" not in events
        else:
            assert "world backend requested" not in events
        events.append("destroy finished")

    monkeypatch.setattr(dist, "destroy_process_group", destroy)
    destroy_worker_process_group()
    assert events.index("subgroup backend released") > events.index("destroy finished")
    if world_backend == "gloo":
        assert events.index("world backend released") > events.index("destroy finished")


def test_world_cleanup_handles_real_gloo_subgroups(tmp_path):
    assert not dist.is_initialized()
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1, timeout=timedelta(seconds=10)
    )
    subgroup = dist.new_group([0], backend="gloo")
    cycle = [subgroup]
    cycle.append(cycle)
    del subgroup, cycle
    destroy_worker_process_group()
    assert not dist.is_initialized()


def test_legacy_import_is_same_helper():
    from tests.kit.numerics.scenarios._distributed import destroy_worker_process_group as legacy

    assert legacy is destroy_worker_process_group


def test_subgroup_cleanup_keeps_world_usable(tmp_path):
    assert not dist.is_initialized()
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1, timeout=timedelta(seconds=10)
    )
    try:
        subgroup = dist.new_group([0], backend="gloo")
        destroy_worker_process_group(subgroup)
        assert dist.is_initialized()
        value = torch.ones(1)
        dist.all_reduce(value)
        torch.testing.assert_close(value, torch.ones(1))
    finally:
        destroy_worker_process_group()
    assert not dist.is_initialized()


EXAMPLES = Path(__file__).resolve().parents[2] / "examples/language/qwen3_moe/npu_tp2"


@pytest.mark.parametrize("name", ["tp2_tiny.py", "tp2_real.py", "tp2_50.py", "checkpoint_tp2.py"])
def test_examples_import_without_tests_package(name, tmp_path):
    command = """
import importlib.machinery, runpy, sys, types
sys.modules['tests'] = None
if sys.argv[1].endswith('tp2_tiny.py'):
    sys.modules['torch_npu'] = types.ModuleType('torch_npu')
    sys.modules['torch_npu'].__spec__ = importlib.machinery.ModuleSpec('torch_npu', loader=None)
sys.path.insert(0, sys.argv[2])
runpy.run_path(sys.argv[1], run_name='import_check')
from colossalai.utils.distributed import destroy_worker_process_group
destroy_worker_process_group()
"""
    result = subprocess.run(
        [sys.executable, "-c", command, str(EXAMPLES / name), str(EXAMPLES)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(EXAMPLES.parents[3]), "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name", ["tp2_real.py", "tp2_50.py", "checkpoint_tp2.py"])
def test_example_help_keeps_lightweight_imports(name, tmp_path):
    command = """
import runpy, sys
sys.modules['tests'] = None
sys.modules['colossalai'] = None
sys.modules['torch_npu'] = None
path = sys.argv[1]
if path.endswith('checkpoint_tp2.py'):
    sys.modules['torch'] = None
sys.path.insert(0, sys.argv[2])
sys.argv = [path, '--help']
runpy.run_path(path, run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-c", command, str(EXAMPLES / name), str(EXAMPLES)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout
