"""Check device allocation without requiring CUDA or NPU hardware."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, sentinel

import pytest

from tests.test_moe import _zero_devices


@pytest.fixture(params=["cuda", "npu"])
def runtime(request, monkeypatch):
    accelerator = request.param
    for name in ("CUDA_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    device_runtime = SimpleNamespace(device_count=Mock(), set_device=Mock())
    monkeypatch.setattr(
        _zero_devices,
        "torch",
        SimpleNamespace(device=Mock(return_value=sentinel.device), **{accelerator: device_runtime}),
    )
    monkeypatch.setitem(sys.modules, "torch_npu", ModuleType("torch_npu"))
    select_accelerator = Mock()
    monkeypatch.setattr("colossalai.accelerator.set_accelerator", select_accelerator)
    return accelerator, device_runtime, select_accelerator


@pytest.mark.parametrize(
    "visible,world,rank",
    [(1, 1, 0), (2, 1, 0), (2, 2, 0), (2, 2, 1)],
    ids=["one-device-dp1", "two-devices-dp1", "two-devices-dp2-rank0", "two-devices-dp2-rank1"],
)
def test_init_device_uses_allocated_devices_without_visibility_variables(runtime, visible, world, rank):
    accelerator, device_runtime, select_accelerator = runtime
    device_runtime.device_count.return_value = visible

    device = _zero_devices.init_device(accelerator, rank, world)

    assert device is sentinel.device
    device_runtime.set_device.assert_called_once_with(rank)
    select_accelerator.assert_called_once_with(accelerator)


@pytest.mark.parametrize(
    "visible,world,rank",
    [(0, 1, 0), (3, 1, 0), (1, 2, 0), (2, 0, 0), (2, 3, 0), (2, 2, -1), (2, 2, 2), (2, 1, 1)],
    ids=[
        "no-device",
        "too-many-devices",
        "dp2-needs-two",
        "zero-world",
        "large-world",
        "negative-rank",
        "rank-outside-dp2",
        "rank-outside-dp1",
    ],
)
def test_init_device_rejects_invalid_allocation_before_binding(runtime, visible, world, rank):
    accelerator, device_runtime, select_accelerator = runtime
    device_runtime.device_count.return_value = visible

    with pytest.raises(AssertionError):
        _zero_devices.init_device(accelerator, rank, world)

    device_runtime.set_device.assert_not_called()
    select_accelerator.assert_not_called()
