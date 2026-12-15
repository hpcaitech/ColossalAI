"""CPU unit tests for GeminiPlugin pin_memory resolution with enable_async_reduce."""

import pytest
import torch
import torch.distributed as dist

import colossalai.booster.plugin.gemini_plugin as gemini_plugin_module
from colossalai.booster.plugin.gemini_plugin import GeminiPlugin


class _DummyAccelerator:
    name = "cuda"

    def get_current_device(self) -> torch.device:
        return torch.device("cpu")


class _DummyProcessGroupMesh:
    def __init__(self, *sizes) -> None:
        self.sizes = sizes

    def get_group_along_axis(self, axis: int):
        return None

    def destroy_mesh_process_groups(self) -> None:
        return None


class _RecordingLogger:
    def __init__(self) -> None:
        self.warnings = []

    def warning(self, msg: str, *args, **kwargs) -> None:
        self.warnings.append((msg, kwargs.get("ranks")))


@pytest.fixture
def gemini_plugin_env(monkeypatch):
    logger = _RecordingLogger()
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(gemini_plugin_module, "get_accelerator", lambda: _DummyAccelerator())
    monkeypatch.setattr(gemini_plugin_module, "ProcessGroupMesh", _DummyProcessGroupMesh)
    monkeypatch.setattr(gemini_plugin_module, "_get_default_group", lambda: None)
    monkeypatch.setattr(gemini_plugin_module, "get_dist_logger", lambda: logger)
    return logger


@pytest.mark.parametrize(
    (
        "placement_policy",
        "shard_param_frac",
        "offload_optim_frac",
        "offload_param_frac",
        "enable_async_reduce",
        "expected_pin_memory",
        "expected_warning_count",
    ),
    [
        # Pure-GPU static configurations should never force pinned CPU buffers.
        ("static", 1.0, 0.0, 0.0, True, False, 0),
        ("static", 0.0, 0.0, 0.0, True, False, 0),
        ("static", 1.0, 0.0, 0.0, False, False, 0),
        # StaticPlacementPolicy ignores offload_param_frac unless shard_param_frac == 1.0
        # and offload_optim_frac == 1.0.
        ("static", 1.0, 0.0, 0.5, True, False, 0),
        ("static", 0.5, 0.0, 0.5, True, False, 0),
        # Optimizer offload (even with shard_param_frac < 1.0) actively uses CPU offload.
        ("static", 0.5, 1.0, 0.5, True, True, 1),
        ("static", 1.0, 0.25, 0.0, True, True, 1),
        ("static", 1.0, 1.0, 1.0, True, True, 1),
        # With enable_async_reduce=False, pin_memory=None stays False even when offload is enabled.
        ("static", 1.0, 1.0, 1.0, False, False, 0),
        # Auto placement dynamically offloads to CPU.
        ("auto", 1.0, 0.0, 0.0, True, True, 1),
        ("auto", 1.0, 0.0, 0.0, False, False, 0),
    ],
)
def test_pin_memory_auto_resolution_matrix(
    gemini_plugin_env,
    placement_policy,
    shard_param_frac,
    offload_optim_frac,
    offload_param_frac,
    enable_async_reduce,
    expected_pin_memory,
    expected_warning_count,
):
    plugin = GeminiPlugin(
        placement_policy=placement_policy,
        shard_param_frac=shard_param_frac,
        offload_optim_frac=offload_optim_frac,
        offload_param_frac=offload_param_frac,
        enable_async_reduce=enable_async_reduce,
    )

    resolved = plugin.gemini_config["pin_memory"]
    assert type(resolved) is bool
    assert resolved is expected_pin_memory
    assert len(gemini_plugin_env.warnings) == expected_warning_count
    if expected_warning_count:
        msg, ranks = gemini_plugin_env.warnings[0]
        assert "pin_memory=True" in msg
        assert ranks == [0]


@pytest.mark.parametrize(
    (
        "placement_policy",
        "shard_param_frac",
        "offload_optim_frac",
        "offload_param_frac",
        "enable_async_reduce",
        "expected_warning_count",
    ),
    [
        ("static", 1.0, 0.0, 0.0, True, 0),
        ("static", 1.0, 0.0, 0.5, True, 0),
        ("static", 1.0, 0.5, 0.0, True, 1),
        ("static", 1.0, 1.0, 1.0, True, 1),
        ("static", 1.0, 1.0, 1.0, False, 0),
        ("auto", 1.0, 0.0, 0.0, True, 1),
        ("auto", 1.0, 0.0, 0.0, False, 0),
    ],
)
def test_explicit_pin_memory_false_is_never_overridden(
    gemini_plugin_env,
    placement_policy,
    shard_param_frac,
    offload_optim_frac,
    offload_param_frac,
    enable_async_reduce,
    expected_warning_count,
):
    plugin = GeminiPlugin(
        placement_policy=placement_policy,
        shard_param_frac=shard_param_frac,
        offload_optim_frac=offload_optim_frac,
        offload_param_frac=offload_param_frac,
        enable_async_reduce=enable_async_reduce,
        pin_memory=False,
    )

    resolved = plugin.gemini_config["pin_memory"]
    assert type(resolved) is bool
    assert resolved is False
    assert len(gemini_plugin_env.warnings) == expected_warning_count
    if expected_warning_count:
        msg, ranks = gemini_plugin_env.warnings[0]
        assert "pin_memory=False" in msg
        assert "pageable" in msg
        assert ranks == [0]


@pytest.mark.parametrize(
    ("placement_policy", "offload_optim_frac", "enable_async_reduce"),
    [
        ("static", 0.0, True),
        ("static", 0.0, False),
        ("static", 1.0, True),
        ("auto", 0.0, False),
    ],
)
def test_explicit_pin_memory_true_is_always_respected(
    gemini_plugin_env,
    placement_policy,
    offload_optim_frac,
    enable_async_reduce,
):
    plugin = GeminiPlugin(
        placement_policy=placement_policy,
        offload_optim_frac=offload_optim_frac,
        enable_async_reduce=enable_async_reduce,
        pin_memory=True,
    )

    resolved = plugin.gemini_config["pin_memory"]
    assert type(resolved) is bool
    assert resolved is True
    assert gemini_plugin_env.warnings == []
