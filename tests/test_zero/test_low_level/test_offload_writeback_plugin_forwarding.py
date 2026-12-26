"""Check public plugin -> wrapper -> LowLevelZeroOptimizer option forwarding.

The real plugin constructors, configure methods and intermediate optimizer
constructors run on CPU. Device/process-group construction is substituted and
the final LowLevelZeroOptimizer constructor is intercepted before allocation.
This is a configuration contract test, not a distributed training test.
"""

import importlib
import math
from types import SimpleNamespace

import pytest
import torch

from colossalai.interface import ModelWrapper
from colossalai.zero.low_level.low_level_optim import LowLevelZeroOptimizer


class _ReachedLowLevel(Exception):
    pass


class _Group:
    def __init__(self, size):
        self.size = size


class _Mesh:
    groups = {1: _Group(1), 2: _Group(2)}

    def __init__(self, *shape):
        self.shape = shape

    def get_group_along_axis(self, axes):
        axes = [axes] if isinstance(axes, int) else axes
        return self.groups[math.prod(self.shape[axis] for axis in axes)]

    def destroy_mesh_process_groups(self):
        pass


class _Model(ModelWrapper):
    def __init__(self):
        super().__init__(torch.nn.Linear(4, 2))
        self.stage_manager = None
        self.shared_params = []
        self._hook_context = None


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("cache", [None, False])
@pytest.mark.parametrize("kind", ["low_level", "hybrid", "moe"])
def test_public_plugin_forwards_default_and_opt_out_to_low_level_optimizer(monkeypatch, stage, cache, kind):
    modules = {
        "low_level": importlib.import_module("colossalai.booster.plugin.low_level_zero_plugin"),
        "hybrid": importlib.import_module("colossalai.booster.plugin.hybrid_parallel_plugin"),
        "moe": importlib.import_module("colossalai.booster.plugin.moe_hybrid_parallel_plugin"),
    }
    expected_cache = True if cache is None else cache
    captures = []

    def capture(self, *args, **kwargs):
        self.grad_handles = []  # The intentionally intercepted constructor installs no gradient hooks.
        captures.append(kwargs)
        assert kwargs["offload_writeback_cache"] is expected_cache
        assert kwargs["cpu_offload"] is True
        assert kwargs["overlap_allgather"] is False
        assert kwargs["partition_grad"] is (stage == 2)
        raise _ReachedLowLevel

    monkeypatch.setattr(LowLevelZeroOptimizer, "__init__", capture)
    logger = SimpleNamespace(warning=lambda *args, **kwargs: None)
    for module in modules.values():
        monkeypatch.setattr(module, "get_dist_logger", lambda: logger)
        monkeypatch.setattr(module, "cast_to_distributed", lambda optimizer: optimizer)
        monkeypatch.setattr(module.dist, "get_world_size", lambda group=None: 2 if group is None else group.size)
        monkeypatch.setattr(module.dist, "get_rank", lambda group=None: 0)
        monkeypatch.setattr(module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(module.dist, "get_process_group_ranks", lambda group: list(range(group.size)))
        if hasattr(module, "ProcessGroupMesh"):
            monkeypatch.setattr(module, "ProcessGroupMesh", _Mesh)
        if hasattr(module, "ShardConfig"):
            monkeypatch.setattr(module, "ShardConfig", lambda **kwargs: SimpleNamespace(**kwargs))
        if hasattr(module, "get_param_info"):
            monkeypatch.setattr(module, "get_param_info", lambda optimizer: {})
        if hasattr(module, "build_grad_sync_plan"):
            monkeypatch.setattr(module, "build_grad_sync_plan", lambda *args, **kwargs: {})

    kwargs = dict(precision="bf16", cpu_offload=True, overlap_allgather=False, overlap_communication=False)
    if cache is not None:
        kwargs["offload_writeback_cache"] = cache
    if kind == "low_level":
        plugin = modules[kind].LowLevelZeroPlugin(stage=stage, **kwargs)
    elif kind == "hybrid":
        plugin = modules[kind].HybridParallelPlugin(
            tp_size=1,
            pp_size=1,
            zero_stage=stage,
            zero_allgather_bucket_size_in_m=3,
            zero_reuse_fp32_grad=True,
            **kwargs,
        )
    else:
        plugin = modules[kind].MoeHybridParallelPlugin(tp_size=1, pp_size=1, ep_size=1, zero_stage=stage, **kwargs)

    model = _Model()
    if hasattr(plugin, "shard_config"):
        model.shard_config = plugin.shard_config
    optimizer = torch.optim.AdamW(model.parameters())
    with pytest.raises(_ReachedLowLevel):
        plugin.configure(model, optimizer)
    assert len(captures) == 1
    if kind == "hybrid":
        assert captures[0]["allgather_bucket_size"] == 3 * 1024 * 1024
        assert captures[0]["reuse_fp32_grad"] is True
