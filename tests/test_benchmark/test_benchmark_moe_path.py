"""Path validation uses real component types, with communication queries replaced.

No collective or NPU kernel runs here. Counter deltas prove the host-dispatch
contract only; device profiling is a separate hardware acceptance step.
"""

import importlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from colossalai.booster.plugin import MoeHybridParallelPlugin
from colossalai.booster.plugin.moe_hybrid_parallel_plugin import MoeHybridParallelZeroOptimizer
from colossalai.moe import EPMoELayer, GroupedMMExperts, ReferenceExperts
from colossalai.moe.dispatcher import NCCLAllToAllDispatcher


def _module():
    return importlib.import_module("tests.kit.benchmark.runner.moe")


def _path(monkeypatch, accelerator="npu", stage=2, writeback_cache=True):
    module = _module()
    backend = "npu" if accelerator == "npu" else "torch"
    # CUDA's grouped-mm constructor requires a CUDA-capable torch version. This
    # test only inspects its type, so do not initialize or execute that backend.
    experts = None if backend == "npu" else object.__new__(GroupedMMExperts)
    layer = EPMoELayer(4, 8, 8, experts=experts, backend=backend, combine_mode="hf_eager")
    native = nn.Module()
    native.experts = layer
    model = SimpleNamespace(unwrap=lambda: native)
    tp, dp, ep = object(), object(), object()
    layer.tp_group, layer.ep_group = tp, ep
    plugin = object.__new__(MoeHybridParallelPlugin)
    plugin.tp_size, plugin.dp_size, plugin.ep_size, plugin.pp_size = 1, 2, 1, 1
    plugin.tp_group, plugin.mixed_dp_group, plugin.mixed_moe_dp_group, plugin.ep_group = tp, dp, dp, ep
    plugin.zero_stage = stage
    plugin.cpu_offload = True
    plugin.zero_config = dict(cpu_offload=True, partition_grad=stage == 2, offload_writeback_cache=writeback_cache)
    plugin.shard_config = SimpleNamespace(
        extra_kwargs=dict(moe_backend=backend, moe_combine_mode="hf_eager"),
        tensor_parallel_size=1,
        expert_parallel_size=1,
        tensor_parallel_process_group=tp,
    )
    optimizer = object.__new__(MoeHybridParallelZeroOptimizer)
    optimizer.grad_handles = []
    optimizer._partition_grads, optimizer._cpu_offload = stage == 2, True
    optimizer._offload_writeback_cache = writeback_cache
    if stage == 2:
        optimizer._moe_zero2_sync = object()
    sizes = {tp: 1, dp: 2, ep: 1, None: 2}
    ranks = {tp: [0], dp: [0, 1], ep: [0], None: [0, 1]}
    monkeypatch.setattr(module, "get_accelerator", lambda: SimpleNamespace(name=accelerator))
    monkeypatch.setattr(module.dist, "get_world_size", lambda group=None: sizes[group])
    monkeypatch.setattr(module.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(module.dist, "get_process_group_ranks", lambda group: ranks[group])
    return module, plugin, model, optimizer, layer, sizes


@pytest.mark.parametrize("accelerator,backend", [("npu", "npu"), ("cuda", "torch")])
@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("writeback_cache", [True, False])
def test_path_records_actual_shared_components(monkeypatch, accelerator, backend, stage, writeback_cache):
    module, plugin, model, optimizer, layer, _ = _path(monkeypatch, accelerator, stage, writeback_cache)
    record = module.moe_path(plugin, model, optimizer)
    assert record["stage"] == stage
    assert record["tp_size"] == record["ep_size"] == 1
    assert record["dp_size"] == 2 and record["cpu_offload"]
    assert record["offload_writeback_cache"] is writeback_cache
    assert len(record["layers"]) == 1
    details = record["layers"][0]
    assert details["backend"] == backend and details["combine"] == "hf_eager"
    assert details["dispatcher"] == type(layer.dispatcher).__name__
    assert details["experts"] == type(layer.experts).__name__


@pytest.mark.parametrize("accelerator", ["npu", "cuda"])
@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("writeback_cache", [True, False])
def test_path_refuses_a_mismatched_writeback_cache(monkeypatch, accelerator, stage, writeback_cache):
    module, plugin, model, optimizer, _, _ = _path(monkeypatch, accelerator, stage, writeback_cache)
    optimizer._offload_writeback_cache = not writeback_cache
    with pytest.raises(ValueError, match="writeback cache"):
        module.moe_path(plugin, model, optimizer)


@pytest.mark.parametrize(
    "fault",
    [
        "plugin",
        "optimizer",
        "no_shared_layer",
        "backend",
        "dispatcher",
        "experts",
        "combine",
        "ep",
        "tp",
        "partition",
        "schedule",
        "offload",
    ],
)
def test_path_refuses_native_or_inconsistent_training(monkeypatch, fault):
    module, plugin, model, optimizer, layer, _ = _path(monkeypatch)
    if fault == "plugin":
        plugin = SimpleNamespace(**plugin.__dict__)
    elif fault == "optimizer":
        optimizer = SimpleNamespace(**optimizer.__dict__)
    elif fault == "no_shared_layer":
        model = SimpleNamespace(unwrap=lambda: nn.Linear(8, 8))
    elif fault == "backend":
        layer.backend = "torch"
    elif fault == "dispatcher":
        layer.dispatcher = NCCLAllToAllDispatcher(4, combine_mode="hf_eager")
    elif fault == "experts":
        layer.experts = ReferenceExperts()
    elif fault == "combine":
        layer.combine_mode = "fp32"
    elif fault == "ep":
        layer.ep_size = 2
    elif fault == "tp":
        layer.tp_size = 2
    elif fault == "partition":
        optimizer._partition_grads = False
    elif fault == "schedule":
        del optimizer._moe_zero2_sync
    elif fault == "offload":
        optimizer._cpu_offload = False
    with pytest.raises((ValueError, RuntimeError)):
        module.moe_path(plugin, model, optimizer)


def test_parallel_coordinates_use_real_group_ranks(monkeypatch):
    module, plugin, _, _, _, sizes = _path(monkeypatch)
    plugin.tp_size = 2
    plugin.dp_size = 2
    plugin.shard_config.tensor_parallel_size = 2
    sizes[plugin.tp_group] = 2
    sizes[None] = 4
    config = SimpleNamespace(moe=True, tp_size=2)
    ranks = {plugin.tp_group: 1, plugin.mixed_dp_group: 1, plugin.ep_group: 0, None: 3}
    monkeypatch.setattr(module.dist, "get_rank", lambda group=None: ranks[group])
    assert module.parallel_coordinates(config, plugin, rank=3) == (2, 1, 1)


def test_parallel_coordinates_reject_a_mismatched_tp_group(monkeypatch):
    module, plugin, _, _, _, _ = _path(monkeypatch)
    config = SimpleNamespace(moe=True, tp_size=2)
    with pytest.raises((ValueError, RuntimeError), match="TP|tensor|topolog"):
        module.parallel_coordinates(config, plugin, rank=0)


def test_parallel_coordinates_identify_tp_replicas_for_deterministic_batches(monkeypatch):
    from tests.kit.benchmark.entries import ENTRIES

    module, plugin, _, _, _, _ = _path(monkeypatch)
    groups = ((0, 1), (2, 3), (0, 2), (1, 3))
    config = SimpleNamespace(moe=True, tp_size=2)
    spec = ENTRIES["qwen3_moe_tiny"]
    model = spec.build("tiny", pretrained=False)
    batches = []
    monkeypatch.setattr(module.dist, "get_world_size", lambda group=None: 4 if group is None else len(group))
    for rank in range(4):
        plugin.tp_size = plugin.dp_size = 2
        plugin.tp_group = groups[rank // 2]
        plugin.mixed_dp_group = groups[2 + rank % 2]
        plugin.ep_group = (rank,)
        monkeypatch.setattr(
            module.dist, "get_rank", lambda group=None, rank=rank: rank if group is None else group.index(rank)
        )
        tp_size, tp_rank, dp_rank = module.parallel_coordinates(config, plugin, rank)
        assert tp_size == 2 and tp_rank == rank % 2 and dp_rank == rank // 2
        generator = torch.Generator().manual_seed(17 + dp_rank)
        batches.append(spec.batch_fn(model, 1, 16, generator)["input_ids"])
    assert torch.equal(batches[0], batches[1])
    assert torch.equal(batches[2], batches[3])
    assert not torch.equal(batches[0], batches[2])


def test_parallel_coordinates_reject_world_not_covered_by_tp_and_dp(monkeypatch):
    module, plugin, _, _, _, sizes = _path(monkeypatch)
    sizes[None] = 4
    with pytest.raises((ValueError, RuntimeError), match="TP|DP|world|topolog"):
        module.parallel_coordinates(SimpleNamespace(moe=True, tp_size=1), plugin, rank=0)


def test_npu_execution_records_new_calls_in_every_gmm_phase(monkeypatch):
    module, _, model, _, layer, _ = _path(monkeypatch)
    before = module.kernel_calls(model)
    layer.experts._kernel.calls.update(forward=2, backward_input=2, backward_weight=2)
    delta = module.validate_moe_execution(model, before)
    assert delta == {"experts": {"forward": 2, "backward_input": 2, "backward_weight": 2}}


@pytest.mark.parametrize("missing", ["forward", "backward_input", "backward_weight"])
def test_npu_execution_rejects_missing_new_phase_calls(monkeypatch, missing):
    module, _, model, _, layer, _ = _path(monkeypatch)
    layer.experts._kernel.calls.update(forward=10, backward_input=10, backward_weight=10)
    before = module.kernel_calls(model)
    for phase in before["experts"]:
        if phase != missing:
            layer.experts._kernel.calls[phase] += 2
    with pytest.raises((ValueError, RuntimeError), match="phase|kernel|GMM|grouped|execute"):
        module.validate_moe_execution(model, before)
