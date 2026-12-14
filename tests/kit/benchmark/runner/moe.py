"""Validate the explicitly selected MoE training path, outside the timed region."""

import hashlib
import json

import torch
import torch.distributed as dist

from colossalai.accelerator import get_accelerator
from colossalai.booster.plugin import MoeHybridParallelPlugin
from colossalai.booster.plugin.moe_hybrid_parallel_plugin import MoeHybridParallelZeroOptimizer
from colossalai.moe import EPMoELayer, GroupedMMExperts, NPUAllToAllDispatcher, NPUExperts
from colossalai.moe.dispatcher import NCCLAllToAllDispatcher


def _topology(plugin, tp_size):
    actual_tp = dist.get_world_size(plugin.tp_group)
    dp_size = dist.get_world_size(plugin.mixed_dp_group)
    ep_size = dist.get_world_size(plugin.ep_group)
    if (
        actual_tp != tp_size
        or plugin.tp_size != tp_size
        or ep_size != 1
        or plugin.ep_size != 1
        or plugin.pp_size != 1
        or dp_size != plugin.dp_size
        or actual_tp * dp_size != dist.get_world_size()
    ):
        raise ValueError("MoE benchmark topology requires matching TP groups, EP=PP=1 and DP * TP = world size")
    return actual_tp, dp_size, ep_size


def parallel_coordinates(config, plugin, rank):
    """Use actual group coordinates so TP partners receive the same generator seed."""
    if not config.moe:
        return 1, 0, rank
    _topology(plugin, config.tp_size)
    return config.tp_size, dist.get_rank(plugin.tp_group), dist.get_rank(plugin.mixed_dp_group)


def batch_identity(batch, tp_rank, dp_rank):
    """Hash the actual CPU batch and collectively reject different inputs within one TP replica."""
    digest = hashlib.sha256()
    for name, value in sorted(batch.items()):
        digest.update(name.encode())
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            digest.update(tensor.view(torch.uint8).numpy().tobytes())
        else:
            digest.update(json.dumps(value, sort_keys=True).encode())
    sha256 = digest.hexdigest()
    identities = [None] * dist.get_world_size()
    dist.all_gather_object(identities, dict(tp_rank=tp_rank, dp_rank=dp_rank, sha256=sha256))
    replicas = {}
    for identity in identities:
        replicas.setdefault(identity["dp_rank"], set()).add(identity["sha256"])
    if any(len(values) != 1 for values in replicas.values()):
        raise RuntimeError("TP partners received different batches; the benchmark cannot train this topology")
    return sha256


def _layers(model):
    return [(name, layer) for name, layer in model.unwrap().named_modules() if isinstance(layer, EPMoELayer)]


def moe_path(plugin, model, optimizer):
    """Record real types/state; a config name alone is not proof that replacement happened."""
    if not isinstance(plugin, MoeHybridParallelPlugin) or not isinstance(optimizer, MoeHybridParallelZeroOptimizer):
        raise ValueError("MoE benchmark requires the MoE plugin and MoE ZeRO optimizer")
    tp_size, dp_size, ep_size = _topology(plugin, plugin.tp_size)
    if plugin.zero_stage not in (1, 2) or optimizer._partition_grads != (plugin.zero_stage == 2):
        raise ValueError("MoE benchmark optimizer partitioning disagrees with the requested ZeRO stage")
    if plugin.zero_stage == 2 and not hasattr(optimizer, "_moe_zero2_sync"):
        raise ValueError("MoE ZeRO-2 benchmark did not install the fixed-order synchronization path")
    if optimizer._cpu_offload != plugin.zero_config["cpu_offload"]:
        raise ValueError("MoE benchmark optimizer offload disagrees with its plugin")
    if optimizer._offload_writeback_cache != plugin.zero_config["offload_writeback_cache"]:
        raise ValueError("MoE benchmark optimizer writeback cache disagrees with its plugin")
    npu = get_accelerator().name == "npu"
    backend = "npu" if npu else "torch"
    dispatcher_type = NPUAllToAllDispatcher if npu else NCCLAllToAllDispatcher
    experts_type = NPUExperts if npu else GroupedMMExperts
    layers = []
    for name, layer in _layers(model):
        if (
            layer.backend != backend
            or layer.combine_mode != "hf_eager"
            or not isinstance(layer.dispatcher, dispatcher_type)
            or not isinstance(layer.experts, experts_type)
            or layer.ep_size != 1
            or layer.tp_size != tp_size
        ):
            raise ValueError(f"MoE benchmark layer {name!r} does not use the selected shared backend/topology")
        layers.append(
            dict(
                name=name,
                backend=layer.backend,
                combine=layer.combine_mode,
                dispatcher=type(layer.dispatcher).__name__,
                experts=type(layer.experts).__name__,
                gate_up_shape=list(layer.gate_up_proj.shape),
                down_shape=list(layer.down_proj.shape),
            )
        )
    if not layers:
        raise ValueError("MoE benchmark found no shared EPMoELayer; native HF experts were not replaced")
    return dict(
        plugin=type(plugin).__name__,
        optimizer=type(optimizer).__name__,
        stage=plugin.zero_stage,
        tp_size=tp_size,
        dp_size=dp_size,
        ep_size=ep_size,
        cpu_offload=optimizer._cpu_offload,
        offload_writeback_cache=optimizer._offload_writeback_cache,
        layers=layers,
    )


def kernel_calls(model):
    """Successful NPU host dispatch counts; device kernel evidence still requires a profiler trace."""
    return {
        name: layer.experts.kernel_calls.copy()
        for name, layer in _layers(model)
        if isinstance(layer.experts, NPUExperts)
    }


def validate_moe_execution(model, before):
    after = kernel_calls(model)
    if after.keys() != before.keys():
        raise RuntimeError("MoE kernel observers changed during training")
    delta = {}
    for name, counts in after.items():
        delta[name] = {phase: counts.get(phase, 0) - before[name].get(phase, 0) for phase in counts}
        if any(delta[name].get(phase, 0) <= 0 for phase in ("forward", "backward_input", "backward_weight")):
            raise RuntimeError(f"MoE layer {name!r} did not execute every GMM phase")
    return delta
