"""HybridParallelPlugin must hand ZeRO the group it actually shards over.

With sequence parallelism, ZeRO shards every master parameter across the mixed DP x SP group
(``plugin.shard_group``), but ``HybridParallelPlugin.configure`` used to call
``optim.setup_distributed(tp_group, dp_group, ...)`` with the DP-axis group only. Optimizers that
reduce a layer-wide statistic over that group then only see one shard: ``DistributedLamb`` computes
one trust ratio per shard instead of per layer (with dp=1 it skips the all-reduce entirely), and
``Muon`` rejects the shards because they do not span the group it was given.

The tests run on CPU with a gloo process group and a plain ``nn.Module`` behind an empty
Shardformer policy, so they exercise the plugin's group wiring and the optimizer update only.
"""

from contextlib import nullcontext
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from colossalai.accelerator import get_accelerator, set_accelerator
from colossalai.booster import Booster
from colossalai.booster.plugin import HybridParallelPlugin
from colossalai.nn.optimizer import Lamb, Muon, muon_param_groups
from colossalai.shardformer.policies.base_policy import Policy
from colossalai.utils.distributed import destroy_worker_process_group
from colossalai.zero import LowLevelZeroOptimizer


class _EmptyPolicy(Policy):
    def config_sanity_check(self):
        pass

    def preprocess(self):
        return self.model

    def module_policy(self):
        return {}

    def postprocess(self):
        return self.model

    def get_held_layers(self):
        return list(self.model.children())

    def get_shared_params(self):
        return []


def _build(mode, optimizer_kind):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 6), nn.Tanh(), nn.Linear(6, 4))
    with torch.no_grad():
        # Give the two ZeRO halves of each layer different scales, as trained layers have.
        model[0].weight[:3] *= 8.0
        model[2].weight[:2] *= 8.0
    if optimizer_kind == "muon":
        optimizer = Muon(muon_param_groups(model), lr=1e-2)
    else:
        optimizer = Lamb(model.parameters(), lr=1e-2, weight_decay=0.01)
    kwargs = dict(
        tp_size=1,
        pp_size=1,
        zero_stage=1,
        precision="bf16",
        max_norm=0.0,
        initial_scale=1,
        custom_policy=_EmptyPolicy(),
        overlap_communication=False,
    )
    if mode == "sp":
        kwargs.update(sp_size=2, enable_sequence_parallelism=True, sequence_parallelism_mode="all_to_all")
    plugin = HybridParallelPlugin(**kwargs)
    model, optimizer, *_ = Booster(plugin=plugin).boost(model, optimizer)
    # Keep the plugin alive: its process-group mesh owns the groups ZeRO uses.
    return model, optimizer, plugin


def _run(rank, mode, optimizer_kind, world_size, store_uri, out_path):
    torch.set_num_threads(1)
    set_accelerator("cpu")
    dist.init_process_group(
        "gloo", init_method=store_uri, rank=rank, world_size=world_size, timeout=timedelta(seconds=60)
    )
    try:
        accelerator = get_accelerator()
        with (
            patch.object(accelerator, "Stream", return_value=None),
            patch.object(accelerator, "current_stream", return_value=None),
            patch.object(accelerator, "stream", return_value=nullcontext()),
            patch.object(accelerator, "synchronize"),
            patch.object(LowLevelZeroOptimizer, "_sanity_checks"),
        ):
            model, optimizer, plugin = _build(mode, optimizer_kind)
            init = {n: p.detach().to(torch.bfloat16).float().clone() for n, p in model.unwrap().named_parameters()}
            generator = torch.Generator().manual_seed(1)
            x = torch.randn(8, 8, generator=generator)
            y = torch.randn(8, 4, generator=generator)
            out = model(x.to(torch.bfloat16))
            loss = ((out.float() - y) ** 2).mean()
            optimizer.backward(loss)
            optimizer.step()
            optimizer.zero_grad()
            assert plugin.shard_group is optimizer.param_to_pg[next(iter(optimizer.param_to_pg))]
            if rank == 0:
                inner = optimizer.optim
                torch.save(
                    {
                        "init": init,
                        "params": {n: p.detach().float().clone() for n, p in model.unwrap().named_parameters()},
                        "optimizer_group_size": dist.get_world_size(inner.dp_group),
                    },
                    out_path,
                )
        dist.barrier()
    finally:
        destroy_worker_process_group()


def _run_mode(tmp_path, mode, optimizer_kind, world_size):
    out_path = tmp_path / f"{optimizer_kind}-{mode}.pt"
    store_uri = (tmp_path / f"{optimizer_kind}-{mode}-store").as_uri()
    mp.spawn(_run, args=(mode, optimizer_kind, world_size, store_uri, str(out_path)), nprocs=world_size)
    return torch.load(out_path)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required for the ZeRO group wiring test")
def test_zero_optimizer_gets_shard_group_with_sequence_parallelism(tmp_path):
    reference = _run_mode(tmp_path, "ref", "lamb", 1)
    sharded = _run_mode(tmp_path, "sp", "lamb", 2)

    assert sharded["optimizer_group_size"] == 2
    for name in ("0.weight", "2.weight"):
        ref_update = (reference["params"][name] - reference["init"][name]).flatten()
        got_update = (sharded["params"][name] - sharded["init"][name]).flatten()
        half = ref_update.numel() // 2
        for got_half, ref_half in (
            (got_update[:half], ref_update[:half]),
            (got_update[half:], ref_update[half:]),
        ):
            ratio = got_half.norm() / ref_half.norm()
            assert torch.isclose(ratio, torch.tensor(1.0), atol=1e-2), f"{name}: {ratio.item():.3f}"


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required for the ZeRO group wiring test")
def test_muon_accepts_shards_with_sequence_parallelism(tmp_path):
    sharded = _run_mode(tmp_path, "sp", "muon", 2)

    assert sharded["optimizer_group_size"] == 2
