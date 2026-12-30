"""End-to-end LLaDA2 training on one and two GPUs using the shared expert implementation."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from transformers import __version__ as transformers_version

from colossalai.booster import Booster
from colossalai.lazy import LazyInitContext, LazyTensor
from colossalai.nn.optimizer import HybridAdam
from colossalai.shardformer import ShardConfig, ShardFormer
from colossalai.testing import rerun_if_address_is_in_use, spawn
from tests.kit.numerics.acceptance import CONFIGS
from tests.kit.numerics.scenarios._distributed import worker

pytestmark = pytest.mark.skipif(transformers_version != "5.17.0", reason="Pinned Transformers 5.17.0 adapters")


def _train(key, recipe, path):
    from tests.kit.model_zoo import model_zoo

    config = CONFIGS[recipe]
    factory, data, _, _, _ = model_zoo[f"transformers_{key}_moe"]
    # The preceding entry generated different batches on each rank. Gemini
    # expects identical initial weights even when it keeps a chunk gathered.
    torch.manual_seed(42)
    with LazyInitContext(default_device=torch.device("cuda", torch.cuda.current_device())):
        model = factory()
    assert all(isinstance(p, LazyTensor) for p in model.parameters())
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model, _ = ShardFormer(ShardConfig(enable_tensor_parallelism=False)).optimize(model)
    assert not any(isinstance(p, LazyTensor) for p in model.parameters())
    layers = list(model.model.layers)
    calls = []
    for layer in layers:
        layer.register_forward_pre_hook(lambda module, inputs: calls.append(module))
    booster = Booster(plugin=config.plugin_fn(), mixed_precision=config.mixed_precision)
    optimizer_cls = HybridAdam if recipe == "gemini_bf16" else torch.optim.AdamW
    optimizer = optimizer_cls(model.parameters(), lr=1e-3)
    model, optimizer, *_ = booster.boost(model, optimizer)
    torch.manual_seed(42 + dist.get_rank())
    batch = {name: value.cuda() for name, value in data().items()}

    def step():
        calls.clear()
        optimizer.zero_grad()
        loss = model(**batch).loss
        assert torch.isfinite(loss)
        booster.backward(loss, optimizer)
        assert all(calls.count(layer) >= 2 for layer in layers)
        optimizer.step()
        return loss.detach()

    initial = step()
    booster.save_model(model, str(path), shard=True)
    dist.barrier()
    updated = step()
    booster.load_model(model, str(path))
    optimizer.zero_grad()
    with torch.no_grad():
        restored = model(**batch).loss
    # Check every rank together so that a failed reload cannot leave peers
    # waiting at the next collective.
    losses = torch.stack((initial, updated, restored))
    all_losses = [torch.empty_like(losses) for _ in range(dist.get_world_size())]
    dist.all_gather(all_losses, losses)
    for before, after, reloaded in all_losses:
        assert not torch.equal(before, after)
        torch.testing.assert_close(reloaded, after, rtol=0, atol=0)


@worker
def _run(rank, world_size, port, recipe, directory):
    torch.set_num_threads(1)
    for key in ("llada21", "llada22"):
        _train(key, recipe, Path(directory) / key)


@pytest.mark.parametrize("world_size", [1, 2])
@pytest.mark.parametrize("recipe", ["ddp_bf16", "zero1_bf16", "zero2_bf16", "gemini_bf16", "fsdp_bf16"])
@rerun_if_address_is_in_use()
def test_llada2_booster(recipe, world_size, tmp_path):
    """Exercise lazy init, recomputation, updates and reload on both model revisions."""
    assert torch.cuda.device_count() >= world_size
    spawn(_run, world_size, recipe=recipe, directory=str(tmp_path))
