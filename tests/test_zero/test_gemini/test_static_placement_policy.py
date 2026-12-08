"""Two-GPU Gemini regression for StaticPlacementPolicy deduplicated budgets and cross-rank determinism."""

import pytest
import torch
import torch.distributed as dist
from torch import nn

import colossalai
from colossalai.booster import Booster
from colossalai.booster.plugin import GeminiPlugin
from colossalai.nn.optimizer import HybridAdam
from colossalai.testing import spawn


class _MultiChunkModel(nn.Module):
    """Packs multiple small LayerNorm/bias/Linear params per chunk across >=4 sharded chunks."""

    def __init__(self, hidden_dim: int = 64, num_blocks: int = 6):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim, bias=True),
                    nn.GELU(),
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim, bias=True),
                )
                for _ in range(num_blocks)
            ]
        )
        self.head = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = x + block(x)
        return self.head(x)


def _run_fractional_placement(rank, world_size, port, shard_param_frac, offload_optim_frac):
    colossalai.launch(rank=rank, world_size=world_size, host="localhost", port=port)
    try:
        torch.manual_seed(42)
        model = _MultiChunkModel(hidden_dim=64, num_blocks=6)
        plugin = GeminiPlugin(
            placement_policy="static",
            precision="bf16",
            shard_param_frac=shard_param_frac,
            offload_optim_frac=offload_optim_frac,
            offload_param_frac=0.0,
            chunk_config_dict={world_size: dict(chunk_size=12288, keep_gathered=False)},
            enable_async_reduce=False,
        )
        booster = Booster(plugin=plugin)
        optimizer = HybridAdam(model.parameters(), lr=2e-2, weight_decay=0.0)
        model, optimizer, *_ = booster.boost(model, optimizer)

        unique_chunks = list(dict.fromkeys(model.chunk_manager.get_chunk(p) for p in model.fp16_params))
        assert len(unique_chunks) >= 4
        # Ensure chunks contain many parameters each so per-param double-counting would inflate budgets.
        assert len(model.fp16_params) >= len(unique_chunks) * 5

        true_total_chunk_mem = sum(chunk.chunk_mem for chunk in unique_chunks)
        policy = model.gemini_manager.placement_policy
        assert policy.keep_gathered_chunk_mem == pytest.approx(true_total_chunk_mem * (1.0 - shard_param_frac))
        assert policy.keep_cuda_chunk_mem == pytest.approx(true_total_chunk_mem)

        # Verify actual CPU/CUDA offload ratio and master chunk placement match deduplicated chunk memory.
        local_param_devices = [model.grads_device[p].type for p in model.fp16_params]
        for fp16_p, fp32_p in zip(model.fp16_params, model.fp32_params):
            fp32_chunk = model.chunk_manager.get_chunk(fp32_p)
            assert fp32_chunk.device_type == model.grads_device[fp16_p].type

        offloaded_mem = sum(
            chunk.chunk_mem for chunk in unique_chunks if model.grads_device[chunk.get_tensors()[0]].type == "cpu"
        )
        if offload_optim_frac == 0.0:
            assert offloaded_mem == 0
        else:
            assert 0 < offloaded_mem < true_total_chunk_mem
            assert offloaded_mem >= true_total_chunk_mem * offload_optim_frac

        # Verify cross-rank determinism of per-parameter device placement.
        gathered_devices = [None for _ in range(world_size)]
        dist.all_gather_object(gathered_devices, local_param_devices)
        assert all(devices == gathered_devices[0] for devices in gathered_devices)

        # Snapshot full model weights to verify both CPU-offloaded and CUDA-resident parameters update cleanly.
        before_state = {
            name: tensor.detach().cpu().clone() for name, tensor in model.state_dict(only_rank_0=False).items()
        }

        for step in range(2):
            torch.manual_seed(100 + step * 10 + rank)
            x = torch.randn(4, 64, device="cuda")
            out = model(x)

            # Right after forward, evict_tensors must have sharded part of the model while keeping part gathered.
            if 0.0 < shard_param_frac < 1.0:
                sharded_mem = sum(chunk.chunk_mem for chunk in unique_chunks if not chunk.is_gathered)
                assert 0 < sharded_mem < true_total_chunk_mem

            loss = out.float().pow(2).mean()
            assert torch.isfinite(loss)
            booster.backward(loss, optimizer)
            optimizer.step()
            optimizer.zero_grad()

        after_state = {name: tensor.detach().cpu() for name, tensor in model.state_dict(only_rank_0=False).items()}
        assert all(not torch.equal(before_state[name], after_state[name]) for name in before_state)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.parametrize(
    ("shard_param_frac", "offload_optim_frac"),
    [
        (0.5, 0.25),
        (0.5, 0.0),
    ],
)
def test_static_placement_fractional_budgets_and_determinism(shard_param_frac, offload_optim_frac):
    spawn(
        _run_fractional_placement,
        2,
        shard_param_frac=shard_param_frac,
        offload_optim_frac=offload_optim_frac,
    )
