"""Two-GPU Gemini regression for pin_memory scoping and effective offload_param_frac handling."""

import pytest
import torch
import torch.distributed as dist
from torch import nn

import colossalai
from colossalai.booster import Booster
from colossalai.booster.plugin import GeminiPlugin
from colossalai.nn.optimizer import HybridAdam
from colossalai.testing import rerun_if_address_is_in_use, spawn


class _SmallMLP(nn.Module):
    def __init__(self, hidden_dim: int = 64, num_layers: int = 4):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim, bias=True),
                    nn.GELU(),
                )
                for _ in range(num_layers)
            ]
        )
        self.head = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = x + layer(x)
        return self.head(x)


def _unique_chunks(model):
    fp16_chunks = list(dict.fromkeys(model.chunk_manager.get_chunk(p) for p in model.fp16_params))
    fp32_chunks = list(dict.fromkeys(model.chunk_manager.get_chunk(p) for p in model.fp32_params))
    return fp16_chunks, fp32_chunks


def _run_pure_gpu_zero_cpu_memory(rank, world_size, port, enable_gradient_accumulation):
    colossalai.launch(rank=rank, world_size=world_size, host="localhost", port=port)
    try:
        torch.manual_seed(42)
        model = _SmallMLP(hidden_dim=64, num_layers=4)
        plugin = GeminiPlugin(
            placement_policy="static",
            precision="bf16",
            shard_param_frac=1.0,
            offload_optim_frac=0.0,
            offload_param_frac=0.0,
            enable_async_reduce=True,
            enable_gradient_accumulation=enable_gradient_accumulation,
            master_weights=True,
            chunk_config_dict={world_size: dict(chunk_size=12288, keep_gathered=False)},
        )
        assert plugin.gemini_config["pin_memory"] is False

        booster = Booster(plugin=plugin)
        optimizer = HybridAdam(model.parameters(), lr=2e-2, weight_decay=0.0)
        model, optimizer, *_ = booster.boost(model, optimizer)

        fp16_chunks, fp32_chunks = _unique_chunks(model)
        assert len(fp16_chunks) >= 2
        assert len(fp32_chunks) == len(fp16_chunks)
        assert model.chunk_manager.total_mem["cpu"] == 0
        for chunk in fp16_chunks + fp32_chunks:
            assert chunk.pin_memory is False
            assert chunk.cpu_shard is None

        before_state = {
            name: tensor.detach().cpu().clone() for name, tensor in model.state_dict(only_rank_0=False).items()
        }

        micro_steps = 2 if enable_gradient_accumulation else 1
        for step in range(2):
            for micro_step in range(micro_steps):
                torch.manual_seed(100 + step * 10 + micro_step * 3 + rank)
                x = torch.randn(4, 64, device="cuda")
                loss = model(x).float().pow(2).mean() / micro_steps
                assert torch.isfinite(loss)
                booster.backward(loss, optimizer)

            assert model.chunk_manager.total_mem["cpu"] == 0
            if enable_gradient_accumulation:
                for chunk in fp16_chunks:
                    assert chunk.grad_chunk is not None
                    assert chunk.grad_chunk.pin_memory is False
                    assert chunk.grad_chunk.cpu_shard is None

            optimizer.step()
            optimizer.zero_grad()
            assert model.chunk_manager.total_mem["cpu"] == 0

        after_state = {name: tensor.detach().cpu() for name, tensor in model.state_dict(only_rank_0=False).items()}
        assert all(not torch.equal(before_state[name], after_state[name]) for name in before_state)
    finally:
        dist.destroy_process_group()


def _run_ignored_offload_param_frac(rank, world_size, port):
    colossalai.launch(rank=rank, world_size=world_size, host="localhost", port=port)
    try:
        torch.manual_seed(42)
        model = _SmallMLP(hidden_dim=64, num_layers=4)
        plugin = GeminiPlugin(
            placement_policy="static",
            precision="bf16",
            shard_param_frac=1.0,
            offload_optim_frac=0.0,
            offload_param_frac=0.5,
            enable_async_reduce=True,
            master_weights=True,
            chunk_config_dict={world_size: dict(chunk_size=12288, keep_gathered=False)},
        )
        assert plugin.gemini_config["pin_memory"] is False

        booster = Booster(plugin=plugin)
        optimizer = HybridAdam(model.parameters(), lr=2e-2, weight_decay=0.0)
        with pytest.warns(UserWarning, match="offload_param_frac is ignored"):
            model, optimizer, *_ = booster.boost(model, optimizer)

        assert model.gemini_manager.placement_policy.offload_param_frac == 0.0
        fp16_chunks, fp32_chunks = _unique_chunks(model)
        assert len(fp16_chunks) >= 2
        assert model.chunk_manager.total_mem["cpu"] == 0
        for chunk in fp16_chunks + fp32_chunks:
            assert chunk.device_type == "cuda"
            assert chunk.pin_memory is False
            assert chunk.cpu_shard is None

        torch.manual_seed(200 + rank)
        x = torch.randn(4, 64, device="cuda")
        loss = model(x).float().pow(2).mean()
        assert torch.isfinite(loss)
        booster.backward(loss, optimizer)
        optimizer.step()
        optimizer.zero_grad()
        assert model.chunk_manager.total_mem["cpu"] == 0
    finally:
        dist.destroy_process_group()


def _run_offload_pin_memory_modes(rank, world_size, port, pin_memory):
    colossalai.launch(rank=rank, world_size=world_size, host="localhost", port=port)
    try:
        torch.manual_seed(42)
        model = _SmallMLP(hidden_dim=64, num_layers=4)
        plugin = GeminiPlugin(
            placement_policy="static",
            precision="bf16",
            shard_param_frac=1.0,
            offload_optim_frac=1.0,
            offload_param_frac=0.0,
            enable_async_reduce=True,
            pin_memory=pin_memory,
            master_weights=True,
            chunk_config_dict={world_size: dict(chunk_size=12288, keep_gathered=False)},
        )
        expected_pin_memory = True if pin_memory is None else pin_memory
        assert plugin.gemini_config["pin_memory"] is expected_pin_memory

        booster = Booster(plugin=plugin)
        optimizer = HybridAdam(model.parameters(), lr=2e-2, weight_decay=0.0)
        model, optimizer, *_ = booster.boost(model, optimizer)

        fp16_chunks, fp32_chunks = _unique_chunks(model)
        assert len(fp16_chunks) >= 2
        assert model.chunk_manager.total_mem["cpu"] > 0

        if expected_pin_memory:
            for chunk in fp16_chunks + fp32_chunks:
                assert chunk.pin_memory is True
                assert chunk.cpu_shard is not None
                assert chunk.cpu_shard.is_pinned() is True
        else:
            for chunk in fp16_chunks:
                assert chunk.pin_memory is False
                assert chunk.cpu_shard is None
            for chunk in fp32_chunks:
                assert chunk.pin_memory is False
                assert chunk.cpu_shard is not None
                assert chunk.cpu_shard.is_pinned() is False

        before_state = {
            name: tensor.detach().cpu().clone() for name, tensor in model.state_dict(only_rank_0=False).items()
        }

        for step in range(2):
            torch.manual_seed(300 + step * 10 + rank)
            x = torch.randn(4, 64, device="cuda")
            loss = model(x).float().pow(2).mean()
            assert torch.isfinite(loss)
            booster.backward(loss, optimizer)
            optimizer.step()
            optimizer.zero_grad()

        after_state = {name: tensor.detach().cpu() for name, tensor in model.state_dict(only_rank_0=False).items()}
        assert all(not torch.equal(before_state[name], after_state[name]) for name in before_state)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.parametrize("enable_gradient_accumulation", [False, True])
@rerun_if_address_is_in_use()
def test_pure_gpu_static_allocates_zero_cpu_memory(enable_gradient_accumulation):
    spawn(_run_pure_gpu_zero_cpu_memory, 2, enable_gradient_accumulation=enable_gradient_accumulation)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@rerun_if_address_is_in_use()
def test_ignored_offload_param_frac_allocates_zero_cpu_memory():
    spawn(_run_ignored_offload_param_frac, 2)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.parametrize("pin_memory", [None, False])
@rerun_if_address_is_in_use()
def test_offload_pin_memory_default_and_explicit_false(pin_memory):
    spawn(_run_offload_pin_memory_modes, 2, pin_memory=pin_memory)
