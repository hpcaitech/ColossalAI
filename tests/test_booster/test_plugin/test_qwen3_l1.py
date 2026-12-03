"""Qwen3 dense training and model checkpoint smoke tests through Booster."""

import pytest
import torch
import torch.distributed as dist

import colossalai
from colossalai.accelerator import get_accelerator, set_accelerator
from colossalai.booster import Booster
from colossalai.booster.plugin import LowLevelZeroPlugin, TorchDDPPlugin
from colossalai.lazy import LazyInitContext, LazyTensor
from colossalai.testing import assert_equal_in_group, spawn
from tests.kit.model_zoo.transformers.qwen3 import tiny_qwen3, tiny_qwen3_data
from tests.kit.numerics.scenarios._distributed import destroy_worker_process_group


def _boost(booster, model):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0, foreach=False)
    model, optimizer, _, _, _ = booster.boost(model=model, optimizer=optimizer)
    return model, optimizer


def _weights(model):
    return {name: weight.detach().cpu().clone() for name, weight in model.unwrap().state_dict().items()}


def _train_and_reload(rank, world_size, port, accelerator_name, zero_stage, checkpoint):
    set_accelerator(accelerator_name)
    try:
        colossalai.launch(rank=rank, world_size=world_size, port=port, host="localhost", local_rank=rank, seed=42)
        device = get_accelerator().get_current_device()
        bf16 = accelerator_name != "cpu"
        dtype = torch.bfloat16 if bf16 else torch.float32
        with LazyInitContext(default_device=device):
            model = tiny_qwen3()
        assert any(isinstance(weight, LazyTensor) for weight in model.parameters())
        LazyInitContext.materialize(model)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()

        projection_calls = 0

        def count_projection(_module, _inputs):
            nonlocal projection_calls
            projection_calls += 1

        projection = model.model.layers[0].self_attn.q_proj.register_forward_pre_hook(count_projection)
        if zero_stage is None:
            booster = Booster(plugin=TorchDDPPlugin(), mixed_precision="bf16" if bf16 else None)
        else:
            booster = Booster(
                plugin=LowLevelZeroPlugin(stage=zero_stage, precision="bf16", overlap_communication=False)
            )
        model, optimizer = _boost(booster, model)
        generator = torch.Generator().manual_seed(100 + rank)
        before = _weights(model)
        for _ in range(2):
            batch = {key: tensor.to(device) for key, tensor in tiny_qwen3_data(generator).items()}
            optimizer.zero_grad()
            output = model(**batch)
            assert output.logits.device == device
            assert output.logits.dtype == dtype
            assert torch.isfinite(output.loss)
            booster.backward(output.loss, optimizer)
            optimizer.step()
        projection.remove()
        assert projection_calls == 4, "The first decoder layer must recompute during both backward passes"

        trained = _weights(model)
        assert all(torch.isfinite(weight).all() for weight in trained.values())
        assert not torch.equal(
            before["lm_head.weight"], trained["lm_head.weight"]
        ), "Optimizer steps did not update weights"
        if world_size > 1:
            assert_equal_in_group(model.unwrap().lm_head.weight.detach().contiguous())

        booster.save_model(model, checkpoint, use_safetensors=True)
        dist.barrier()
        restored, _ = _boost(booster, tiny_qwen3().eval())
        assert not torch.equal(_weights(restored)["lm_head.weight"], trained["lm_head.weight"])
        booster.load_model(restored, checkpoint)
        torch.testing.assert_close(_weights(restored), trained, rtol=0, atol=0)
        with torch.no_grad():
            assert torch.isfinite(restored(**batch).loss)
    finally:
        # Not a bare dist.destroy_process_group(). The CPU preflight below runs Gloo workers, and
        # torch 2.5 -- the version the Layer 1 CPU gate installs -- tears a generic ProcessGroup's
        # backends down while holding the GIL, which deadlocks against a Gloo worker returning from
        # a Python callback. The helper releases through Gloo's own no-GIL holder first. It returns
        # early when nothing is initialized, so the is_initialized() guard is no longer needed.
        destroy_worker_process_group()


@pytest.mark.parametrize("world_size", [1, 2], ids=["1-rank", "2-rank"])
@pytest.mark.parametrize("zero_stage", [None, 1, 2], ids=["ddp-bf16", "zero1-bf16", "zero2-bf16"])
def test_qwen3_dense_accelerator(world_size, zero_stage, tmp_path):
    accelerator = get_accelerator()
    if accelerator.name == "cpu" or accelerator.device_count() < world_size:
        pytest.skip(f"Requires {world_size} CUDA or NPU devices for BF16 validation")
    spawn(
        _train_and_reload,
        world_size,
        accelerator_name=accelerator.name,
        zero_stage=zero_stage,
        checkpoint=str(tmp_path / "model.safetensors"),
    )


@pytest.mark.parametrize("world_size", [1, 2], ids=["1-rank", "2-rank"])
def test_qwen3_dense_cpu_preflight(world_size, tmp_path):
    spawn(
        _train_and_reload,
        world_size,
        accelerator_name="cpu",
        zero_stage=None,
        checkpoint=str(tmp_path / "model.safetensors"),
    )
