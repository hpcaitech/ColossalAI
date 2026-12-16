"""Opt-in BF16 Qwen3-MoE TorchDDP training contract on NPU and CUDA.

Set COLOSSAL_MOE_DDP_DEVICE=npu or cuda, COLOSSAL_MOE_DDP_WORLD_SIZE=1 or 2,
and expose exactly that many authorized devices. Pytest launches the workers.
Use --basetemp to retain per-rank measurements and checkpoint files.
"""

import json
import os
import socket
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from colossalai.utils.distributed import destroy_worker_process_group

ATOL, RTOL = 5e-3, 5e-2  # The registered BF16 SGD model's existing tolerances.


def _compare(actual, expected, name, worst):
    actual = actual.detach().float().cpu()
    expected = expected.detach().float().cpu()
    assert actual.shape == expected.shape, name
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), f"nonfinite {name}"
    error = (actual - expected).abs().max().item()
    if not worst or error > worst["max_abs"]:
        worst.update(name=name, max_abs=error)
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL, msg=lambda msg: f"{name}: {msg}")


def _sync_witness(name, local, average, actual):
    """Find a coordinate where using either unsynchronized gradient would fail."""
    left, right = [tensor.detach().flatten().float().cpu() for tensor in local]
    mean = average.detach().flatten().float().cpu()
    margin = torch.minimum((left - mean).abs(), (right - mean).abs()) - (ATOL + RTOL * mean.abs())
    index = int(margin.argmax())
    if margin[index] > 0:
        return dict(
            parameter=name,
            index=index,
            local=[left[index].item(), right[index].item()],
            average=mean[index].item(),
            actual=actual.detach().flatten()[index].item(),
        )


def _hf_step(reference, batches, transform, loss_fn):
    """Independent HF local backwards; retain full local gradients and their DP mean."""
    local_grads, losses = [], []
    for batch in batches:
        reference.zero_grad(set_to_none=True)
        loss = loss_fn(transform(reference(**batch)))
        losses.append(loss.detach())
        loss.backward()
        local_grads.append({n: p.grad.detach().clone() for n, p in reference.named_parameters() if p.grad is not None})
    for name, param in reference.named_parameters():
        parts = [local[name] for local in local_grads if name in local]
        param.grad = None
        if parts:
            # Equal valid-label counts per rank. Missing local contributions count as zero.
            param.grad = sum((part / len(batches) for part in parts), torch.zeros_like(param))
    return losses, local_grads


def _worker(rank, world, device_type, feature, port, run_dir):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world))
    if device_type == "npu":
        import torch_npu  # noqa: F401

    from colossalai.accelerator import set_accelerator
    from colossalai.booster import Booster
    from colossalai.booster.plugin import TorchDDPPlugin
    from colossalai.moe import EPMoELayer, GroupedMMExperts, NPUExperts
    from colossalai.shardformer import ShardConfig, ShardFormer
    from tests.kit.model_zoo import model_zoo
    from tests.test_moe._torchddp_features import (
        check_model_roundtrip,
        enable_gradient_checkpointing,
        make_working_model,
    )

    runtime = getattr(torch, device_type)
    assert runtime.device_count() == world, f"expose exactly {world} authorized {device_type} device(s)"
    runtime.set_device(rank)
    set_accelerator(device_type)
    device = torch.device(device_type, rank)
    torch.manual_seed(711)
    dist.init_process_group(
        "hccl" if device_type == "npu" else "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=3),
    )
    record = dict(rank=rank, device=str(device), dp=world, feature=feature, steps=[], passed=False)
    try:
        ep_group = dist.group.WORLD
        if world > 1:
            for owner in range(world):
                singleton = dist.new_group([owner])
                if rank == owner:
                    ep_group = singleton
        factory, data_gen, transform, loss_fn, _ = model_zoo["transformers_qwen3_moe_for_causal_lm"]
        reference = factory().to(dtype=torch.bfloat16).train()
        initial = {name: value.detach().clone() for name, value in reference.state_dict().items()}
        reference = reference.to(device)
        reference_opt = torch.optim.SGD(reference.parameters(), lr=0.1)
        backend = "npu" if device_type == "npu" else "torch"
        booster = Booster(plugin=TorchDDPPlugin())

        def build():
            model = make_working_model(factory, initial, device, lazy=feature == "lazy")
            old_block = model.model.layers[0].mlp
            router, gate_up, down = old_block.gate, old_block.experts.gate_up_proj, old_block.experts.down_proj
            model, _ = ShardFormer(
                ShardConfig(enable_tensor_parallelism=False, ep_group=ep_group, extra_kwargs={"moe_backend": backend})
            ).optimize(model)
            model, optimizer, _, _, _ = booster.boost(model, torch.optim.SGD(model.parameters(), lr=0.1))
            assert isinstance(model.module, torch.nn.parallel.DistributedDataParallel)
            assert dist.get_world_size(model.module.process_group) == world
            block = model.unwrap().model.layers[0].mlp
            layer = block.experts
            assert isinstance(layer, EPMoELayer)
            assert layer.ep_size == 1 and layer.ep_group is ep_group
            assert layer.backend == backend and layer.combine_mode == "hf_eager"
            assert isinstance(layer.experts, NPUExperts if device_type == "npu" else GroupedMMExperts)
            assert router is block.gate and gate_up is layer.gate_up_proj and down is layer.down_proj
            assert all(p.dtype == torch.bfloat16 for p in model.parameters())
            return model, optimizer

        model, optimizer = build()
        bare = model.unwrap()
        layer = bare.model.layers[0].mlp.experts
        record.update(
            backend=backend,
            experts=type(layer.experts).__name__,
            ep=layer.ep_size,
            reducer=str(dist.get_backend(model.module.process_group)),
            combine=layer.combine_mode,
        )
        if feature == "checkpointing":
            enable_gradient_checkpointing(bare)
        calls = Counter()

        def observe_experts(module, inputs):
            calls["forwards"] += 1

        layer.register_forward_pre_hook(observe_experts)
        params = dict(bare.named_parameters())
        targets = dict(reference.named_parameters())
        assert params.keys() == targets.keys()
        for step in range(2):
            optimizer.zero_grad()
            batches = []
            for sample_rank in range(world):
                batch = {name: value.to(device) for name, value in data_gen().items()}
                ids = (batch["input_ids"] + sample_rank * 13 + step * 7 - 1) % 127 + 1
                batch.update(input_ids=ids, labels=ids.clone())
                batches.append(batch)
            losses, local_grads = _hf_step(reference, batches, transform, loss_fn)
            result = dict(step=step, input_ids=batches[rank]["input_ids"].tolist(), loss={}, gradients={}, weights={})
            record["steps"].append(result)
            before_forward = calls["forwards"]
            previous_kernels = layer.experts.kernel_calls.copy() if device_type == "npu" else {}
            loss = loss_fn(transform(model(**batches[rank])))
            result["expert_forwards"] = calls["forwards"] - before_forward
            assert result["expert_forwards"] > 0
            result.update(local_loss=loss.item(), hf_loss=losses[rank].item())
            _compare(loss, losses[rank], "loss", result["loss"])
            before = calls["forwards"]
            booster.backward(loss, optimizer)
            result["expert_recomputations"] = calls["forwards"] - before
            if feature == "checkpointing":
                assert result["expert_recomputations"] > 0
            if device_type == "npu":
                result["gmm_calls"] = {
                    key: layer.experts.kernel_calls[key] - previous_kernels.get(key, 0)
                    for key in ("forward", "backward_input", "backward_weight")
                }
                assert all(count > 0 for count in result["gmm_calls"].values())
            for name, param in params.items():
                expected = targets[name].grad
                assert (param.grad is None) == (expected is None), name
                if expected is None:
                    continue
                assert param.grad.shape == param.shape and param.grad.dtype == torch.bfloat16
                _compare(param.grad, expected, name, result["gradients"])
                if world == 2 and "witness" not in result and all(name in local for local in local_grads):
                    witness = _sync_witness(name, [local[name] for local in local_grads], expected, param.grad)
                    if witness:
                        result["witness"] = witness
            assert world == 1 or "witness" in result, "fixture cannot distinguish local gradients from the DP mean"
            old_experts = layer.gate_up_proj.detach().clone()
            optimizer.step()
            reference_opt.step()
            assert not torch.equal(old_experts, layer.gate_up_proj), "SGD did not update the active experts"
            for name, param in params.items():
                _compare(param, targets[name], name, result["weights"])
            if world == 2:
                replica = torch.cat([param.detach().flatten() for param in params.values()])
                other = replica.clone()
                dist.broadcast(other, src=0)
                assert torch.equal(replica, other), "working weights differ between DP replicas"
        if feature == "checkpoint_io":
            check_model_roundtrip(booster, model, lambda: build()[0], batches[rank], Path(run_dir) / "model.pt")
        record["passed"] = True
    finally:
        (Path(run_dir) / f"rank-{rank}.json").write_text(json.dumps(record, indent=2))
        destroy_worker_process_group()


@pytest.mark.parametrize("feature", ["baseline", "checkpointing", "lazy", "checkpoint_io"])
def test_qwen3_moe_torchddp(feature, tmp_path):
    device = os.environ.get("COLOSSAL_MOE_DDP_DEVICE")
    if not device:
        pytest.skip("set COLOSSAL_MOE_DDP_DEVICE and expose approved devices for hardware testing")
    assert device in ("npu", "cuda")
    world = int(os.environ["COLOSSAL_MOE_DDP_WORLD_SIZE"])
    assert world in (1, 2)
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    ctx = torch.multiprocessing.spawn(
        _worker, args=(world, device, feature, port, str(tmp_path)), nprocs=world, join=False
    )
    try:
        deadline = time.monotonic() + 300
        while not ctx.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail(f"TorchDDP {device}/{world}/{feature} exceeded its 300-second worker deadline")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
        for proc in ctx.processes:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
