"""Opt-in DP1/DP2 BF16 NPU and CUDA regressions for the seed-711 MoE AdamW fixture at EP=1.

Expose a single device for DP1 or a pair for DP2. Enable the corresponding runtime with
COLOSSAL_RUN_MOE_ZERO2_NPU=1 or COLOSSAL_RUN_MOE_ZERO2_CUDA=1.
Each rank writes real reduce-scatter observations to pytest's temporary folder.
This is a tiny-model regression, not the eight-card N2 acceptance benchmark.
"""

import copy
import hashlib
import json
import os
import socket
import time
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from colossalai.utils.distributed import destroy_worker_process_group
from tests.test_moe._zero_devices import (
    collective_backend,
    expert_counter,
    init_device,
    moe_backend,
    verify_experts,
    zero_accelerator,
)


def _close(actual, expected, label, atol=5e-3, *, errors=None, kind=None):
    actual, expected = actual.detach().float().cpu(), expected.detach().float().cpu()
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), label
    assert actual.shape == expected.shape, label
    if errors is not None:
        errors[kind] = max(errors.get(kind, 0.0), (actual - expected).abs().max().item())
    torch.testing.assert_close(actual, expected, atol=atol, rtol=5e-2, msg=label)


def _partition(value, local_rank, world_size=2):
    flat = value.detach().float().cpu().flatten()
    return torch.nn.functional.pad(flat, (0, (-flat.numel()) % world_size)).chunk(world_size)[local_rank]


def _boost(native, options, offload, accelerator):
    from colossalai.booster import Booster
    from colossalai.booster.plugin import MoeHybridParallelPlugin

    plugin = MoeHybridParallelPlugin(
        tp_size=1,
        pp_size=1,
        ep_size=1,
        zero_stage=2,
        precision="bf16",
        cpu_offload=offload,
        overlap_communication=False,
        overlap_allgather=False,
        zero_bucket_size_in_m=1,
    )
    plugin.shard_config.extra_kwargs["moe_backend"] = moe_backend(accelerator)
    booster = Booster(plugin=plugin)
    model, optimizer, _, _, _ = booster.boost(native, torch.optim.AdamW(native.parameters(), **options))
    return booster, model, optimizer


def _checked_backward(booster, loss, optimizer, result, accelerator):
    """Observe just this backward, including the real collectives invoked by the MoE schedule."""
    from colossalai.moe._zero2_sync import MoeZero2GradSync

    assert optimizer._partition_grads and isinstance(optimizer._moe_zero2_sync, MoeZero2GradSync)
    world = dist.get_world_size()
    reduce_scatter = dist.reduce_scatter_tensor
    buckets = result["reduce_scatter"] = []

    def observe(output, tensor, *args, **kwargs):
        outcome = reduce_scatter(output, tensor, *args, **kwargs)
        group = kwargs["group"]
        assert dist.get_backend(group) == collective_backend(accelerator) and dist.get_world_size(group) == world
        assert output.device == tensor.device and tensor.device.type == accelerator
        assert output.dtype == tensor.dtype == torch.bfloat16 and tensor.numel() == world * output.numel()
        if world == 1:
            assert torch.equal(
                output, tensor.reshape_as(output)
            ), "single-rank reduce-scatter must retain every element"
        buckets.append([tensor.numel(), output.numel(), str(tensor.dtype), str(tensor.device)])
        return outcome

    scheduler = optimizer._moe_zero2_sync
    with (
        patch.object(dist, "reduce_scatter_tensor", observe),
        patch.object(scheduler, "reduce", wraps=scheduler.reduce) as sync,
    ):
        booster.backward(loss, optimizer)
    sync.assert_called_once()
    assert buckets, "MoE ZeRO-2 backward did not reduce-scatter a gradient bucket"
    result["schedule_calls"] = sync.call_count
    result["reduce_scatter_world_size"] = world


def _checked_step(optimizer, offload, result, accelerator="npu"):
    """Check the tensors that the underlying torch AdamW actually consumes."""
    device_type = "cpu" if offload else accelerator
    working_masters = set(optimizer.working_to_master_param.values())

    def check_inputs(adam, args, kwargs):
        params = [p for group in adam.param_groups for p in group["params"]]
        assert set(params) == working_masters
        for param in params:
            assert param.grad is not None and param.device.type == device_type
            assert param.grad.device == param.device and param.grad.dtype == param.dtype == torch.float32
        result["adamw_inputs"] = dict(
            checked_params=len(params),
            shard_numel=sum(param.numel() for param in params),
            master_device=str(params[0].device),
            grad_device=str(params[0].grad.device),
            grad_dtype=str(params[0].grad.dtype),
        )

    handle = optimizer.optim.register_step_pre_hook(check_inputs)
    try:
        optimizer.step()
    finally:
        handle.remove()
    assert "adamw_inputs" in result, "the underlying AdamW did not step"


def _check_shards(params, expected, optimizer, masters, result, example_name, sample_index):
    rank = dist.get_rank()
    world = dist.get_world_size()
    groups = {id(p): gid for gid, group in optimizer._working_param_groups.items() for p in group}
    digest = hashlib.sha256()
    for name, param in sorted(params.items()):
        ref_grad = expected[name].grad
        store = optimizer.pid_to_grad_store[id(param)]
        shards = optimizer.get_partitioned_gradients_by_param_id(groups[id(param)], id(param))
        assert (
            ref_grad is not None and store.local_rank == rank and store.world_size == world and len(shards) == 1
        ), name
        shard = shards[0]
        assert shard.dtype == ref_grad.dtype == torch.bfloat16 and shard.device == param.device, name
        assert shard.numel() == (param.numel() + world - 1) // world, name
        _close(shard, _partition(ref_grad, rank, world), f"gradient/{name}", errors=result["errors"], kind="grad")
        digest.update(shard.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        masters[name].grad = ref_grad.detach().float().cpu().clone()
        if name == example_name:
            if sample_index is None:
                sample_index = int(shard.abs().argmax())
                assert shard[sample_index].item() != 0
            start = rank * shard.numel()
            index = start + sample_index
            result["example"] = dict(
                name=name,
                shape=list(param.shape),
                partition_rank=rank,
                start=start,
                stop=min(start + shard.numel(), param.numel()),
                global_index=index,
                grad_sample=shard[sample_index].item(),
                hf_grad_sample=ref_grad.flatten()[index].item(),
                master_before=optimizer.working_to_master_param[id(param)][sample_index].item(),
            )
            result.update(gradient_device=str(shard.device), gradient_dtype=str(shard.dtype))
    result.update(
        checked_params=len(params),
        working_numel=sum(p.numel() for p in params.values()),
        gradient_parts_per_rank=1,
        gradient_owner=rank,
        gradients_sha256=digest.hexdigest(),
    )
    return sample_index


def _check_updates(params, optimizer, masters, ref_optimizer, offload, result, accelerator):
    rank = dist.get_rank()
    world = dist.get_world_size()
    device_type = "cpu" if offload else accelerator
    digests = {kind: hashlib.sha256() for kind in ("weights", "master", "exp_avg", "exp_avg_sq")}
    for name, param in sorted(params.items()):
        master = optimizer.working_to_master_param[id(param)]
        state = optimizer.optim.state[master]
        expected, expected_state = masters[name], ref_optimizer.state[masters[name]]
        assert master.device.type == device_type and master.dtype == torch.float32, name
        assert param.dtype == torch.bfloat16 and param.grad is None, name
        assert master.shape == ((param.numel() + world - 1) // world,), name
        _close(master, _partition(expected, rank, world), name, 2e-3, errors=result["errors"], kind="master")
        _close(param, expected.to(torch.bfloat16), name, 2e-3, errors=result["errors"], kind="working")
        for kind, value in (("weights", param), ("master", master)):
            digests[kind].update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        assert set(state) == set(expected_state) and state["step"].item() == result["step"]
        for key in ("exp_avg", "exp_avg_sq"):
            moment = state[key]
            digests[key].update(moment.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            assert moment.device == master.device and moment.dtype == torch.float32 and moment.shape == master.shape
            _close(moment, _partition(expected_state[key], rank, world), name, errors=result["errors"], kind=key)
        if name == result["example"]["name"]:
            sample = result["example"]
            i = sample["global_index"] - sample["start"]
            sample.update(
                master_numel=master.numel(),
                exp_avg_numel=state["exp_avg"].numel(),
                exp_avg_sq_numel=state["exp_avg_sq"].numel(),
                master_sample=master[i].item(),
                exp_avg_sample=state["exp_avg"][i].item(),
                exp_avg_sq_sample=state["exp_avg_sq"][i].item(),
                step=int(state["step"].item()),
            )
            result.update(
                master_device=str(master.device),
                master_dtype=str(master.dtype),
                moments_device=str(state["exp_avg"].device),
                moments_dtype=str(state["exp_avg"].dtype),
            )
    result.update({kind + "_sha256": digest.hexdigest() for kind, digest in digests.items()})


def _worker(rank, port, offload, evidence, feature, world, accelerator):
    os.environ.update(LOCAL_RANK=str(rank), RANK=str(rank), WORLD_SIZE=str(world))
    device = init_device(accelerator, rank, world)

    from colossalai.booster.plugin.moe_hybrid_parallel_plugin import MoeHybridParallelZeroOptimizer
    from colossalai.moe import EPMoELayer
    from colossalai.moe._zero2_sync import MoeZero2GradSync
    from tests.kit.model_zoo import model_zoo
    from tests.test_moe._torchddp_features import enable_gradient_checkpointing, make_working_model
    from tests.test_moe._zero1_features import (
        assert_zero1_state_equal,
        check_model_roundtrip,
        check_optimizer_roundtrip,
    )

    torch.manual_seed(711)
    dist.init_process_group(
        collective_backend(accelerator),
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=3),
    )
    record = dict(
        rank=rank,
        world=world,
        cpu_offload=offload,
        feature=feature,
        passed=False,
        steps=[],
        measurements=[],
        reduce_scatter=[],
    )
    try:
        factory, data_gen, transform, loss_fn, _ = model_zoo["transformers_qwen3_moe_for_causal_lm"]
        native = factory().to(device=device, dtype=torch.bfloat16).train()
        assert native.config._experts_implementation == "eager"
        reference = copy.deepcopy(native)
        if feature == "lazy":
            initial = {name: value.detach().cpu().clone() for name, value in reference.state_dict().items()}
            record["lazy"] = {}
            native = make_working_model(factory, initial, device, lazy=True, evidence=record["lazy"])
            assert native.state_dict().keys() == initial.keys()
            for name, value in native.state_dict().items():
                torch.testing.assert_close(value.cpu(), initial[name], atol=0, rtol=0, msg=name)
            record["lazy"]["initial_tensors_checked"] = len(initial)
        identities = dict(native.named_parameters())
        expected = dict(reference.named_parameters())
        masters = {name: torch.nn.Parameter(p.detach().float().cpu().clone()) for name, p in expected.items()}
        options = dict(lr=0.001, betas=(0.8, 0.95), eps=1e-6, weight_decay=0.03, foreach=False, fused=False)
        reference_optimizer = torch.optim.AdamW(masters.values(), **options)
        booster, model, optimizer = _boost(native, options, offload, accelerator)
        plugin = booster.plugin
        source = model.unwrap()
        params = dict(source.named_parameters())
        layer = source.model.layers[0].mlp.experts
        assert plugin.zero_stage == 2 and isinstance(optimizer, MoeHybridParallelZeroOptimizer)
        assert type(optimizer.optim) is torch.optim.AdamW
        assert optimizer._partition_grads and optimizer._cpu_offload is offload and optimizer.grad_handles == []
        assert isinstance(optimizer._moe_zero2_sync, MoeZero2GradSync)
        assert dist.get_world_size(plugin.mixed_dp_group) == dist.get_world_size(plugin.mixed_moe_dp_group) == world
        assert dist.get_world_size(plugin.ep_group) == layer.ep_size == 1
        assert isinstance(layer, EPMoELayer)
        verify_experts(layer, accelerator)
        assert layer.backend == moe_backend(accelerator)
        assert layer.combine_mode == layer.dispatcher.combine_mode == "hf_eager"
        assert params.keys() == identities.keys() == expected.keys() and all(
            p is identities[n] for n, p in params.items()
        )
        record.update(
            stage=plugin.zero_stage,
            dp=dist.get_world_size(plugin.mixed_dp_group),
            ep=layer.ep_size,
            device=str(device),
            collective=str(dist.get_backend(plugin.mixed_dp_group)),
            backend=layer.backend,
            optimizer=type(optimizer).__qualname__,
            sync=type(optimizer._moe_zero2_sync).__qualname__,
            combine_mode=layer.combine_mode,
            adamw=options,
        )
        if feature == "checkpointing":
            enable_gradient_checkpointing(source)

        counts = expert_counter(layer, accelerator)
        example_name = next(n for n, p in params.items() if p is layer.down_proj)
        sample_index = None
        restored = None
        for step in (1, 2, 3):
            optimizer.zero_grad()
            reference.zero_grad(set_to_none=True)
            reference_optimizer.zero_grad(set_to_none=True)
            batches, reference_losses = [], []
            for owner in range(world):
                data = data_gen()
                ids = ((data["input_ids"] + owner * 13 + (step - 1) * 7 - 1) % 127) + 1
                batches.append(
                    dict(
                        input_ids=ids.to(device),
                        labels=ids.to(device),
                        attention_mask=data["attention_mask"].to(device),
                    )
                )
                ref_loss = loss_fn(transform(reference(**batches[-1])))
                reference_losses.append(ref_loss.detach())
                (ref_loss / world).backward()  # Independent full gradient over this run's rank batches.
            if world == 2:
                assert not torch.equal(batches[0]["input_ids"], batches[1]["input_ids"])
            batch = batches[rank]
            result = dict(step=step, local_batch=batch["input_ids"].tolist(), errors={})
            record["measurements"].append(result)
            before = counts()
            loss = loss_fn(transform(model(**batch)))
            result.update(loss=loss.item(), hf_loss=reference_losses[rank].item())
            _close(loss, reference_losses[rank], f"loss step={step}", errors=result["errors"], kind="loss")
            forwards_before_backward = counts()["forward"]
            assert forwards_before_backward > before.get("forward", 0), "MoE experts did not run in forward"
            _checked_backward(booster, loss, optimizer, result, accelerator)
            after = counts()
            recomputes = after["forward"] - forwards_before_backward
            assert (recomputes > 0) if feature == "checkpointing" else (recomputes == 0)
            if accelerator == "npu":
                result["gmm_forwards_during_backward"] = recomputes
                result["gmm_calls"] = {k: v - before.get(k, 0) for k, v in after.items()}
                assert result["gmm_calls"] == {"forward": 2 + recomputes, "backward_input": 2, "backward_weight": 2}
            else:
                result["expert_forwards"] = forwards_before_backward - before.get("forward", 0)
                result["expert_recomputations"] = recomputes
            record["reduce_scatter"].extend(result["reduce_scatter"])
            sample_index = _check_shards(params, expected, optimizer, masters, result, example_name, sample_index)
            _checked_step(optimizer, offload, result, accelerator)
            reference_optimizer.step()
            getattr(torch, accelerator).synchronize()
            _check_updates(params, optimizer, masters, reference_optimizer, offload, result, accelerator)
            if step == 2 and feature == "checkpoint_io":

                def fresh():
                    fresh_native = factory().to(device=device, dtype=torch.bfloat16).train()
                    return _boost(fresh_native, options, offload, accelerator)

                record["checkpoint"] = {
                    "optimizer_parameter_ids": {
                        name: optimizer.param_info["param2id"][id(p)] for name, p in params.items()
                    }
                }
                restored = check_model_roundtrip(booster, model, fresh, batch, Path(evidence), record["checkpoint"])
                check_optimizer_roundtrip(booster, model, optimizer, restored, Path(evidence), record["checkpoint"])
            if step == 3 and restored is not None:
                new_booster, new_model, new_optimizer = restored
                assert new_optimizer._cpu_offload is offload
                new_model.train()
                new_optimizer.zero_grad()
                continued = record["continuation"] = dict(step=step, errors={})
                new_loss = loss_fn(transform(new_model(**batch)))
                continued["loss"] = new_loss.item()
                torch.testing.assert_close(new_loss, loss.detach(), atol=0, rtol=0)
                _checked_backward(new_booster, new_loss, new_optimizer, continued, accelerator)
                new_params = dict(new_model.unwrap().named_parameters())
                _check_shards(new_params, expected, new_optimizer, masters, continued, example_name, sample_index)
                assert continued["gradients_sha256"] == result["gradients_sha256"]
                _checked_step(new_optimizer, offload, continued, accelerator)
                _check_updates(new_params, new_optimizer, masters, reference_optimizer, offload, continued, accelerator)
                assert_zero1_state_equal(model, optimizer, new_model, new_optimizer, continued)
            # Advance the reference solely from its independently updated FP32 masters.
            with torch.no_grad():
                for name, p in expected.items():
                    p.copy_(masters[name].to(device=device, dtype=torch.bfloat16))
            record["steps"].append(step - 1)
        record["passed"] = True
    finally:
        Path(evidence, f"rank{rank}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        destroy_worker_process_group()


def _skip_dp1_for_two_visible_npus(accelerator="npu"):
    if accelerator == "cuda":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    else:
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES") or os.environ.get("ASCEND_VISIBLE_DEVICES", "")
    cards = [card.strip() for card in visible.split(",")]
    if (
        len(cards) == 2
        and len(set(cards)) == 2
        and all(card.isdecimal() or (accelerator == "cuda" and card.startswith("GPU-")) for card in cards)
    ):
        pytest.skip(f"DP1 requires one visible {accelerator} device; this run explicitly selected a pair")


def _launch(tmp_path, offload, feature, world=2):
    accelerator = zero_accelerator(2)
    if os.environ.get(f"COLOSSAL_RUN_MOE_ZERO2_{accelerator.upper()}") != "1":
        pytest.skip(f"enable COLOSSAL_RUN_MOE_ZERO2_NPU or COLOSSAL_RUN_MOE_ZERO2_CUDA and expose {world} device(s)")
    if world == 1:
        _skip_dp1_for_two_visible_npus(accelerator)
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    context = torch.multiprocessing.spawn(
        _worker, args=(port, offload, str(tmp_path), feature, world, accelerator), nprocs=world, join=False
    )
    try:
        deadline = time.monotonic() + 300
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail(f"{world}-rank {accelerator} regression exceeded the 300-second worker deadline")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


@pytest.mark.parametrize("offload", [False, True])
def test_qwen3_moe_zero2_bf16_adamw_free_trajectory(offload, tmp_path):
    _launch(tmp_path, offload, "baseline")


@pytest.mark.parametrize("feature", ["checkpointing", "lazy", "checkpoint_io"])
def test_qwen3_moe_zero2_features(feature, tmp_path):
    _launch(tmp_path, True, feature)


@pytest.mark.parametrize("feature", ["baseline", "checkpointing", "lazy", "checkpoint_io"])
def test_qwen3_moe_zero2_dp1(feature, tmp_path):
    _launch(tmp_path, True, feature, world=1)
