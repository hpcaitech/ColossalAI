"""Test ZeRO-1 gradient replication and AdamW partitioning against HF on NPU and CUDA.

Expose the devices required by the pytest node and enable exactly one of
COLOSSAL_RUN_MOE_ZERO1_NPU or COLOSSAL_RUN_MOE_ZERO1_CUDA. A fresh pytest
--basetemp directory retains the per-rank numerical evidence.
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
from tests.test_moe._torchddp_features import enable_gradient_checkpointing, make_working_model
from tests.test_moe._zero_devices import (
    collective_backend,
    expert_counter,
    init_device,
    moe_backend,
    verify_experts,
    zero_accelerator,
)
from tests.test_moe.test_npu_qwen3_moe_zero2 import _checked_step, _partition
from tests.test_moe.test_qwen3_moe_torchddp import _hf_step, _sync_witness


def _compare(actual, expected, label, errors, kind):
    actual = actual.detach().float().cpu()
    expected = expected.detach().float().cpu()
    assert actual.shape == expected.shape, label
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), label
    errors[kind] = max(errors.get(kind, 0.0), (actual - expected).abs().max().item())
    atol = 2e-3 if kind in ("master", "working") else 5e-3
    torch.testing.assert_close(actual, expected, atol=atol, rtol=5e-2, msg=lambda msg: f"{label}: {msg}")


def _backward_with_collective_checks(booster, loss, optimizer, buckets):
    all_reduce = dist.all_reduce
    world = dist.get_world_size()

    def observe(tensor, *args, **kwargs):
        outcome = all_reduce(tensor, *args, **kwargs)
        if tensor.dtype == torch.bfloat16 and tensor.device == loss.device:
            group = kwargs.get("group")
            assert dist.get_world_size(group) == world
            assert dist.get_backend(group) == collective_backend(loss.device.type)
            buckets.append(tensor.numel())
        return outcome

    with (
        patch.object(dist, "all_reduce", observe),
        patch.object(dist, "reduce_scatter_tensor", wraps=dist.reduce_scatter_tensor) as reduce_scatter,
    ):
        booster.backward(loss, optimizer)
    reduce_scatter.assert_not_called()
    assert buckets, f"expected a BF16 gradient bucket to be all-reduced over {dist.get_backend()}"


def _check_replicated_gradients(params, expected, optimizer, group_ids, local_grads, device, result):
    """Inspect every gradient slice retained on this rank before the AdamW step."""
    world = dist.get_world_size()
    gradient_numel = 0
    gradient_digest = hashlib.sha256()
    for name, param in sorted(params.items()):
        ref_grad = expected[name].grad
        store = optimizer.pid_to_grad_store[id(param)]
        parts = optimizer.get_partitioned_gradients_by_param_id(group_ids[id(param)], id(param))
        assert ref_grad is not None and store.local_rank == dist.get_rank(), name
        assert store.world_size == len(parts) == world, name
        assert all(part.dtype == torch.bfloat16 and part.device == device for part in parts), name
        for owner, part in enumerate(parts):
            _compare(part, _partition(ref_grad, owner, world), name, result["errors"], "grad")
            gradient_numel += part.numel()
            gradient_digest.update(part.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        if world == 2 and "witness" not in result and all(name in gradients for gradients in local_grads):
            full_grad = torch.cat(parts)[: param.numel()]
            witness = _sync_witness(name, [gradients[name] for gradients in local_grads], ref_grad, full_grad)
            if witness:
                result["witness"] = witness
    if world == 2:
        assert "witness" in result, "expected a coordinate where either unsynchronized local gradient would fail"
    result.update(
        checked_params=len(params),
        gradient_parts_per_rank=world,
        gradient_numel=gradient_numel,
        grad_device=str(device),
        gradients_sha256=gradient_digest.hexdigest(),
    )


def _expert_gradient_sample(name, param, optimizer, group_id, local_grads, sample_index):
    rank = dist.get_rank()
    shard = optimizer.get_partitioned_gradients_by_param_id(group_id, id(param))[rank]
    if sample_index is None:
        sample_index = int(shard.abs().argmax())
        assert shard[sample_index].item() != 0, "expected a nonzero initial expert gradient"
    start = rank * shard.numel()
    index = start + sample_index
    return sample_index, dict(
        name=name,
        shape=list(param.shape),
        partition_rank=rank,
        start=start,
        stop=min(start + shard.numel(), param.numel()),
        global_index=index,
        grad_sample=shard[sample_index].item(),
        local_inputs=[gradients[name].flatten()[index].item() for gradients in local_grads],
        master_before=optimizer.working_to_master_param[id(param)][sample_index].item(),
    )


def _check_adamw_update(params, optimizer, ref_masters, ref_optimizer, device, result):
    rank = dist.get_rank()
    world = dist.get_world_size()
    master_numel = 0
    digests = {key: hashlib.sha256() for key in ("master", "exp_avg", "exp_avg_sq", "working_sorted")}
    for name, param in sorted(params.items()):
        master = optimizer.working_to_master_param[id(param)]
        state = optimizer.optim.state[master]
        ref_master = ref_masters[name]
        assert master.device == device and master.dtype == torch.float32
        assert master.shape == ((param.numel() + world - 1) // world,) and param.dtype == torch.bfloat16
        master_numel += master.numel()
        assert state["step"].item() == result["step"]
        _compare(master, _partition(ref_master, rank, world), name, result["errors"], "master")
        _compare(param, ref_master.to(torch.bfloat16), name, result["errors"], "working")
        for key in ("exp_avg", "exp_avg_sq"):
            moment = state[key]
            assert moment.shape == master.shape and moment.device == device and moment.dtype == torch.float32
            _compare(moment, _partition(ref_optimizer.state[ref_master][key], rank, world), name, result["errors"], key)
        for key, value in (
            ("master", master),
            ("exp_avg", state["exp_avg"]),
            ("exp_avg_sq", state["exp_avg_sq"]),
            ("working_sorted", param),
        ):
            digests[key].update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())

    result.update({key + "_sha256": digest.hexdigest() for key, digest in digests.items()})
    result.update(master_numel=master_numel, master_device=str(device), moments_device=str(device))

    example = result["example"]
    master = optimizer.working_to_master_param[id(params[example["name"]])]
    state = optimizer.optim.state[master]
    index = example["global_index"] - example["start"]
    example.update(
        master_numel=master.numel(),
        exp_avg_numel=state["exp_avg"].numel(),
        exp_avg_sq_numel=state["exp_avg_sq"].numel(),
        step=int(state["step"].item()),
        master_sample=master[index].item(),
        exp_avg_sample=state["exp_avg"][index].item(),
        exp_avg_sq_sample=state["exp_avg_sq"][index].item(),
    )


def _check_replica_weights(params, dp):
    weights = torch.cat([p.detach().flatten() for p in params.values()])
    replica = weights.clone()
    dist.broadcast(replica, src=0, group=dp)
    assert torch.equal(weights, replica)
    return hashlib.sha256(weights.cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def _boost_zero1(native, options, backend):
    from colossalai.booster import Booster
    from colossalai.booster.plugin import MoeHybridParallelPlugin

    plugin = MoeHybridParallelPlugin(
        tp_size=1,
        pp_size=1,
        ep_size=1,
        zero_stage=1,
        precision="bf16",
        cpu_offload=False,
        overlap_communication=False,
        overlap_allgather=False,
        zero_bucket_size_in_m=1,
    )
    plugin.shard_config.extra_kwargs["moe_backend"] = backend
    booster = Booster(plugin=plugin)
    model, optimizer, _, _, _ = booster.boost(native, torch.optim.AdamW(native.parameters(), **options))
    return booster, model, optimizer


def _worker(rank, port, run_dir, feature, world):
    os.environ.update(LOCAL_RANK=str(rank), RANK=str(rank), WORLD_SIZE=str(world))
    accelerator = zero_accelerator(1)
    device = init_device(accelerator, rank, world)
    backend = moe_backend(accelerator)

    from colossalai.booster.plugin.moe_hybrid_parallel_plugin import MoeHybridParallelZeroOptimizer
    from colossalai.moe import EPMoELayer
    from tests.kit.model_zoo import model_zoo

    torch.manual_seed(711)
    dist.init_process_group(
        collective_backend(accelerator),
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=3),
    )
    options = dict(lr=0.001, betas=(0.8, 0.95), eps=1e-6, weight_decay=0.03, foreach=False, fused=False)
    record = dict(
        rank=rank,
        world=dist.get_world_size(),
        device=str(device),
        adamw=options,
        feature=feature,
        steps=[],
        passed=False,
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
        reference_optimizer = torch.optim.AdamW(masters.values(), **options)
        booster, model, optimizer = _boost_zero1(native, options, backend)
        plugin = booster.plugin
        dp = plugin.mixed_dp_group
        params = dict(model.unwrap().named_parameters())
        layer = model.unwrap().model.layers[0].mlp.experts
        assert plugin.zero_stage == 1 and isinstance(optimizer, MoeHybridParallelZeroOptimizer)
        assert (
            not optimizer._partition_grads and not optimizer._cpu_offload and not hasattr(optimizer, "_moe_zero2_sync")
        )
        assert type(optimizer.optim) is torch.optim.AdamW
        assert dist.get_world_size(dp) == dist.get_world_size(plugin.mixed_moe_dp_group) == world
        assert dist.get_world_size(plugin.ep_group) == layer.ep_size == 1
        assert isinstance(layer, EPMoELayer)
        verify_experts(layer, accelerator)
        assert layer.backend == backend and layer.combine_mode == "hf_eager"
        assert params.keys() == expected.keys() and all(p is identities[n] for n, p in params.items())
        record.update(
            stage=plugin.zero_stage,
            dp=dist.get_world_size(dp),
            ep=layer.ep_size,
            backend=layer.backend,
            experts=type(layer.experts).__name__,
            collective=str(dist.get_backend(dp)),
            cpu_offload=optimizer._cpu_offload,
            combine=layer.combine_mode,
            optimizer=type(optimizer.optim).__name__,
        )
        group_ids = {id(p): gid for gid, group in optimizer._working_param_groups.items() for p in group}
        example_name = next(n for n, p in params.items() if p is layer.down_proj)
        if feature == "checkpointing":
            enable_gradient_checkpointing(model.unwrap())
        read_calls = expert_counter(layer, accelerator)
        restored = None
        resume_optimizer = feature == "optimizer_resume" or (world == 1 and feature == "checkpoint_io")
        sample_index = None
        for step in (1, 2, 3):
            optimizer.zero_grad()
            batches = []
            for owner in range(world):
                batch = {name: value.to(device) for name, value in data_gen().items()}
                ids = (batch["input_ids"] + owner * 13 + (step - 1) * 7 - 1) % 127 + 1
                batch.update(input_ids=ids, labels=ids.clone())
                batches.append(batch)
            if world == 2:
                assert not torch.equal(batches[0]["input_ids"], batches[1]["input_ids"])
            losses, local = _hf_step(reference, batches, transform, loss_fn)
            result = dict(step=step, local_batch=batches[rank]["input_ids"].tolist(), errors={}, all_reduce=[])
            record["steps"].append(result)
            calls_before = read_calls()
            loss = loss_fn(transform(model(**batches[rank])))
            result.update(loss=loss.item(), hf_loss=losses[rank].item())
            _compare(loss, losses[rank], "loss", result["errors"], "loss")
            forward_calls = read_calls()["forward"]
            assert forward_calls > calls_before.get("forward", 0), "MoE expert forward did not run"
            _backward_with_collective_checks(booster, loss, optimizer, result["all_reduce"])
            calls_after = read_calls()
            recomputes = calls_after["forward"] - forward_calls
            if feature == "checkpointing":
                assert recomputes > 0, "MoE experts were not recomputed in backward"
            else:
                assert recomputes == 0
            if accelerator == "npu":
                result["gmm_forwards_during_backward"] = recomputes
                result["gmm_calls"] = {k: v - calls_before.get(k, 0) for k, v in calls_after.items()}
                assert all(result["gmm_calls"][k] > 0 for k in ("forward", "backward_input", "backward_weight"))
            else:
                result["expert_forwards"] = forward_calls - calls_before.get("forward", 0)
                result["expert_recomputations"] = recomputes
            _check_replicated_gradients(params, expected, optimizer, group_ids, local, device, result)
            sample_index, result["example"] = _expert_gradient_sample(
                example_name, layer.down_proj, optimizer, group_ids[id(layer.down_proj)], local, sample_index
            )

            old_experts = layer.down_proj.detach().clone()
            for name, parameter in expected.items():
                masters[name].grad = parameter.grad.detach().float().cpu().clone()
            _checked_step(optimizer, False, result, device.type)
            reference_optimizer.step()
            assert not torch.equal(old_experts, layer.down_proj), "expert weights did not update"
            _check_adamw_update(params, optimizer, masters, reference_optimizer, device, result)
            # Preserve the existing DP2 digest order; DP1 matches the name-sorted ZeRO-2 evidence.
            result["weights_sha256"] = (
                _check_replica_weights(params, dp) if world == 2 else result["working_sorted_sha256"]
            )
            with torch.no_grad():
                for name, p in expected.items():
                    p.copy_(masters[name].to(device=device, dtype=torch.bfloat16))
            if step == 2 and feature in ("checkpoint_io", "optimizer_resume"):
                from tests.test_moe._zero1_features import check_model_roundtrip

                def fresh():
                    return _boost_zero1(factory().to(device=device, dtype=torch.bfloat16).train(), options, backend)

                record["checkpoint"] = {
                    "optimizer_parameter_ids": {
                        name: optimizer.param_info["param2id"][id(p)] for name, p in params.items()
                    }
                }
                restored = check_model_roundtrip(
                    booster, model, fresh, batches[rank], Path(run_dir), record["checkpoint"]
                )
                if resume_optimizer:
                    from tests.test_moe._zero1_features import check_optimizer_roundtrip

                    check_optimizer_roundtrip(booster, model, optimizer, restored, Path(run_dir), record["checkpoint"])
            if step == 3 and resume_optimizer:
                from tests.test_moe._zero1_features import assert_zero1_state_equal

                new_booster, new_model, new_optimizer = restored
                new_model.train()
                new_optimizer.zero_grad()
                new_loss = loss_fn(transform(new_model(**batches[rank])))
                continued = record["continuation"] = {
                    "step": step,
                    "loss": new_loss.item(),
                    "uninterrupted_loss": loss.item(),
                    "loss_abs_diff": (new_loss.detach() - loss.detach()).abs().item(),
                    "errors": {},
                    "all_reduce": [],
                }
                # Recomputed loss reductions can differ by one FP32 ULP. Check the
                # same HF reference; exact resume is checked by gradients and state below.
                _compare(new_loss, losses[rank], "resumed loss", continued["errors"], "loss")
                _backward_with_collective_checks(new_booster, new_loss, new_optimizer, continued["all_reduce"])
                new_params = dict(new_model.unwrap().named_parameters())
                new_groups = {id(p): gid for gid, group in new_optimizer._working_param_groups.items() for p in group}
                _check_replicated_gradients(new_params, expected, new_optimizer, new_groups, local, device, continued)
                assert continued["gradients_sha256"] == result["gradients_sha256"]
                expert = new_params[example_name]
                _, continued["example"] = _expert_gradient_sample(
                    example_name, expert, new_optimizer, new_groups[id(expert)], local, sample_index
                )
                _checked_step(new_optimizer, False, continued, device.type)
                _check_adamw_update(new_params, new_optimizer, masters, reference_optimizer, device, continued)
                continued["weights_sha256"] = (
                    _check_replica_weights(new_params, dp) if world == 2 else continued["working_sorted_sha256"]
                )
                assert_zero1_state_equal(model, optimizer, new_model, new_optimizer, continued)
        record["passed"] = True
    finally:
        (Path(run_dir) / f"rank-{rank}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        destroy_worker_process_group()


def _launch(tmp_path, feature, world=2):
    if not any(os.environ.get("COLOSSAL_RUN_MOE_ZERO1_" + name) == "1" for name in ("NPU", "CUDA")):
        pytest.skip("enable COLOSSAL_RUN_MOE_ZERO1_NPU or COLOSSAL_RUN_MOE_ZERO1_CUDA and expose the required devices")
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    ctx = torch.multiprocessing.spawn(_worker, args=(port, str(tmp_path), feature, world), nprocs=world, join=False)
    try:
        deadline = time.monotonic() + 300
        while not ctx.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail(f"{world}-rank ZeRO-1 training exceeded 300 seconds")
    finally:
        for process in ctx.processes:
            if process.is_alive():
                process.terminate()
        for process in ctx.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


def test_qwen3_moe_zero1_adamw_dp2(tmp_path):
    _launch(tmp_path, "baseline")


@pytest.mark.parametrize("feature", ["checkpointing", "lazy", "checkpoint_io", "optimizer_resume"])
def test_qwen3_moe_zero1_features(feature, tmp_path):
    _launch(tmp_path, feature)


@pytest.mark.parametrize("feature", ["baseline", "checkpointing", "lazy", "checkpoint_io"])
def test_qwen3_moe_zero1_dp1(feature, tmp_path):
    _launch(tmp_path, feature, world=1)
