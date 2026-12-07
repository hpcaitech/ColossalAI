"""Opt-in CUDA/NCCL acceptance tests. Merely collecting this file runs no hardware.

Enable explicitly with COLOSSAL_RUN_MOE_ZERO2_HW=1 in an approved GPU
environment. These tests are not NPU acceptance or a model-capacity benchmark.
"""

import copy
import io
import os
import socket
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.dist


def _presence(stage, microbatch, rank, ep_size):
    if stage == 0 or (stage == 3 and microbatch == 1):
        return ("expert_a", "expert_b")
    if stage == 1 and microbatch == 0 and rank % ep_size == 0:
        return ("expert_a",) if (rank // ep_size) % 2 == 0 else ("expert_b",)
    return ()


def _reference_backward(reference, stage, microbatch, world_size, ep_size, members, dtype):
    """Independent unsharded AdamW parameters; forward casts match working precision."""
    dense = reference.dense.to(dtype)
    loss = sum(dense.square().sum() * (rank + 1) / (3 * world_size) for rank in range(world_size))
    for rank in members:
        for name in _presence(stage, microbatch, rank, ep_size):
            value = getattr(reference, name).to(dtype)
            loss = loss + value.square().sum() * (rank + 1) / (ep_size * len(members))
    loss.backward()


def _assert_local_partitions(optimizer, source, reference, loss_scale):
    reference_parameters = dict(reference.named_parameters())
    group_by_id = {
        id(parameter): group_id
        for group_id, parameters in optimizer._working_param_groups.items()
        for parameter in parameters
    }
    for name, parameter in source.named_parameters():
        expected = reference_parameters[name].grad
        shards = optimizer.get_partitioned_gradients_by_param_id(group_by_id[id(parameter)], id(parameter))
        if expected is None:
            assert shards == [], f"globally unused {name} must not get an updatable partition"
            continue
        assert len(shards) == 1, f"active {name} must have exactly one local gradient partition"
        store = optimizer.pid_to_grad_store[id(parameter)]
        padding = (-parameter.numel()) % store.world_size
        padded = torch.nn.functional.pad(expected.flatten(), (0, padding))
        expected_local = padded.chunk(store.world_size)[store.local_rank]
        assert shards[0].numel() == expected_local.numel()
        torch.testing.assert_close(shards[0].float() / loss_scale, expected_local, atol=2e-3, rtol=5e-2)


def _assert_adam_state(optimizer, source, reference, reference_optimizer, offload):
    for name, parameter in source.named_parameters():
        expected = dict(reference.named_parameters())[name]
        store = optimizer.pid_to_grad_store[id(parameter)]
        padding = (-parameter.numel()) % store.world_size
        master = optimizer.working_to_master_param[id(parameter)]
        expected_master = torch.nn.functional.pad(expected.detach().flatten(), (0, padding))
        torch.testing.assert_close(
            master.float().cpu(), expected_master.chunk(store.world_size)[store.local_rank].cpu(), atol=2e-3, rtol=5e-2
        )
        torch.testing.assert_close(parameter.float(), expected.detach(), atol=2e-3, rtol=5e-2)
        state, expected_state = optimizer.optim.state[master], reference_optimizer.state[expected]
        assert set(state) == set(expected_state)
        for key, value in expected_state.items():
            if key == "step":
                torch.testing.assert_close(state[key].cpu(), value.cpu())
            else:
                padded = torch.nn.functional.pad(value.flatten(), (0, padding))
                torch.testing.assert_close(
                    state[key].float().cpu(),
                    padded.chunk(store.world_size)[store.local_rank].cpu(),
                    atol=2e-3,
                    rtol=5e-2,
                )
                assert state[key].device.type == ("cpu" if offload else "cuda")
        assert master.dtype == torch.float32
        assert master.device.type == ("cpu" if offload else "cuda")


def _hardware_worker(rank, world_size, port, scale_name, offload, precision):
    # All heavy ColossalAI imports are behind the opt-in boundary in the parent.
    from colossalai.accelerator import set_accelerator
    from colossalai.booster import Booster
    from colossalai.booster.plugin import MoeHybridParallelPlugin
    from colossalai.shardformer.policies.base_policy import Policy
    from colossalai.tensor.moe_tensor.api import ExpertGradScale
    from tests.test_moe.test_moe_zero2_local import _adam, _ConditionalParameters

    class NoOpPolicy(Policy):
        def config_sanity_check(self):
            pass

        def preprocess(self):
            return self.model

        def module_policy(self):
            return {}

        def postprocess(self):
            return self.model

    class ConditionalModel(_ConditionalParameters):
        def forward(self, global_rank, active, expert_factor):
            return self.loss(global_rank, active, expert_factor)

    torch.cuda.set_device(rank)
    set_accelerator("cuda")
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    original_reduce_scatter = dist.reduce_scatter_tensor
    reductions = []

    def observed_reduce_scatter(output, input, *args, **kwargs):
        reductions.append((input.numel(), output.numel(), input.dtype))
        return original_reduce_scatter(output, input, *args, **kwargs)

    dist.reduce_scatter_tensor = observed_reduce_scatter
    try:
        ep_size = 1 if world_size == 2 else 2
        scale = getattr(ExpertGradScale, scale_name)
        plugin = MoeHybridParallelPlugin(
            tp_size=1,
            pp_size=1,
            ep_size=ep_size,
            zero_stage=2,
            precision=precision,
            cpu_offload=offload,
            overlap_communication=False,
            overlap_allgather=False,
            initial_scale=8,
            custom_policy=NoOpPolicy(),
        )
        assert plugin.zero_stage == 2 and plugin.zero_config["partition_grad"] is True
        native = ConditionalModel(plugin.ep_group, scale)
        booster = Booster(plugin=plugin)
        model, optimizer, _, _, _ = booster.boost(native, _adam(native))
        source = model.unwrap()
        assert optimizer._partition_grads and optimizer.grad_handles == []
        identities = [id(parameter) for parameter in source.parameters()]
        members = dist.get_process_group_ranks(plugin.mixed_moe_dp_group)
        assert len(members) >= 2, "an expert replica group of size one cannot prove gradient sharding"
        reference = ConditionalModel(plugin.ep_group, scale).cuda().float()
        reference.load_state_dict({name: value.detach().float() for name, value in source.state_dict().items()})
        reference_optimizer = _adam(reference)
        dtype = torch.float16 if precision == "fp16" else torch.bfloat16

        for stage, count in enumerate((1, 2, 1, 2)):
            optimizer.zero_grad(set_to_none=stage % 2 == 0)
            reference_optimizer.zero_grad(set_to_none=True)
            for microbatch in range(count):
                _reference_backward(reference, stage, microbatch, world_size, ep_size, members, dtype)
                active = _presence(stage, microbatch, rank, ep_size)
                loss = model(rank, active, 1 / ep_size if scale_name == "IN_FORWARD" else 1)
                if (stage + microbatch) % 2:
                    # Existing FP16 backward_by_grad expects an already scaled upstream.
                    upstream = torch.ones_like(loss) * getattr(optimizer.mixed_precision_mixin, "loss_scale", 1)
                    optimizer.backward_by_grad(loss, upstream)
                else:
                    optimizer.backward(loss)
            loss_scale = getattr(optimizer.mixed_precision_mixin, "loss_scale", 1)
            _assert_local_partitions(optimizer, source, reference, loss_scale)
            optimizer.step()
            reference_optimizer.step()
            _assert_adam_state(optimizer, source, reference, reference_optimizer, offload)
            assert [id(parameter) for parameter in source.parameters()] == identities
            assert all(parameter.grad is None for parameter in source.parameters())

            if stage == 0 and precision == "fp16":
                # Overflow must skip state/weight updates and permit a later ordinary step.
                previous_weights = copy.deepcopy(source.state_dict())
                previous_states = {
                    parameter: {key: value.detach().clone() for key, value in state.items()}
                    for parameter, state in optimizer.optim.state.items()
                }
                optimizer.zero_grad()
                loss = model(rank, ("expert_a", "expert_b"), 1) * float("inf")
                optimizer.backward(loss)
                optimizer.step()
                for name, value in source.state_dict().items():
                    torch.testing.assert_close(value, previous_weights[name], atol=0, rtol=0)
                for parameter, state in previous_states.items():
                    for key, value in state.items():
                        torch.testing.assert_close(optimizer.optim.state[parameter][key], value, atol=0, rtol=0)

            if stage == 2:
                # Targeted optimizer-format roundtrip while moments exist but experts are inactive.
                payload = io.BytesIO()
                torch.save(optimizer.state_dict(), payload)
                payload.seek(0)
                snapshot = torch.load(payload, map_location="cpu", weights_only=False)
                optimizer.optim.state.clear()
                optimizer.load_state_dict(snapshot)
        assert reductions and any(input_size > output_size for input_size, output_size, _ in reductions)
    finally:
        dist.reduce_scatter_tensor = original_reduce_scatter
        dist.destroy_process_group()


def _run_bounded(world_size, *case):
    if os.environ.get("COLOSSAL_RUN_MOE_ZERO2_HW") != "1":
        pytest.skip("real GPU training requires explicit COLOSSAL_RUN_MOE_ZERO2_HW=1")
    if torch.cuda.device_count() < world_size:
        pytest.fail(f"hardware acceptance was explicitly enabled but requires {world_size} real CUDA devices")
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    context = mp.spawn(_hardware_worker, args=(world_size, port, *case), nprocs=world_size, join=False)
    try:
        deadline = time.monotonic() + 180
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail("MoE ZeRO-2 training exceeded the 180-second worker deadline")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("scale_name", ["IN_FORWARD", "IN_REDUCTION"])
@pytest.mark.parametrize("offload", [False, True])
def test_real_moe_zero2_adamw_presence_and_restore(world_size, scale_name, offload):
    _run_bounded(world_size, scale_name, offload, "bf16")


def test_real_moe_zero2_fp16_overflow_and_reactivation():
    _run_bounded(2, "IN_REDUCTION", False, "fp16")
