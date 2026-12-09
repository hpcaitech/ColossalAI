"""Exercise the real MoE plugin and ZeRO gradient synchronization on CUDA/NCCL or NPU/HCCL."""

import faulthandler
from contextlib import nullcontext
from time import monotonic

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

import colossalai
from colossalai.accelerator import get_accelerator
from colossalai.booster import Booster
from colossalai.booster.plugin import MoeHybridParallelPlugin
from colossalai.moe import EPMoELayer, ReferenceExperts
from colossalai.shardformer.policies.base_policy import Policy
from colossalai.tensor.moe_tensor.api import ExpertGradScale
from colossalai.testing import free_port, rerun_if_address_is_in_use
from tests.kit.numerics.scenarios._distributed import destroy_worker_process_group

WORLD_SIZE = 4
NUM_EXPERTS = 4
TOP_K = 2
HIDDEN = 8
INTERMEDIATE = 8
LOCAL_TOKENS = 6
GRAD_RTOL = 5e-2


class NoOpPolicy(Policy):
    def config_sanity_check(self):
        pass

    def preprocess(self):
        return self.model

    def module_policy(self):
        return {}

    def postprocess(self):
        return self.model


class TinyMoeModel(nn.Module):
    def __init__(self, ep_group, grad_scale, empty_experts=False):
        super().__init__()
        generator = torch.Generator().manual_seed(17)
        self.router_weight = nn.Parameter(torch.randn(NUM_EXPERTS, HIDDEN, generator=generator))
        self.router_bias = nn.Parameter(torch.zeros(NUM_EXPERTS))
        # Keep CUDA's grouped matmul coverage. NPU uses native torch operations
        # so this synchronization test does not depend on the separate fused backend.
        experts = ReferenceExperts() if get_accelerator().name == "npu" else None
        self.experts = EPMoELayer(
            NUM_EXPERTS,
            HIDDEN,
            INTERMEDIATE,
            ep_group=ep_group,
            expert_grad_scale=grad_scale,
            experts=experts,
        )
        gate_up = torch.randn(NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN, generator=generator)
        down = torch.randn(NUM_EXPERTS, HIDDEN, INTERMEDIATE, generator=generator)
        self.experts.load_full_weights(gate_up, down)
        self.top_k = 1 if empty_experts else TOP_K
        if empty_experts:
            with torch.no_grad():
                self.router_weight.zero_()
                self.router_bias.copy_(torch.tensor([8.0, -8.0, -8.0, -8.0]))

    def forward(self, tokens):
        logits = F.linear(tokens, self.router_weight, self.router_bias)
        weights, idx = torch.topk(logits.softmax(-1), self.top_k, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        return self.experts(tokens, idx, weights)


def _reference(tokens, router_weight, router_bias, gate_up, down, top_k):
    logits = F.linear(tokens, router_weight, router_bias)
    weights, idx = torch.topk(logits.softmax(-1), top_k, dim=-1)
    weights = weights / weights.sum(-1, keepdim=True)
    # The shared layer combines BF16 expert outputs and routing weights in FP32.
    out = torch.zeros_like(tokens, dtype=torch.float32)
    for expert in range(NUM_EXPERTS):
        token, slot = torch.where(idx == expert)
        gate, up = F.linear(tokens[token], gate_up[expert]).chunk(2, dim=-1)
        out = out.index_add(
            0, token, F.linear(F.silu(gate) * up, down[expert]).float() * weights[token, slot, None].float()
        )
    return out.to(tokens.dtype)


def _full_reference(model, inputs, upstreams):
    params = {name: param.detach().clone().requires_grad_() for name, param in model.named_parameters()}
    for name in ("experts.gate_up_proj", "experts.down_proj"):
        local = params[name]
        shards = [torch.empty_like(local) for _ in range(dist.get_world_size(model.experts.ep_group))]
        dist.all_gather(shards, local, group=model.experts.ep_group)
        params[name] = torch.cat(shards).detach().requires_grad_()
    for tokens, upstream in zip(inputs, upstreams):
        device = params["router_weight"].device
        tokens, upstream = tokens.to(device=device, dtype=params["router_weight"].dtype), upstream.to(device)
        out = _reference(
            tokens,
            params["router_weight"],
            params["router_bias"],
            params["experts.gate_up_proj"],
            params["experts.down_proj"],
            model.top_k,
        )
        (out * upstream).sum().backward()
    return params


def _run_case(stage, grad_scale, overlap, empty_experts, ep_size):
    rank = dist.get_rank()
    plugin = MoeHybridParallelPlugin(
        tp_size=1,
        pp_size=1,
        ep_size=ep_size,
        zero_stage=stage,
        precision="bf16",
        overlap_communication=overlap,
        custom_policy=NoOpPolicy(),
    )
    assert plugin.zero_stage == stage
    assert plugin.zero_config["partition_grad"] is (stage == 2)
    assert dist.get_world_size(plugin.ep_group) == ep_size
    assert dist.get_world_size(plugin.moe_dp_group) == WORLD_SIZE // ep_size
    if overlap:
        assert plugin.zero_config["overlap_communication"] is False
    model = TinyMoeModel(plugin.ep_group, grad_scale, empty_experts=empty_experts)
    booster = Booster(plugin=plugin)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model, optimizer, _, _, _ = booster.boost(model, optimizer)
    device = get_accelerator().get_current_device()

    generator = torch.Generator().manual_seed(23)
    inputs = [torch.randn(WORLD_SIZE * LOCAL_TOKENS, HIDDEN, generator=generator) for _ in range(2)]
    upstreams = [torch.randn(WORLD_SIZE * LOCAL_TOKENS, HIDDEN, generator=generator) for _ in range(2)]
    microbatches = 1 if stage == 2 else 2
    reference = _full_reference(model.unwrap(), inputs[:microbatches], upstreams[:microbatches])

    for tokens, upstream in zip(inputs[:microbatches], upstreams[:microbatches]):
        mine = slice(rank * LOCAL_TOKENS, (rank + 1) * LOCAL_TOKENS)
        sync_context = optimizer.no_sync() if microbatches == 2 and tokens is inputs[0] else nullcontext()
        with sync_context:
            out = model(tokens[mine].to(device))
            optimizer.backward((out * upstream[mine].to(device)).sum())

    errors = []
    # Check local storage on every rank before get_param_grad performs all-gather.
    # A missing zero-valued shard must not be accepted as a correct zero gradient.
    for group_id, parameters in optimizer._working_param_groups.items():
        for param in parameters:
            store = optimizer.pid_to_grad_store[id(param)]
            shards = store.get_partitioned_gradients_by_param_id(group_id, id(param))
            count = 1 if stage == 2 else store.world_size
            size = (param.numel() + optimizer.get_param_padding_size(param)) // store.world_size
            if len(shards) != count or any(shard.numel() != size for shard in shards):
                errors.append(f"invalid gradient storage: count={len(shards)}, expected={count}, shard_size={size}")
    invalid = torch.tensor([int(bool(errors))], dtype=torch.int32, device=next(model.parameters()).device)
    dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
    assert not invalid.item(), "; ".join(errors) or "another rank has missing or invalid gradient shards"
    expected_updates = {}
    local = model.unwrap().experts.local_expert_range
    for name, param in model.unwrap().named_parameters():
        got = optimizer.get_param_grad(param)
        expected = reference[name].grad.detach().cpu().float() / WORLD_SIZE
        if name.startswith("experts."):
            expected = expected[local.start : local.stop]
        assert got is not None, f"missing gradient for {name}"
        # The independent full-model reference below checks the gradient. Use the
        # verified reduced gradient to isolate SGD's shard update and write-back.
        updated = param.detach().float().clone()
        updated.add_(got.detach().float(), alpha=-0.1)
        expected_updates[name] = updated.to(param.dtype)
        got = got.detach().cpu().float()
        error = (got - expected).norm()
        allowance = GRAD_RTOL * expected.norm() + 1e-6
        if error > allowance:
            errors.append(
                f"{name}: relative L2={error.item() / max(expected.norm().item(), 1e-12):.4f}, "
                f"got/reference norm={got.norm().item() / max(expected.norm().item(), 1e-12):.4f}"
            )
    invalid.fill_(int(bool(errors)))
    dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
    assert (
        not invalid.item()
    ), f"stage={stage}, scale={grad_scale.value}, overlap={overlap}, empty={empty_experts}: " + (
        "; ".join(errors) or "another rank failed the independent gradient comparison"
    )
    optimizer.step()
    for name, param in model.unwrap().named_parameters():
        torch.testing.assert_close(param, expected_updates[name], rtol=0, atol=0)


CASES = [
    (1, ExpertGradScale.IN_FORWARD, False, False),
    (1, ExpertGradScale.IN_REDUCTION, False, False),
    (1, ExpertGradScale.IN_REDUCTION, True, False),
    (2, ExpertGradScale.IN_REDUCTION, False, False),
    (2, ExpertGradScale.IN_FORWARD, False, False),
    (2, ExpertGradScale.IN_FORWARD, False, True),
    (2, ExpertGradScale.IN_REDUCTION, False, True),
    (1, ExpertGradScale.IN_REDUCTION, False, True),
]


def _run_dist(rank, world_size, port, case, ep_size):
    accelerator = get_accelerator()
    accelerator.set_device(rank)
    device = accelerator.get_current_device()
    torch.empty(1, device=device)
    faulthandler.dump_traceback_later(120, repeat=True)
    try:
        colossalai.launch(
            rank=rank,
            world_size=world_size,
            host="localhost",
            port=port,
            backend=accelerator.communication_backend,
            local_rank=rank,
        )
        assert dist.get_backend() == accelerator.communication_backend
        print(
            f"START rank={rank} device={device} backend={dist.get_backend()} ep_size={ep_size} case={case}", flush=True
        )
        _run_case(*case, ep_size=ep_size)
        print(f"END rank={rank} ep_size={ep_size} case={case}", flush=True)
    finally:
        try:
            destroy_worker_process_group()
        finally:
            faulthandler.cancel_dump_traceback_later()


@pytest.mark.dist
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("ep_size", [1, 2], ids=["ep1", "ep2"])
@rerun_if_address_is_in_use()
def test_grad_sync_zero(case, ep_size):
    accelerator = get_accelerator()
    assert accelerator.name in ("cuda", "npu"), "This regression requires CUDA or NPU devices"
    assert accelerator.device_count() >= WORLD_SIZE, f"This regression requires {WORLD_SIZE} visible devices"
    context = mp.spawn(_run_dist, args=(WORLD_SIZE, free_port(), case, ep_size), nprocs=WORLD_SIZE, join=False)
    deadline = monotonic() + 180
    try:
        while monotonic() < deadline:
            if context.join(timeout=1):
                return
        raise TimeoutError(f"MoE gradient synchronization exceeded 180 seconds: ep_size={ep_size}, case={case}")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
        for process in context.processes:
            if process.is_alive():
                process.kill()
        for process in context.processes:
            process.join(timeout=5)


if __name__ == "__main__":
    for ep_size in (1, 2):
        for case in CASES:
            test_grad_sync_zero(case=case, ep_size=ep_size)
