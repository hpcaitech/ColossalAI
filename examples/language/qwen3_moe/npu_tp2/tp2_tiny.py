"""Verify a real TP2/EP1 MoE ZeRO-2 CPU AdamW step against an independent HF eager model."""

import argparse
import copy
import datetime
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from colossalai.accelerator import set_accelerator
from colossalai.booster import Booster
from colossalai.booster.plugin import MoeHybridParallelPlugin
from colossalai.booster.plugin.moe_hybrid_parallel_plugin import MoeHybridParallelZeroOptimizer
from colossalai.moe import EPMoELayer, NPUExperts
from colossalai.moe.npu_dispatcher import NPUAllToAllDispatcher
from colossalai.utils.distributed import destroy_worker_process_group


def grad_partition(full, store):
    flat = full.reshape(-1)
    return F.pad(flat, (0, -flat.numel() % store.world_size)).chunk(store.world_size)[store.local_rank]


def run(log):
    world = dist.get_world_size()
    rank = dist.get_rank()
    assert world in (2, 4, 8) and int(os.environ["LOCAL_WORLD_SIZE"]) == world
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(711)
    cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        mlp_only_layers=[1],
        max_position_embeddings=64,
        use_cache=False,
        attention_dropout=0.0,
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        experts_implementation="eager",
        attn_implementation="eager",
        output_router_logits=True,
    )
    native = Qwen3MoeForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).train()
    ref = copy.deepcopy(native)
    ref_params = dict(ref.named_parameters())
    ref_masters = {n: torch.nn.Parameter(p.detach().float().cpu().clone()) for n, p in ref_params.items()}
    kwargs = dict(lr=0.001, betas=(0.8, 0.95), eps=1e-6, weight_decay=0.03, foreach=False, fused=False)
    ref_opt = torch.optim.AdamW(ref_masters.values(), **kwargs)
    plugin = MoeHybridParallelPlugin(
        tp_size=2,
        pp_size=1,
        ep_size=1,
        zero_stage=2,
        precision="bf16",
        cpu_offload=True,
        overlap_communication=False,
        overlap_allgather=False,
        zero_bucket_size_in_m=1,
    )
    plugin.shard_config.extra_kwargs.update(moe_backend="npu", moe_combine_mode="hf_eager")
    booster = Booster(plugin=plugin)
    model, opt, _, _, _ = booster.boost(native, torch.optim.AdamW(native.parameters(), **kwargs))
    layer = model.unwrap().model.layers[0].mlp.experts
    assert isinstance(layer, EPMoELayer) and isinstance(layer.dispatcher, NPUAllToAllDispatcher)
    assert isinstance(layer.experts, NPUExperts) and layer.combine_mode == "hf_eager"
    assert isinstance(opt, MoeHybridParallelZeroOptimizer) and opt._partition_grads and opt._cpu_offload
    assert opt._moe_zero2_sync is not None and plugin.zero_stage == 2
    tp_members = dist.get_process_group_ranks(plugin.tp_group)
    dp_members = dist.get_process_group_ranks(plugin.mixed_dp_group)
    assert tp_members == [rank // 2 * 2, rank // 2 * 2 + 1]
    assert dp_members == list(range(rank % 2, world, 2))
    assert dist.get_process_group_ranks(plugin.mixed_moe_dp_group) == dp_members
    assert dist.get_process_group_ranks(plugin.ep_group) == [rank]
    assert layer.ep_size == 1 and list(layer.local_expert_range) == list(range(cfg.num_experts))
    tp_rank = tp_members.index(rank)
    dp_rank = dp_members.index(rank)

    def local(name, full):
        # Independent of the sharder: split gate and up separately before repacking.
        if name.endswith("experts.gate_up_proj"):
            gate, up = full.chunk(2, dim=1)
            return torch.cat((gate.chunk(2, dim=1)[tp_rank], up.chunk(2, dim=1)[tp_rank]), dim=1)
        if name.endswith("experts.down_proj"):
            return full.chunk(2, dim=2)[tp_rank]
        if name.endswith(
            (
                "embed_tokens.weight",
                "lm_head.weight",
                "q_proj.weight",
                "k_proj.weight",
                "v_proj.weight",
                "gate_proj.weight",
                "up_proj.weight",
            )
        ):
            return full.chunk(2, dim=0)[tp_rank]
        if name.endswith(("o_proj.weight", "down_proj.weight")):
            return full.chunk(2, dim=1)[tp_rank]
        return full

    working = dict(model.unwrap().named_parameters())
    assert working.keys() == ref_params.keys()
    for n, p in working.items():
        torch.testing.assert_close(p.detach(), local(n, ref_params[n].detach()), atol=0, rtol=0, msg=n)
    log(
        "topology",
        world=world,
        tp=tp_members,
        dp=dp_members,
        ep=[rank],
        gate_up=list(layer.gate_up_proj.shape),
        down=list(layer.down_proj.shape),
        backend=type(layer.experts).__name__,
        optimizer=type(opt).__name__,
        sync=type(opt._moe_zero2_sync).__name__,
        zero_stage=plugin.zero_stage,
    )
    ids = torch.tensor([[1, 22, 55, 77, 53, 34, 43, 22]], device=device)
    ids = (ids + dp_rank * 13 - 1) % 127 + 1
    batch = dict(input_ids=ids, labels=ids, attention_mask=torch.ones_like(ids))
    routes = {}

    def capture(name):
        def hook(module, args):
            routes[name] = args[1].detach().clone()

        return hook

    ref.model.layers[0].mlp.experts.register_forward_pre_hook(capture("ref"))
    layer.register_forward_pre_hook(capture("tp"))
    reference = ref(**batch)
    reference.loss.backward()
    for n, p in ref_params.items():
        assert p.grad is not None, n
        full = p.grad.detach().float().div(len(dp_members))
        dist.all_reduce(full, group=plugin.mixed_dp_group)
        ref_masters[n].grad = full.cpu()
    log("reference_backward")
    communication = []
    all_reduce = dist.all_reduce
    reduce_scatter = dist.reduce_scatter_tensor

    def logged_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
        if group is plugin.tp_group:
            communication.append(dict(op="tp_all_reduce", phase=phase, shape=list(tensor.shape)))
        return all_reduce(tensor, op=op, group=group, async_op=async_op)

    def logged_reduce_scatter(out, source, op=dist.ReduceOp.SUM, group=None, async_op=False):
        members = dist.get_process_group_ranks(group)
        communication.append(
            dict(
                op="dp_reduce_scatter",
                phase=phase,
                members=members,
                input_count=source.numel(),
                output_count=out.numel(),
            )
        )
        assert members == dp_members
        return reduce_scatter(out, source, op=op, group=group, async_op=async_op)

    errors = []
    maxima = {}

    def compare(cat, name, actual, expected, atol=5e-3, rtol=5e-2):
        a, b = actual.detach().float().cpu(), expected.detach().float().cpu()
        assert a.shape == b.shape, name
        delta = (a - b).abs()
        bad = (~torch.isfinite(a)) | (~torch.isfinite(b)) | (delta > atol + rtol * b.abs())
        maxima[cat] = max(maxima.get(cat, 0.0), delta.max().item())
        if bad.any():
            errors.append(
                dict(check=cat, name=name, count=bad.sum().item(), max_abs=delta.max().item(), atol=atol, rtol=rtol)
            )

    torch.npu.reset_peak_memory_stats(device)
    opt.zero_grad()
    phase = "forward"
    with (
        patch.object(dist, "all_reduce", logged_all_reduce),
        patch.object(dist, "reduce_scatter_tensor", logged_reduce_scatter),
    ):
        actual = model(**batch)
        compare("logits", "local", actual.logits, reference.logits)
        compare("loss", "local", actual.loss, reference.loss)
        route = routes["tp"].to(torch.int32).contiguous()
        route_peers = [torch.empty_like(route) for _ in tp_members]
        dist.all_gather(route_peers, route, group=plugin.tp_group)
        assert torch.equal(route_peers[0], route_peers[1])
        log(
            "actual_forward",
            ids=ids.tolist(),
            refs_match_topk=torch.equal(route, routes["ref"].to(torch.int32)),
            expert_ids=route.tolist(),
            communication=list(communication),
        )
        phase = "backward"
        booster.backward(actual.loss, opt)
    losses = torch.stack([actual.loss.detach().float(), reference.loss.detach().float()])
    dist.all_reduce(losses)
    losses.div_(world)
    compare("loss", "global", losses[:1], losses[1:])
    log("actual_backward", communication=communication, kernel_calls=layer.experts.kernel_calls)
    assert any(c["op"] == "tp_all_reduce" and c["phase"] == "forward" for c in communication)
    assert any(c["op"] == "tp_all_reduce" and c["phase"] == "backward" for c in communication)
    if len(dp_members) > 1:
        assert any(c["op"] == "dp_reduce_scatter" for c in communication)
    assert layer.experts.kernel_calls == {"forward": 2, "backward_input": 2, "backward_weight": 2}
    groups = {id(p): g for g, ps in opt._working_param_groups.items() for p in ps}
    for n, p in working.items():
        store = opt.pid_to_grad_store[id(p)]
        assert store.world_size == len(dp_members)
        part = opt.get_partitioned_gradients_by_param_id(groups[id(p)], id(p))
        assert len(part) == 1 and p.grad is None, n
        compare("gradient", n, part[0], grad_partition(local(n, ref_masters[n].grad), store))
        expected_norm_weight = 0.5 if p.shape == ref_params[n].shape else 1.0
        assert opt._grad_norm_weight(part[0]) == expected_norm_weight, f"incorrect TP norm multiplicity for {n}"
    ref_global_norm = sum(p.grad.square().sum() for p in ref_masters.values()).sqrt()
    opt.step()
    actual_global_norm = torch.as_tensor(opt.get_grad_norm())
    compare("grad_norm", "global", actual_global_norm, ref_global_norm)
    log("adamw", reference_grad_norm=ref_global_norm.item(), actual_grad_norm=actual_global_norm.item())
    ref_opt.step()
    changed_expert = 0
    for n, p in working.items():
        master = opt.working_to_master_param[id(p)]
        store = opt.pid_to_grad_store[id(p)]
        assert master.device.type == "cpu" and master.dtype == torch.float32
        state = opt.optim.state[master]
        for k in ("exp_avg", "exp_avg_sq"):
            assert state[k].device.type == "cpu" and state[k].dtype == torch.float32
            compare(k, n, state[k], grad_partition(local(n, ref_opt.state[ref_masters[n]][k]), store))
        assert int(state["step"].item()) == 1
        compare("master", n, master, grad_partition(local(n, ref_masters[n]), store), atol=2e-3)
        compare("working", n, p, local(n, ref_masters[n]).to(torch.bfloat16), atol=2e-3)
        if ".mlp.experts." in n:
            changed_expert += (p.detach() != local(n, ref_params[n].detach())).sum().item()
    assert changed_expert > 0
    log(
        "result",
        passed=not errors,
        errors=errors,
        maxima=maxima,
        changed_expert=changed_expert,
        loss=losses.tolist(),
        peak_allocated=torch.npu.max_memory_allocated(device),
        peak_reserved=torch.npu.max_memory_reserved(device),
    )
    flags = torch.tensor([len(errors)], dtype=torch.int32, device=device)
    dist.all_reduce(flags)
    assert flags.item() == 0, f"numerical comparisons failed: {flags.item()} across all ranks"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rank = int(os.environ["RANK"])
    set_accelerator("npu")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    with (args.out / f"rank-{rank}.jsonl").open("x", buffering=1) as stream:

        def emit(event, **data):
            line = json.dumps(
                dict(rank=rank, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), event=event, **data)
            )
            print(line, flush=True)
            stream.write(line + "\n")

        try:
            dist.init_process_group("hccl", timeout=datetime.timedelta(minutes=3))
            emit(
                "ready",
                visible=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                world=dist.get_world_size(),
                torch=torch.__version__,
                torch_npu=torch_npu.__version__,
            )
            run(emit)
        except Exception as e:
            emit("failed", error=repr(e))
            raise
        else:
            destroy_worker_process_group()
