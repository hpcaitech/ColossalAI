"""One Qwen3-30B-A3B-Base optimizer update with TP2, DP4, EP1, ZeRO-2 and CPU AdamW."""

import argparse
import gc
import hashlib
import json
import math
import os
import time
from collections import Counter
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

TP = 2
DP = 4
EP = 1
GLOBAL_BATCH = 8
TOTAL_PARAMS = 30_532_122_624
EXPERT_PARAMS = 28_991_029_248
FROZEN_DATA_HASH = "e713a8e3a5a82c38989103a05e66fd467972b87232320c6301613fda38d127de"


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def first_batch(path):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == FROZEN_DATA_HASH, "Frozen GSM8K data SHA256 mismatch")
    rows = [json.loads(line) for line in raw.splitlines()[:GLOBAL_BATCH]]
    counts = [sum(t != -100 for t in r["labels"][1:]) for r in rows]
    check(len(rows) == GLOBAL_BATCH and sum(counts) == 797, "Unexpected first global batch")
    return rows, counts


def host_memory():
    mem = {}
    for file, keys in [("/proc/meminfo", {"MemAvailable"}), ("/proc/self/status", {"VmRSS", "VmHWM"})]:
        for line in Path(file).read_text().splitlines():
            name, _, value = line.partition(":")
            if name in keys:
                mem[name] = int(value.split()[0]) * 1024
    budgets = [mem["MemAvailable"]]
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, ctrls, location = line.split(":", 2)
        if not ctrls:
            root, used, limit = Path("/sys/fs/cgroup"), "memory.current", "memory.max"
        elif "memory" in ctrls.split(","):
            root = Path("/sys/fs/cgroup/memory")
            used, limit = "memory.usage_in_bytes", "memory.limit_in_bytes"
        else:
            continue
        path = root / location.lstrip("/")
        if ".." in path.parts or not path.is_dir():
            path = root
        while path.is_relative_to(root):
            if (path / used).is_file() and (path / limit).is_file():
                cap = (path / limit).read_text().strip()
                if cap.isdigit():
                    budgets.append(int(cap) - int((path / used).read_text()))
            path = path.parent
    mem["available_bytes"] = min(budgets)
    return mem


@torch.no_grad()
def stage_reduced_gradients(opt):
    """Keep the first microbatch's already-normalized, BF16 ZeRO2 shards on CPU."""
    staged = {}
    for group_id, parameters in opt._working_param_groups.items():
        for parameter in parameters:
            param_id = id(parameter)
            shards = opt.get_partitioned_gradients_by_param_id(group_id, param_id)
            if not shards:
                continue
            check(len(shards) == 1 and shards[0].dtype == torch.bfloat16, "Expected one BF16 ZeRO2 shard")
            # A blocking byte-preserving D2H copy; reset the store only once every copy finished.
            staged[group_id, param_id] = shards[0].detach().to("cpu", copy=True)
    check(bool(staged), "First microbatch produced no reduced shards")
    opt.zero_grad_stores()
    return staged


@torch.no_grad()
def restore_and_add_reduced_gradients(opt, staged, device):
    """Restore the first addend, then add the second in BF16 on its original device."""
    populated, single = 0, 0
    for (group_id, param_id), first_cpu in staged.items():
        second = opt.get_partitioned_gradients_by_param_id(group_id, param_id)
        first = first_cpu.to(device, copy=True)
        if second:
            check(
                len(second) == 1 and second[0].shape == first.shape and second[0].dtype == first.dtype,
                "Second microbatch gradient layout changed",
            )
            # Preserve gradient identity and reverse mapping used by global norm accounting.
            first.add_(second[0])
            second[0].copy_(first)
            populated += 1
        else:
            # An optimizer-owned parameter participated only in microbatch one.
            opt.pid_to_grad_store[param_id].append_gradients_by_param_id(first, group_id, param_id)
            single += 1
    staged.clear()
    return populated, single


def run(args, rank, world, log, after_boost=None):
    import torch_npu
    import transformers
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from colossalai.accelerator import set_accelerator
    from colossalai.booster import Booster
    from colossalai.booster.plugin import MoeHybridParallelPlugin
    from colossalai.moe import EPMoELayer, NPUExperts
    from colossalai.moe._zero2_sync import MoeZero2GradSync
    from colossalai.tensor.moe_tensor.api import ExpertGradScale

    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    set_accelerator("npu")
    torch.manual_seed(711)
    torch.set_num_threads(2)
    dist.init_process_group("hccl", timeout=timedelta(minutes=40))
    check(transformers.__version__ == "5.17.0", "Expected Transformers 5.17.0")
    rows, counts = first_batch(args.data)
    recipe = "two_checkpointed_forwards_one_backward" if args.checkpoint_joint else "separate_microbatch_backwards"
    if args.stage_reduced_gradients:
        recipe = "separate_backwards_with_cpu_staging_between_microbatches"
    log(
        "recipe",
        mode=recipe,
        activation_checkpointing=args.checkpoint_joint,
        first_reduced_shards_staged_on_cpu=args.stage_reduced_gradients,
        distinct_samples=8,
        data_replicas=4,
        samples_per_replica=2,
        backward_calls=1 if args.checkpoint_joint else 2,
        ce="weighted by shifted unmasked target token count",
        router_aux="equal weight per sample",
    )

    def phase(name, **fields):
        torch.npu.synchronize()
        log(
            name,
            allocated_bytes=torch.npu.memory_allocated(),
            reserved_bytes=torch.npu.memory_reserved(),
            peak_allocated_bytes=torch.npu.max_memory_allocated(),
            peak_reserved_bytes=torch.npu.max_memory_reserved(),
            host=host_memory(),
            **fields,
        )
        torch.npu.reset_peak_memory_stats()

    config = Qwen3MoeConfig.from_pretrained(args.model, local_files_only=True)
    # HF5 Qwen3MoE keeps layer/input/final norm, q/k head norm and router replicated.
    replicas = (
        config.num_hidden_layers
        * (2 * config.hidden_size + 2 * config.head_dim + config.num_experts * config.hidden_size)
        + config.hidden_size
    )
    local_expected = (TOTAL_PARAMS + replicas) // TP
    avail, capacity = torch.npu.mem_get_info(device)
    mem = host_memory()
    log(
        "preflight",
        world=world,
        tp=TP,
        dp=DP,
        ep=EP,
        expected_local_elements=local_expected,
        free_hbm_bytes=int(avail),
        hbm_capacity_bytes=int(capacity),
        host=mem,
        expected_global_cpu_masters_grads_and_two_moments_bytes=local_expected * TP * 16,
        data_sha256=FROZEN_DATA_HASH,
        torch=str(torch.__version__),
        torch_npu=str(torch_npu.__version__),
        transformers=transformers.__version__,
        snapshot=str(args.model),
        global_batch=GLOBAL_BATCH,
    )
    check(avail > 4 * local_expected, "Free device memory smaller than local BF16 weights and gradients")
    check(mem["available_bytes"] > local_expected * TP * 16, "Insufficient host/cgroup memory for CPU AdamW")
    check(
        (config.num_hidden_layers, config.num_experts, config.num_experts_per_tok) == (48, 128, 8),
        "Unexpected Qwen3 MoE dimensions",
    )
    config.use_cache = False
    config.output_router_logits = True
    config._attn_implementation = config._experts_implementation = "eager"
    plugin = MoeHybridParallelPlugin(
        tp_size=TP,
        pp_size=1,
        ep_size=EP,
        zero_stage=2,
        precision="bf16",
        cpu_offload=True,
        overlap_communication=False,
        overlap_allgather=False,
    )
    plugin.shard_config.extra_kwargs.update(moe_backend="npu", moe_combine_mode="hf_eager")
    booster = Booster(plugin=plugin)

    from colossalai.shardformer import ShardFormer
    from colossalai.tensor.d_tensor.api import (
        _hijack_detach_and_clone,
        _hijack_detach_and_clone_for_customized_distributed_tensor,
    )

    # Booster shards the CPU module and then invokes Module.to(NPU). Preserve only
    # explicitly documented sharding metadata and Q/K normalization hooks across
    # this staging transfer on versions of torch_npu that replace Parameters.
    source_metadata = {}
    original_optimize = ShardFormer.optimize

    def record_sharded_cpu_parameters(sharder, *pargs, **kw):
        result = original_optimize(sharder, *pargs, **kw)
        sharded = result[0]
        for name, param in sharded.named_parameters():
            attrs = {
                k: getattr(param, k)
                for k in (
                    "dist_layout",
                    "shard_fn",
                    "gather_fn",
                    "ep_group",
                    "ep_fused",
                    "expert_grad_scale",
                    "_qwen3_moe_tp_grad_hook",
                )
                if hasattr(param, k)
            }
            hooks = list((param._backward_hooks or {}).values())
            if attrs or hooks:
                source_metadata[name] = (attrs, hooks)
        return result

    # Sharding itself does TP-group all-gathers during construction. Both peers must
    # enter together; restrict concurrent full CPU sources to one pair.
    for loader_pair in range(DP):
        if rank // TP == loader_pair:
            model_cpu, info = Qwen3MoeForCausalLM.from_pretrained(
                args.model,
                config=config,
                dtype=torch.bfloat16,
                use_safetensors=True,
                local_files_only=True,
                output_loading_info=True,
            )
            check(
                not any(info[k] for k in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs")),
                f"Discrepancies loading the original HF weights: {info}",
            )
            check(
                all(
                    p.device.type == "cpu" and p.dtype == torch.bfloat16 and p.requires_grad
                    for p in model_cpu.parameters()
                ),
                "Expected all BF16 source weights on CPU",
            )
            check(sum(p.numel() for p in model_cpu.parameters()) == TOTAL_PARAMS, "CPU snapshot incomplete")
            phase("loaded_cpu")
            with patch.object(ShardFormer, "optimize", record_sharded_cpu_parameters):
                model, _, _, _, _ = booster.boost(model_cpu.train())
            repaired_metadata = 0
            repaired_hooks = 0
            by_name = dict(model.unwrap().named_parameters())
            for name, (attrs, hooks) in source_metadata.items():
                p = by_name[name]
                for key, val in attrs.items():
                    if not hasattr(p, key):
                        setattr(p, key, val)
                        repaired_metadata += 1
                if "dist_layout" in attrs and not hasattr(p, "_old_detach"):
                    _hijack_detach_and_clone(p)
                if "shard_fn" in attrs and not hasattr(p, "_old_detach"):
                    _hijack_detach_and_clone_for_customized_distributed_tensor(p)
                current = list((p._backward_hooks or {}).values())
                for hook in hooks:
                    if hook not in current:
                        p.register_hook(hook)
                        repaired_hooks += 1
            source_metadata.clear()
            del model_cpu
            gc.collect()
            phase("sharded_model", restored_attrs=repaired_metadata, restored_hooks=repaired_hooks)
        dist.barrier()

    layers = [block.mlp.experts for block in model.unwrap().model.layers]
    tp_group = dist.get_process_group_ranks(plugin.tp_group)
    tp_rank = tp_group.index(rank)
    for layer in layers:
        check(
            isinstance(layer, EPMoELayer)
            and isinstance(layer.experts, NPUExperts)
            and layer.combine_mode == "hf_eager"
            and layer.expert_grad_scale == ExpertGradScale.IN_FORWARD
            and tuple(layer.local_expert_range) == tuple(range(128)),
            "Expected native NPU TP experts",
        )
        check(
            tuple(layer.gate_up_proj.shape) == (128, 768, 2048) and tuple(layer.down_proj.shape) == (128, 2048, 384),
            "Wrong expert TP slices",
        )
        for expert in (layer.gate_up_proj, layer.down_proj):
            check(
                expert.ep_group is plugin.ep_group
                and expert.ep_fused
                and (hasattr(expert, "dist_layout") or hasattr(expert, "shard_fn")),
                "Missing expert shard metadata",
            )
    for block in model.unwrap().model.layers:
        for norm in (block.self_attn.q_norm, block.self_attn.k_norm):
            check(norm.weight._backward_hooks and norm.weight._qwen3_moe_tp_grad_hook, "Missing Q/K norm hook")
    parameters = list(model.parameters())
    check(sum(p.numel() for p in parameters) == local_expected, "Wrong rank-local parameter inventory")
    check(
        all(p.device == device and p.dtype == torch.bfloat16 and p.requires_grad for p in parameters),
        "Expected all local working weights to be trainable BF16 on NPU",
    )
    adam = torch.optim.AdamW(
        parameters, lr=1e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=False, fused=False
    )
    model, opt, _, _, _ = booster.boost(model, adam)
    check(
        plugin.zero_stage == 2
        and opt._partition_grads
        and opt._cpu_offload
        and isinstance(opt._moe_zero2_sync, MoeZero2GradSync),
        "Missing MoE ZeRO-2 CPU offload",
    )
    check(set(map(id, parameters)) == set(opt.working_to_master_param), "Incomplete optimizer")
    check(
        all(x.device.type == "cpu" and x.dtype == torch.float32 for x in opt.working_to_master_param.values()),
        "Missing CPU FP32 master shards",
    )
    ep_group = dist.get_process_group_ranks(plugin.ep_group)
    replicas = dist.get_process_group_ranks(plugin.mixed_moe_dp_group)
    dense_group = dist.get_process_group_ranks(plugin.mixed_dp_group)
    check(
        ep_group == [rank]
        and replicas == dense_group == list(range(tp_rank, world, TP))
        and tp_group == [rank // TP * TP, rank // TP * TP + 1],
        "Wrong expert or dense groups",
    )
    raw = model.unwrap()
    if args.checkpoint_joint:
        raw.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        check(
            raw.is_gradient_checkpointing and all(block.gradient_checkpointing for block in raw.model.layers),
            "Expected all 48 decoder layers checkpointed",
        )
    dense = raw.model.norm.weight
    first_expert = layers[0].gate_up_proj
    for parameter, expected_group in [(first_expert, replicas), (dense, dense_group)]:
        store = opt.pid_to_bucket_store[id(parameter)]
        check(dist.get_process_group_ranks(store.torch_pg) == expected_group, "Wrong gradient replica group")
    phase(
        "boosted",
        ep_group=ep_group,
        expert_replica_group=replicas,
        dense_dp_group=dense_group,
        tp_group=tp_group,
        local_expert_range=[0, 128],
        working_parameter_tensors=len(parameters),
        local_expert_elements=EXPERT_PARAMS // TP,
        expert_grad_scaling=layers[0].expert_grad_scale.value,
        local_elements=local_expected,
    )

    if after_boost is not None:
        return after_boost(
            args=args,
            rank=rank,
            world=world,
            log=log,
            phase=phase,
            booster=booster,
            plugin=plugin,
            model=model,
            opt=opt,
            device=device,
            layers=layers,
            config=config,
        )

    collectives = Counter()
    stage = "forward"

    def observe_collective(name, operation):
        def observed(*a, **kw):
            result = operation(*a, **kw)
            group = kw.get("group")
            key = (stage, name, dist.get_world_size(group))
            collectives[key] += 1
            return result

        return observed

    opt.zero_grad()
    total = torch.zeros((), device=device, dtype=torch.float32)
    local_rows = list(range(replicas.index(rank), GLOBAL_BATCH, DP))
    objectives = []
    staged = {}
    with ExitStack() as stack:
        if args.checkpoint_joint:
            from torch.utils.checkpoint import set_checkpoint_early_stop

            # Finish the replay of every checkpointed layer so that the actual
            # native GMM call count is predictable as well as observable.
            stack.enter_context(set_checkpoint_early_stop(False))
        for name in ("all_reduce", "reduce_scatter_tensor"):
            stack.enter_context(patch.object(dist, name, observe_collective(name, getattr(dist, name))))
        for i in local_rows:
            sample = rows[i]
            ids = torch.tensor([sample["input_ids"]], device=device)
            labels = torch.tensor([sample["labels"]], device=device)
            stage = "forward"
            log("begin_forward", sample_index=i, source_row=sample["source_row"], sequence_length=ids.size(1))
            output = model(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids))
            aux = config.router_aux_loss_coef * output.aux_loss
            # DP gradients average across the four data replicas. Sum per-example contributions over
            # microbatches to retain the same eight-example CE and auxiliary objective.
            objective = (output.loss - aux) * (DP * counts[i] / sum(counts)) + aux * (DP / GLOBAL_BATCH)
            total += objective.detach().float()
            phase(
                "forward",
                source_row=sample["source_row"],
                local_targets=counts[i],
                ce=float((output.loss - aux).detach()),
                weighted_router_aux=float(aux.detach()),
                loss_contribution=float(objective.detach()),
            )
            if args.checkpoint_joint:
                objectives.append(objective)
            else:
                stage = "backward"
                log("begin_backward", sample_index=i, source_row=sample["source_row"])
                booster.backward(objective, opt)
                phase("backward_and_reduce", source_row=sample["source_row"])
                if args.stage_reduced_gradients and i == local_rows[0]:
                    staged = stage_reduced_gradients(opt)
                    phase(
                        "stage_first_reduced_shards_on_cpu",
                        shards=len(staged),
                        bytes=sum(t.numel() * t.element_size() for t in staged.values()),
                    )
            del output, objective, aux
        if args.checkpoint_joint:
            # Preserve each sample's own router-aux statistics and normalization.
            # This calls the ZeRO-2 reducer once, after both graphs contribute.
            stage = "backward"
            log("begin_joint_backward", sample_indices=local_rows)
            joint_objective = torch.stack(objectives).sum()
            booster.backward(joint_objective, opt)
            phase("joint_backward_and_reduce", sample_indices=local_rows)
            del joint_objective
            objectives.clear()
    if args.stage_reduced_gradients:
        merged, first_only = restore_and_add_reduced_gradients(opt, staged, device)
        phase(
            "merge_reduced_shards",
            both_microbatches=merged,
            first_only=first_only,
            device=str(device),
            merge_order="first_reduced.add_(second_reduced)",
            dtype="bfloat16",
        )
    dist.all_reduce(total, group=plugin.mixed_dp_group)
    global_loss = total.item() / DP
    check(math.isfinite(global_loss), "Nonfinite global loss")
    for phase_name in ("forward", "backward"):
        check(collectives[phase_name, "all_reduce", TP] > 0, "No TP all-reduce in " + phase_name)
    check(collectives["backward", "reduce_scatter_tensor", DP] > 0, "No ZeRO-2 DP reduce-scatter")
    gmm = Counter()
    for layer in layers:
        gmm.update(layer.experts.kernel_calls)
    ordinary_calls = 2 * len(layers) * len(local_rows)
    expected_gmm = dict(
        forward=ordinary_calls * (2 if args.checkpoint_joint else 1),
        backward_input=ordinary_calls,
        backward_weight=ordinary_calls,
    )
    log("gmm", expected=expected_gmm, actual=dict(gmm))
    check(dict(gmm) == expected_gmm, "Unexpected native GMM calls or checkpoint replay")
    # Compare CPU master shards, including an actual expert, before and after the optimizer.
    samples = {
        name: opt.working_to_master_param[id(param)].detach().flatten()[:32768]
        for name, param in (("dense_norm", dense), ("first_expert_gate_up", first_expert))
    }
    before = {name: tensor.clone() for name, tensor in samples.items()}
    step_start = time.monotonic()
    opt.step()
    states = opt.optim.state
    check(len(states) == len(parameters), "Missing Adam states")
    check(
        all(
            int(s["step"]) == 1
            and all(s[k].device.type == "cpu" and s[k].dtype == torch.float32 for k in ("exp_avg", "exp_avg_sq"))
            for s in states.values()
        ),
        "AdamW did not complete one CPU FP32 update",
    )
    changes = {}
    for name, sample in samples.items():
        check(torch.isfinite(sample).all() and torch.isfinite(before[name]).all(), "Nonfinite master")
        changes[name] = int(torch.count_nonzero(sample != before[name]))
    phase(
        "adamw_update",
        local_sample_changes=changes,
        optimizer_seconds=time.monotonic() - step_start,
        states=len(states),
        global_loss=global_loss,
        kernel_counts=dict(gmm),
        collectives=[dict(stage=k[0], op=k[1], group_size=k[2], calls=v) for k, v in collectives.items()],
    )
    counts_changed = torch.tensor(list(changes.values()), dtype=torch.int32, device=device)
    dist.all_reduce(counts_changed)
    check((counts_changed > 0).all(), "No evidence of actual dense/expert CPU master updates")
    log(
        "complete",
        optimizer_steps=1,
        global_loss=global_loss,
        global_target_tokens=sum(counts),
        all_rank_sample_changes=counts_changed.tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--stage-reduced-gradients",
        action="store_true",
        help="stage only the first microbatch's reduced BF16 shards on CPU until the second backward",
    )
    mode.add_argument(
        "--checkpoint-joint",
        action="store_true",
        help="checkpoint all decoder layers; sum two per-example objectives before one backward",
    )
    args = parser.parse_args()

    from colossalai.utils.distributed import destroy_worker_process_group

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    check(world == TP * DP == int(os.environ["LOCAL_WORLD_SIZE"]), "Expected eight ranks on one node")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"rank-{rank}.jsonl").open("x", buffering=1) as stream:

        def log(event, **fields):
            stream.write(json.dumps(dict(rank=rank, unix_time=time.time(), event=event, **fields)) + "\n")

        try:
            run(args, rank, world, log)
        except Exception as exc:
            log("failed", error_type=type(exc).__name__, error=str(exc))
            if torch.npu.is_initialized():
                log(
                    "failure_memory",
                    allocated=torch.npu.memory_allocated(),
                    reserved=torch.npu.memory_reserved(),
                    peak_allocated=torch.npu.max_memory_allocated(),
                    peak_reserved=torch.npu.max_memory_reserved(),
                )
            raise
        finally:
            if dist.is_initialized():
                destroy_worker_process_group()


if __name__ == "__main__":
    main()
