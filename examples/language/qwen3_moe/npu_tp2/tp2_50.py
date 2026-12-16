"""Eight-NPU TP2 + DP4 + ZeRO-2 full-parameter smoke on the frozen 400 GSM8K records."""

import argparse
import csv
import hashlib
import json
import math
import os
import time
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from tp2_real import (
    DP,
    FROZEN_DATA_HASH,
    GLOBAL_BATCH,
    TP,
    check,
    restore_and_add_reduced_gradients,
    run,
    stage_reduced_gradients,
)

STEPS = 50
MODES = {
    "checkpoint_joint": "two_checkpointed_forwards_one_backward",
    "stage_reduced_gradients": "separate_backwards_with_cpu_staging_between_microbatches",
}


def read_data(path):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == FROZEN_DATA_HASH, "Wrong frozen SFT file")
    rows = [json.loads(line) for line in raw.splitlines()]
    check(len(rows) == STEPS * GLOBAL_BATCH, "Expected 400 SFT rows")
    counts = []
    for pos, row in enumerate(rows, start=1):
        ids, labels = row["input_ids"], row["labels"]
        check(
            row["source_row"] == pos and len(ids) == len(labels) and labels[0] == -100,
            f"Invalid input at source row {pos}",
        )
        count = sum(value != -100 for value in labels[1:])
        check(0 < count < len(ids) and labels[-count:] == ids[-count:], f"Invalid labels on row {pos}")
        counts.append(count)
    check(
        sum(counts[:8]) == 797 and sum(counts) == 51091 and sum(len(row["input_ids"]) for row in rows) == 76869,
        "Unexpected SFT token inventory",
    )
    return rows, counts


def local_indices(step, dp_rank):
    base = (step - 1) * GLOBAL_BATCH + dp_rank
    return (base, base + DP)


def check_single_step(proof, mode):
    for rank in range(TP * DP):
        events = [json.loads(line) for line in (proof / f"rank-{rank}.jsonl").read_text().splitlines()]
        check(events and all(item["rank"] == rank for item in events), f"Bad proof for rank {rank}")
        check(not any(e["event"] == "failed" for e in events), f"Failed single-step run, rank {rank}")
        check(any(e["event"] == "recipe" and e["mode"] == MODES[mode] for e in events), "Single-step recipe mismatch")
        check(
            any(
                e["event"] == "complete" and e["optimizer_steps"] == 1 and e["global_target_tokens"] == 797
                for e in events
            ),
            f"Missing real one-step proof at rank {rank}",
        )


def progress_csv(out, step, record):
    with (out / "steps.csv").open("x" if step == 1 else "a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(record))
        if step == 1:
            writer.writeheader()
        writer.writerow(record)
        stream.flush()


def write_summary(out, records, export):
    steady = records[1:]
    seconds = sum(r["step_seconds"] for r in steady)
    losses = [r["global_loss"] for r in records]
    increases = [i + 2 for i, (a, b) in enumerate(zip(losses, losses[1:])) if b >= a]
    result = dict(
        optimizer_steps=len(records),
        completed_utc=datetime.now(timezone.utc).isoformat(),
        input_tokens=sum(r["input_tokens"] for r in records),
        target_tokens=sum(r["target_tokens"] for r in records),
        peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in records),
        peak_reserved_bytes=max(r["peak_reserved_bytes"] for r in records),
        steady_input_tokens_s=sum(r["input_tokens"] for r in steady) / seconds,
        steady_target_tokens_s=sum(r["target_tokens"] for r in steady) / seconds,
        first_loss=losses[0],
        final_loss=losses[-1],
        strictly_decreasing=not increases,
        flat_or_rising_steps=increases,
        checkpoint=str(export),
    )
    check(
        len(records) == STEPS and result["input_tokens"] == 76869 and result["target_tokens"] == 51091,
        "Incomplete run inventory",
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    # Coordinates use the observed range; include a y-axis bound even for a constant curve.
    low, high = min(losses), max(losses)
    span = high - low or 1.0
    points = " ".join(f"{52 + 695*i/(len(losses)-1):.2f},{304 - 244*(v-low)/span:.2f}" for i, v in enumerate(losses))
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="360" viewBox="0 0 800 360">'
        '<rect width="800" height="360" fill="white"/><g font-family="sans-serif" fill="#202932">'
        '<text x="52" y="28">Qwen3-30B-A3B · TP2 / DP4 / ZeRO-2 · training loss</text>'
        f'<text x="3" y="66">{high:.3f}</text><text x="3" y="307">{low:.3f}</text>'
        '<path d="M52 60 V304 H747" fill="none" stroke="#758491"/>'
        f'<polyline points="{points}" fill="none" stroke="#166b70" stroke-width="2"/>'
        '<text x="52" y="331">1</text><text x="725" y="331">50</text>'
        '<text x="346" y="343">Optimizer step</text></g></svg>'
    )
    (out / "loss.svg").write_text(svg, encoding="utf-8")
    return result


def train_steps(args, rank, world, log, phase, booster, plugin, model, opt, device, layers, config):
    import torch
    import torch.distributed as dist
    from checkpoint_tp2 import export_model
    from torch.utils.checkpoint import set_checkpoint_early_stop

    rows, counts = read_data(args.data)
    dp_rank = dist.get_rank(plugin.mixed_dp_group)
    records = []
    masters = opt.working_to_master_param
    watched = [masters[id(p)].flatten()[:32768] for p in (model.unwrap().model.norm.weight, layers[0].gate_up_proj)]

    def gmm_counts():
        result = Counter()
        for layer in layers:
            result.update(layer.experts.kernel_calls)
        return result

    mode = "checkpoint_joint" if args.checkpoint_joint else "stage_reduced_gradients"
    log(
        "training_start",
        steps=STEPS,
        optimizer="AdamW",
        lr=1e-5,
        betas=[0.9, 0.999],
        eps=1e-8,
        weight_decay=0.01,
        seed=711,
        data_sha256=FROZEN_DATA_HASH,
        mode=mode,
        one_step_proof=str(args.proof),
    )
    for step in range(1, STEPS + 1):
        indices = local_indices(step, dp_rank)
        start = (step - 1) * GLOBAL_BATCH
        batch_counts = counts[start : start + GLOBAL_BATCH]
        tokens = sum(len(row["input_ids"]) for row in rows[start : start + GLOBAL_BATCH])
        metrics = torch.zeros(3, dtype=torch.float32, device=device)
        losses = []
        observed = Counter()
        stage = "forward"

        def observe(name, fn):
            def instrument(*a, **kw):
                value = fn(*a, **kw)
                observed[stage, name, dist.get_world_size(kw.get("group"))] += 1
                return value

            return instrument

        previous = gmm_counts()
        before = [master.clone() for master in watched] if step in (1, STEPS) else []
        dist.barrier()
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(device)
        started = time.perf_counter()
        opt.zero_grad()
        log("step_start", step=step, source_rows=[rows[i]["source_row"] for i in indices])
        staged = None
        with ExitStack() as hooks:
            if args.checkpoint_joint:
                hooks.enter_context(set_checkpoint_early_stop(False))
            for name in ("all_reduce", "reduce_scatter_tensor"):
                hooks.enter_context(patch.object(dist, name, observe(name, getattr(dist, name))))
            for micro, i in enumerate(indices):
                stage = "forward"
                ids = torch.tensor([rows[i]["input_ids"]], device=device)
                labels = torch.tensor([rows[i]["labels"]], device=device)
                output = model(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids))
                aux = config.router_aux_loss_coef * output.aux_loss
                ce = output.loss - aux
                weighted_ce = ce * (DP * counts[i] / sum(batch_counts))
                weighted_aux = aux * (DP / GLOBAL_BATCH)
                objective = weighted_ce + weighted_aux
                metrics += torch.stack([v.detach().float() for v in (objective, weighted_ce, weighted_aux)])
                log(
                    "forward",
                    step=step,
                    source_row=rows[i]["source_row"],
                    input_tokens=ids.numel(),
                    target_tokens=counts[i],
                    ce=ce.detach().item(),
                    weighted_router_aux=aux.detach().item(),
                )
                if args.checkpoint_joint:
                    losses.append(objective)
                else:
                    stage = "backward"
                    booster.backward(objective, opt)
                    if micro == 0:
                        staged = stage_reduced_gradients(opt)
                del output, objective, weighted_aux, weighted_ce, ce, aux, labels, ids
            if args.checkpoint_joint:
                stage = "backward"
                booster.backward(torch.stack(losses).sum(), opt)
                losses.clear()
            else:
                restore_and_add_reduced_gradients(opt, staged, device)
        dist.all_reduce(metrics, group=plugin.mixed_dp_group)
        loss, ce, aux = (metrics / DP).tolist()
        check(all(math.isfinite(v) for v in (loss, ce, aux)), f"Nonfinite objective at step {step}")
        gmm = gmm_counts() - previous
        calls = 2 * len(indices) * len(layers)
        check(
            gmm
            == dict(forward=calls * (2 if args.checkpoint_joint else 1), backward_weight=calls, backward_input=calls),
            f"Missing expert GMM at step {step}: {gmm}",
        )
        check(
            all(observed[p, "all_reduce", TP] for p in ("forward", "backward"))
            and observed["backward", "reduce_scatter_tensor", DP],
            f"Missing TP/ZeRO collective at step {step}",
        )
        opt.step()
        torch.npu.synchronize()
        elapsed = time.perf_counter() - started
        allocated, reserved = torch.npu.max_memory_allocated(device), torch.npu.max_memory_reserved(device)
        states = opt.optim.state
        check(
            len(states) == len(masters)
            and all(
                int(s["step"]) == step
                and all(s[k].dtype == torch.float32 and s[k].device.type == "cpu" for k in ("exp_avg", "exp_avg_sq"))
                for s in states.values()
            ),
            f"Missing CPU AdamW update at step {step}",
        )
        if before:
            check(all(torch.isfinite(x).all() for x in watched), "Nonfinite sampled CPU master")
            changes = torch.tensor(
                [torch.count_nonzero(x != y).item() for x, y in zip(before, watched)], device=device, dtype=torch.int32
            )
            dist.all_reduce(changes)
            check((changes > 0).all(), f"No sampled update for dense or expert weights on step {step}")
            log("master_update", step=step, all_rank_changes=changes.tolist())
        # HCCL MAX on integers avoids loss of precision when representing byte counts.
        maximum = torch.tensor([round(elapsed * 1e6), allocated, reserved], dtype=torch.int64, device=device)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
        micros, peak_allocated, peak_reserved = maximum.tolist()
        record = dict(
            step=step,
            global_loss=loss,
            global_ce=ce,
            global_aux=aux,
            input_tokens=tokens,
            target_tokens=sum(batch_counts),
            step_seconds=micros / 1e6,
            peak_allocated_bytes=peak_allocated,
            peak_reserved_bytes=peak_reserved,
        )
        records.append(record)
        log(
            "update",
            **record,
            local_seconds=elapsed,
            local_peak_allocated_bytes=allocated,
            local_peak_reserved_bytes=reserved,
            kernel_counts=dict(gmm),
            optimizer_states=len(states),
            collectives=[dict(stage=k[0], op=k[1], size=k[2], calls=v) for k, v in observed.items()],
        )
        if rank == 0:
            progress_csv(args.out, step, record)
    log("checkpoint_start", optimizer_steps=STEPS)
    dest = export_model(model, plugin, config, args.model, args.out, step=STEPS)
    log("checkpoint_published", optimizer_steps=STEPS, destination=str(dest))
    if rank == 0:
        write_summary(args.out, records, dest)
    dist.barrier()
    log("complete", optimizer_steps=STEPS, global_loss=records[-1]["global_loss"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "out", "proof", "data"):
        parser.add_argument("--" + key, type=Path, required=key == "data")
    parser.add_argument("--check-data", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    for mode in MODES:
        modes.add_argument("--" + mode.replace("_", "-"), action="store_true")
    args = parser.parse_args()
    rows, counts = read_data(args.data)
    if args.check_data:
        print(
            json.dumps(
                dict(
                    data_sha256=FROZEN_DATA_HASH,
                    records=len(rows),
                    target_tokens=sum(counts),
                    input_tokens=sum(len(r["input_ids"]) for r in rows),
                )
            )
        )
        return
    if not all([args.model, args.out, args.proof]) or not (args.checkpoint_joint or args.stage_reduced_gradients):
        parser.error("training requires --model, --out, --proof, and one validated memory mode")
    mode = next(mode for mode in MODES if getattr(args, mode))
    check_single_step(args.proof, mode)
    import torch
    import torch.distributed as dist
    from checkpoint_tp2 import export_model  # validate the staged export dependency before any training

    from colossalai.utils.distributed import destroy_worker_process_group

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    check(world == TP * DP == int(os.environ["LOCAL_WORLD_SIZE"]), "Expected eight local ranks")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"rank-{rank}.jsonl").open("x", buffering=1) as stream:

        def log(event, **fields):
            stream.write(json.dumps(dict(rank=rank, unix_time=time.time(), event=event, **fields)) + "\n")

        try:
            run(args, rank, world, log, after_boost=train_steps)
        except BaseException as exc:
            log("failed", error_type=type(exc).__name__, error=str(exc))
            if hasattr(torch, "npu") and torch.npu.is_initialized():
                log(
                    "failure_memory",
                    allocated_bytes=torch.npu.memory_allocated(),
                    reserved_bytes=torch.npu.memory_reserved(),
                )
            raise
        finally:
            if dist.is_initialized():
                destroy_worker_process_group()


if __name__ == "__main__":
    main()
