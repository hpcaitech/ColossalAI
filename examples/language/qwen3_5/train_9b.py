"""Offline Qwen3.5-9B text training, CPU AdamW offload, and DP measurements."""

import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

import colossalai
from colossalai.booster import Booster
from colossalai.booster.plugin import LowLevelZeroPlugin
from examples.language.qwen3_5 import gsm8k_sft
from examples.language.qwen3_5.text_training import prepare_model, repository_state


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--reference", action="store_true", help="HF model with pure PyTorch GDN")
    parser.add_argument("--gsm8k-sft", action="store_true")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--eval-every", type=int, default=16)
    parser.add_argument("--sft-validation-count", type=int, default=128)
    parser.add_argument("--sft-test-count", type=int, default=128)
    parser.add_argument("--kernel-audit", action="store_true", help="Count actual Triton launches; omit for timing")
    return parser.parse_args()


def evaluate(model, tokenizer, data, downstream):
    model.eval()
    with torch.no_grad():
        losses = []
        for ids in data["valid"][:2048].long().view(-1, 256).cuda():
            batch = ids[None, :]
            losses.append(model(input_ids=batch, labels=batch).loss.item())
        metrics = {"validation_nll": sum(losses) / len(losses)}
        metrics["validation_ppl"] = math.exp(metrics["validation_nll"])
        if downstream:
            predictions = []
            for item in data["gsm8k"]:
                prompt = "Question: " + item["question"] + "\nGive only the numerical answer.\nAnswer:"
                ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()
                tokens = []
                for _ in range(12):
                    token = model(input_ids=ids, logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)
                    tokens.append(token.item())
                    answer = tokenizer.decode(tokens, skip_special_tokens=True)
                    if tokens[-1] == tokenizer.eos_token_id or "\n" in answer.strip(" "):
                        break
                    ids = torch.cat([ids, token], dim=1)
                hit = gsm8k_sft.numeric_match(answer, item["gold"])
                predictions.append(
                    {
                        "question": item["question"],
                        "gold": item["gold"],
                        "output": answer.strip().splitlines(),
                        "correct": hit,
                    }
                )
            metrics["gsm8k"] = predictions
    model.train()
    return metrics


def main():
    args = arguments()
    colossalai.launch_from_torch()
    try:
        run(args)
    finally:
        dist.destroy_process_group()


def run(args):
    rank, world = dist.get_rank(), dist.get_world_size()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"rank-{rank}.jsonl").open("x") as stream:

        def record(event):
            print(json.dumps(event), file=stream, flush=True)

        train_model(args, rank, world, record)


def train_model(args, rank, world, record):
    torch.manual_seed(20261105)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = torch.load(args.data, map_location="cpu", weights_only=True)
    manifest = json.loads(args.data.with_suffix(".json").read_text())
    snapshot = manifest["model"]
    if (
        min(args.steps, args.batch, args.lr, args.eval_every, args.sft_validation_count, args.sft_test_count) <= 0
        or args.length < 2
    ):
        raise ValueError("Require positive counts and learning rate, and at least two tokens")
    if args.gsm8k_sft and world != 1:
        raise ValueError("GSM8K SFT currently supports a single rank")
    required = args.steps * args.length * args.batch * world
    if not args.gsm8k_sft and required > data["train"].numel():
        raise ValueError(f"Need {required} tokens")
    kernel_counts = {"forward": 0, "backward": 0}
    if args.kernel_audit:
        from colossalai.shardformer.layer import _gated_delta_net_fp16 as core

        def instrument(kernel, name):
            original = kernel.run

            def counted(*a, **kw):
                kernel_counts[name] += 1
                return original(*a, **kw)

            kernel.run = counted

        instrument(core._block_scores_kernel, "forward")
        instrument(core._block_scores_bwd_kernel, "backward")
    raw = Qwen3_5ForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    )
    raw, n_fused = prepare_model(raw, expected_layers=24, reference=args.reference)
    params = [p for p in raw.parameters() if p.requires_grad]
    n = sum(p.numel() for p in params)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, fused=True)
    plugin = LowLevelZeroPlugin(stage=2, precision="bf16", cpu_offload=True)
    booster = Booster(plugin=plugin)
    model, optim, *_ = booster.boost(raw, optimizer)
    model.train()
    target = raw.model.language_model.layers[0].linear_attn.in_proj_qkv.weight
    probe = target.detach().flatten()[:65536].clone()
    sources = Path(__file__).parent.glob("*.py")
    repo = repository_state()
    record(
        {
            "provenance": {
                "git_sha": repo.get("commit"),
                "tracked_diff": repo["tracked_diff"],
                "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
                "data_manifest": manifest,
                "command": sys.argv,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "threads_per_rank": torch.get_num_threads(),
                "seed": 20261105,
                "triton_f32_default": os.environ.get("TRITON_F32_DEFAULT"),
            }
        }
    )
    record(
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "rank": rank,
            "world": world,
            "trainable": n,
            "frozen": sum(p.numel() for p in raw.parameters() if not p.requires_grad),
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "snapshot": snapshot,
            "fused_gdn_layers": n_fused,
        }
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if args.gsm8k_sft:
        sft_train = gsm8k_sft.examples(tokenizer, manifest["gsm8k"], "train", 0, args.steps * args.batch)
        sft_valid = gsm8k_sft.examples(tokenizer, manifest["gsm8k"], "train", len(sft_train), args.sft_validation_count)
        sft_test = gsm8k_sft.examples(tokenizer, manifest["gsm8k"], "test", 16, args.sft_test_count)
        splits = {"train": sft_train, "validation": sft_valid, "test": sft_test}
        gsm8k_sft.check_splits(splits)
        record(
            {
                "sft_splits": {
                    name: {
                        "count": len(rows),
                        "sha256": hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest(),
                    }
                    for name, rows in splits.items()
                },
                "sft_protocol": {
                    "train_skip": 0,
                    "validation_skip": len(sft_train),
                    "test_skip": 16,
                    "order": "dataset order, one epoch",
                    "generation_max_tokens": 12,
                    "loss": "numeric answer and EOS only",
                    "thinking": False,
                },
            }
        )
    else:
        train = data["train"][:required].long().reshape(args.steps, world, args.batch, args.length)

    def evaluation(at):
        if args.gsm8k_sft:
            measurements = {"validation": gsm8k_sft.evaluate(model, tokenizer, sft_valid, False)}
            if at in (0, args.steps):
                measurements["test"] = gsm8k_sft.evaluate(model, tokenizer, sft_test, True)
        else:
            measurements = evaluate(model, tokenizer, data, at == args.steps)
        record({"eval_at": at, **measurements})

    if args.eval:
        evaluation(0)
    for step in range(args.steps):
        dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        if args.gsm8k_sft:
            rows = sft_train[step * args.batch : (step + 1) * args.batch]
            feed = gsm8k_sft.batch(rows, tokenizer.pad_token_id, device="cuda")
        else:
            ids = train[step, rank].cuda()
            feed = {"input_ids": ids, "labels": ids}
        loss = model(**feed).loss
        finite = torch.isfinite(loss.detach()).to(torch.int32)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise FloatingPointError("Non-finite loss before optimizer update")
        booster.backward(loss, optim)
        optim.step()
        optim.zero_grad()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        value = loss.detach().float().clone()
        dist.all_reduce(value)
        value = value.item() / world
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite global loss")
        record(
            {
                "step": step + 1,
                "loss": value,
                "seconds": elapsed,
                "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
            }
        )
        current_probe = target.detach().flatten()[: probe.numel()]
        if not torch.isfinite(current_probe).all():
            raise FloatingPointError(f"Non-finite weight probe after step {step + 1}")
        if step == 0:
            masters = optimizer.param_groups[0]["params"]
            if len(masters) != len(params) or any(p.device.type != "cpu" or p.dtype != torch.float32 for p in masters):
                raise RuntimeError("Expected a CPU FP32 master shard for every trainable parameter")
            moments = [optimizer.state[p][k] for p in masters for k in ("exp_avg", "exp_avg_sq")]
            if any(t.device.type != "cpu" or t.dtype != torch.float32 for t in moments):
                raise RuntimeError("Expected CPU FP32 AdamW moments")
            changed = (current_probe != probe).sum().item()
            if changed == 0:
                raise RuntimeError("The first optimizer step left the weight probe unchanged")
            record(
                {
                    "changed_probe_elements": changed,
                    "master_tensors": len(masters),
                    "cpu_fp32_moment_gib": sum(t.numel() * t.element_size() for t in moments) / 2**30,
                }
            )
        if args.eval and ((step + 1) % args.eval_every == 0 or step + 1 == args.steps):
            evaluation(step + 1)
    if args.kernel_audit:
        record({"actual_kernel_launches": kernel_counts})
        if not n_fused and any(kernel_counts.values()):
            raise RuntimeError("The HF reference ran a fused score kernel")
        if n_fused and not all(kernel_counts.values()):
            raise RuntimeError("Expected both forward and backward fused score kernels")
    record({"completed_steps": args.steps})


if __name__ == "__main__":
    main()
