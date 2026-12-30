"""Smoke-test Qwen3.8-27B with text-only BF16 Gemini ZeRO-3 on eight GPUs."""

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

import colossalai
from colossalai.booster import Booster
from colossalai.booster.plugin import GeminiPlugin
from colossalai.nn.optimizer import HybridAdam
from examples.language.qwen3_5.text_training import prepare_model, repository_state

MODEL_ID = "Qwen/Qwen3.8-27B"
REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 2 or args.seq_len < 2:
        parser.error("require at least two optimizer steps and two input tokens")

    colossalai.launch_from_torch()
    try:
        run(args)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def run(args):
    rank = dist.get_rank()
    if dist.get_world_size() != 8 or torch.cuda.device_count() != 8:
        raise RuntimeError("This acceptance run requires eight visible GPUs and eight ranks")
    torch.manual_seed(20261201)

    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / f"rank-{rank}.jsonl"
    with output.open("x") as stream:
        meta = repository_state()
        print(
            json.dumps(
                {
                    "rank": rank,
                    "world": 8,
                    **meta,
                    "model": MODEL_ID,
                    "revision": REVISION,
                    "steps": args.steps,
                    "seq_len": args.seq_len,
                    "seed": 20261201,
                }
            ),
            file=stream,
            flush=True,
        )
        _train(args, stream, rank)


def _train(args, stream, rank):
    checkpoint = {"revision": REVISION, "local_files_only": True}
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_ID, **checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model, n_fused = prepare_model(model, expected_layers=48)
    trainable = [param for param in model.parameters() if param.requires_grad]
    total_trainable = sum(param.numel() for param in trainable)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **checkpoint)
    text = "Explain the difference between sharding and replication in data parallel training. " * args.seq_len
    ids = tokenizer(text, max_length=args.seq_len, truncation=True, return_tensors="pt").input_ids.cuda()
    optimizer = HybridAdam(trainable, lr=1e-5, adamw_mode=True)
    plugin = GeminiPlugin(
        precision="bf16",
        placement_policy="static",
        shard_param_frac=1.0,
        hidden_dim=model.config.text_config.hidden_size,
        enable_async_reduce=False,
    )
    if plugin.zero_size != 8:
        raise RuntimeError("Expected an eight-rank ZeRO-3 group")
    booster = Booster(plugin=plugin)
    model, optimizer, *_ = booster.boost(model, optimizer)
    torch.cuda.reset_peak_memory_stats()

    for step in range(1, args.steps + 1):
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        finite = torch.isfinite(loss.detach()).to(torch.int32)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise FloatingPointError(f"Non-finite loss at step {step}")
        booster.backward(loss, optimizer)
        optimizer.step()

        # HybridAdam advances each local shard's state only when it updates it.
        # Check all ranks together so a skipped or empty update fails the run.
        states = optimizer.optim.state.values()
        updated = torch.tensor(
            bool(states) and all(state.get("step") == step for state in states), dtype=torch.int32, device=ids.device
        )
        dist.all_reduce(updated, op=dist.ReduceOp.MIN)
        if not updated.item():
            raise RuntimeError(f"HybridAdam shard state did not advance on all ranks at step {step}")
        print(
            json.dumps(
                {
                    "rank": rank,
                    "step": step,
                    "loss": loss.detach().float().item(),
                    "optimizer_step": step,
                    "trainable_params": total_trainable,
                    "fused_gdn_layers": n_fused,
                    "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                }
            ),
            file=stream,
            flush=True,
        )


if __name__ == "__main__":
    main()
