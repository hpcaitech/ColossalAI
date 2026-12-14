"""Matched E4B GSM8K SFT runs. Launch one process per device with torchrun."""

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from gsm8k import encode, loss_weight, rows, split_indices
from train import freeze_non_text
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

from colossalai.booster import Booster
from colossalai.booster.plugin import LowLevelZeroPlugin


def setup(model, backend, lr, device):
    booster = None
    if backend == "fsdp2":
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        model.to(device)
        for layer in list(model.modules()):
            if type(layer).__name__ in model._no_split_modules:
                fully_shard(layer, mp_policy=policy)
        fully_shard(model, mp_policy=policy)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, foreach=False)
    if backend == "zero2":
        booster = Booster(plugin=LowLevelZeroPlugin(stage=2, precision="bf16", communication_dtype=torch.float32))
        model, optimizer, *_ = booster.boost(model=model, optimizer=optimizer)
    return model, optimizer, booster


def export(model, booster, tokenizer, output):
    if booster is None:
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    elif dist.get_rank() == 0:
        state = {k: v.cpu() for k, v in model.unwrap().state_dict().items()}
    if dist.get_rank() == 0:
        source = model.unwrap() if booster else model
        with torch.device("meta"):
            plain = Gemma4ForConditionalGeneration(source.config)
        plain.load_state_dict(state, assign=True, strict=True)
        plain.tie_weights()
        plain.config.text_config.use_cache = True
        plain.save_pretrained(output)
        tokenizer.save_pretrained(output)
    dist.barrier()


def main():
    parser = argparse.ArgumentParser()
    for name in ("model", "data", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--backend", choices=["fsdp2", "zero2"], required=True)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=int, default=2048)
    parser.add_argument("--valid", type=int, default=256)
    parser.add_argument("--global-batch", type=int, default=16)
    parser.add_argument("--length", type=int, default=576)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=32)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    batch = args.global_batch
    if min(batch, args.steps, args.eval_every) < 1 or batch % world or args.valid % world or args.train % batch:
        parser.error("Use whole global batches and equal validation and training work on every rank")
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    data = rows(args.data, "train")
    train, valid = split_indices(len(data), args.train, args.valid, args.seed)
    samples = {i: encode(tokenizer, data[i], args.length) for i in train + valid}
    output = Path(args.output)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        (output / "run.json").write_text(json.dumps(dict(args=vars(args), train=train, valid=valid, world=world)))
    dist.barrier()
    model = Gemma4ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    )
    freeze_non_text(model)
    model.config.text_config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model, optimizer, booster = setup(model, args.backend, args.lr, device)

    def run(indices, training):
        model.train(training)
        total = sum(samples[i][2] for i in indices)
        summed = torch.zeros((), device=device, dtype=torch.float64)
        with torch.set_grad_enabled(training):
            for i in indices[rank::world]:
                ids, labels, count = samples[i]
                loss = model(
                    input_ids=torch.tensor([ids], device=device), labels=torch.tensor([labels], device=device)
                ).loss
                summed += loss.detach().double() * count
                if training:
                    scaled = loss * loss_weight(count, total, world)
                    if booster:
                        booster.backward(scaled, optimizer)
                    else:
                        scaled.backward()
        dist.all_reduce(summed)
        mean = summed.item() / total
        if not math.isfinite(mean):
            raise FloatingPointError("Non-finite global loss")
        return mean, total

    for step in range(1, args.steps + 1):
        start = (step - 1) * batch % len(train)
        optimizer.zero_grad()
        loss, count = run(train[start : start + batch], True)
        optimizer.step()
        record = dict(step=step, train_loss=loss, answer_tokens=count)
        if step % args.eval_every == 0 or step == args.steps:
            record["validation_loss"], record["validation_tokens"] = run(valid, False)
        if rank == 0:
            print(json.dumps(record), flush=True)
            with (output / "metrics.jsonl").open("a") as stream:
                print(json.dumps(record), file=stream)
    if args.export:
        # Capture every vocabulary logit for a fixed held-out prefix before gathering weights.
        model.eval()
        with torch.no_grad():
            ids = torch.tensor([samples[valid[0]][0][:64]], device=device)
            logits = model(input_ids=ids, use_cache=False).logits
            if rank == 0:
                torch.save({"ids": ids.cpu(), "logits": logits.cpu()}, output / "probe.pt")
            del logits
        export(model, booster, tokenizer, output / "model")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
