"""Greedy GSM8K evaluation on a local checkpoint. Only questions enter generation."""

import argparse
import json
import os
from pathlib import Path

import torch
from gsm8k import final_answer, prompt_batches, rows
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for name in ("model", "data", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    data = rows(args.data, "test")
    if args.limit is not None:
        if not 1 <= args.limit <= len(data):
            parser.error("Invalid sample count")
        data = data[: args.limit]
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    if args.batch_size < 1 or not 0 <= rank < world <= len(data):
        parser.error("Invalid batch size or worker partition")
    torch.cuda.set_device(int(os.getenv("LOCAL_RANK", 0)))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = (
        Gemma4ForConditionalGeneration.from_pretrained(
            args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    correct = invalid = count = 0
    output = Path(args.output if world == 1 else f"{args.output}.rank{rank}")
    with output.open("x") as stream:
        print(json.dumps(dict(vars(args), rank=rank, world=world)), file=stream)
        for indices, batch, mask in prompt_batches(tokenizer, data, args.batch_size, rank, world):
            ids = torch.tensor(batch, device="cuda")
            result = model.generate(
                input_ids=ids,
                attention_mask=torch.tensor(mask, device="cuda"),
                do_sample=False,
                num_beams=1,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            answers = result[:, ids.size(1) :].cpu().tolist()
            for index, tokens in zip(indices, answers, strict=True):
                answer = tokenizer.decode(tokens, skip_special_tokens=True)
                expected = final_answer(data[index]["answer"])
                if expected is None:
                    raise ValueError(f"Unparseable gold answer at {index}")
                prediction = final_answer(answer)
                invalid += prediction is None
                correct += prediction == expected
                count += 1
                record = dict(
                    index=index,
                    answer=answer,
                    correct=prediction == expected,
                    invalid=prediction is None,
                    hit_limit=tokenizer.eos_token_id not in tokens,
                )
                print(json.dumps(record), file=stream)
            stream.flush()
            print(f"rank {rank}: {count} samples", flush=True)
        summary = dict(count=count, correct=correct, invalid=invalid, accuracy=correct / count)
        print(json.dumps(summary), file=stream)
        print(summary)


if __name__ == "__main__":
    main()
