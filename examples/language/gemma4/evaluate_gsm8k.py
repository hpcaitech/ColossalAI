"""Greedy GSM8K evaluation on a local checkpoint. Only questions enter generation."""

import argparse
import json
from pathlib import Path

import torch
from gsm8k import final_answer, prompt_ids, rows
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for name in ("model", "data", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    data = rows(args.data, "test")
    if args.limit is not None:
        if not 1 <= args.limit <= len(data):
            parser.error("Invalid sample count")
        data = data[: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = (
        Gemma4ForConditionalGeneration.from_pretrained(
            args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    correct = invalid = 0
    with Path(args.output).open("x") as stream:
        print(json.dumps(vars(args)), file=stream)
        for index, row in enumerate(data):
            ids = torch.tensor([prompt_ids(tokenizer, row["question"])], device="cuda")
            result = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                num_beams=1,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            answer = tokenizer.decode(result[0, ids.size(1) :], skip_special_tokens=True)
            expected = final_answer(row["answer"])
            if expected is None:
                raise ValueError(f"Unparseable gold answer at {index}")
            prediction = final_answer(answer)
            invalid += prediction is None
            correct += prediction == expected
            print(json.dumps(dict(index=index, answer=answer, correct=prediction == expected)), file=stream, flush=True)
        summary = dict(count=len(data), correct=correct, invalid=invalid, accuracy=correct / len(data))
        print(json.dumps(summary), file=stream)
        print(summary)


if __name__ == "__main__":
    main()
