"""GSM8K answer-only training and strict final-answer scoring."""

import random
import re
from decimal import Decimal
from pathlib import Path


def rows(directory, split):
    import pyarrow.parquet as pq

    path = Path(directory) / "main" / f"{split}-00000-of-00001.parquet"
    return pq.read_table(path, columns=["question", "answer"]).to_pylist()


def split_indices(size, train, valid, seed):
    if min(train, valid) < 1 or train + valid > size:
        raise ValueError("Need disjoint, nonempty train and validation subsets")
    order = list(range(size))
    random.Random(seed).shuffle(order)
    return order[:train], order[train : train + valid]


def prompt_ids(tokenizer, question):
    prompt = f"Question: {question}\nAnswer:"
    return [tokenizer.bos_token_id] + tokenizer.encode(prompt, add_special_tokens=False)


def encode(tokenizer, row, limit):
    prompt = prompt_ids(tokenizer, row["question"])
    answer = tokenizer.encode(" " + row["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prompt) + len(answer) > limit:
        raise ValueError("Sequence exceeds limit; increase it to preserve the complete answer")
    return prompt + answer, [-100] * len(prompt) + answer, len(answer)


def final_answer(text):
    match = re.search(r"####\s*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*$", text)
    return Decimal(match[1].replace(",", "")) if match else None


def loss_weight(valid_tokens, global_tokens, world_size):
    # Each local loss is a mean. Both backends average gradients across ranks.
    return valid_tokens * world_size / global_tokens


def prompt_batches(tokenizer, data, batch_size, rank, world):
    """Shard without duplicating the last examples, then left-pad each decoder batch."""
    prompts = [(i, prompt_ids(tokenizer, data[i]["question"])) for i in range(rank, len(data), world)]
    prompts.sort(key=lambda pair: len(pair[1]))
    for start in range(0, len(prompts), batch_size):
        group = prompts[start : start + batch_size]
        width = len(group[-1][1])
        ids = [[tokenizer.pad_token_id] * (width - len(p)) + p for _, p in group]
        masks = [[0] * (width - len(p)) + [1] * len(p) for _, p in group]
        yield [i for i, _ in group], ids, masks
