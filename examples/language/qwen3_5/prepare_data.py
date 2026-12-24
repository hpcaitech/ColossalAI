"""Prepare deterministic, document-disjoint FineWeb-Edu streams and GSM8K test questions."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def snapshot(hub, repo, revision=None):
    root = hub / repo
    revision = revision or (root / "refs/main").read_text().strip()
    path = root / "snapshots" / revision
    if not path.is_dir():
        raise FileNotFoundError(f"Missing offline snapshot: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-revision", default="c202236235762e1c871ad0ccb60c8ee5ba337b9a")
    parser.add_argument("--fineweb-revision", help="FineWeb-Edu snapshot SHA (defaults to the cached main ref)")
    parser.add_argument("--gsm8k-revision", help="GSM8K snapshot SHA (defaults to the cached main ref)")
    args = parser.parse_args()
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    hub = args.hub.expanduser().resolve()
    model = snapshot(hub, "models--Qwen--Qwen3.5-9B", args.model_revision)
    corpus = snapshot(hub, "datasets--HuggingFaceFW--fineweb-edu", args.fineweb_revision)
    gsm = snapshot(hub, "datasets--openai--gsm8k", args.gsm8k_revision)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    shards = sorted((corpus / "sample/10BT").glob("*.parquet"))
    if len(shards) < 2:
        raise FileNotFoundError(f"Need at least two sample/10BT parquet shards under {corpus}")
    manifest = {"model": str(model), "gsm8k": str(gsm)}
    data = {}
    for name, shard, count in (("train", shards[0], 524288), ("valid", shards[1], 8192)):
        ids = []
        docs = 0
        for rows in pq.ParquetFile(shard).iter_batches(columns=["text"], batch_size=16):
            for row in rows.to_pylist():
                ids.extend(tokenizer.encode(row["text"], add_special_tokens=False))
                ids.append(tokenizer.eos_token_id)
                docs += 1
                if len(ids) >= count:
                    break
            if len(ids) >= count:
                break
        if len(ids) < count:
            raise ValueError(f"Need {count} tokens from {shard}, found {len(ids)}")
        data[name] = torch.tensor(ids[:count], dtype=torch.int32)
        manifest[name] = {
            "shard": str(shard),
            "docs": docs,
            "tokens": count,
            "sha256": hashlib.sha256(data[name].numpy().tobytes()).hexdigest(),
        }
    tests = sorted((gsm / "main").glob("test-*.parquet"))
    if not tests:
        raise FileNotFoundError(f"Missing GSM8K main/test-*.parquet under {gsm}")
    rows = next(pq.ParquetFile(tests[0]).iter_batches(batch_size=16))
    data["gsm8k"] = [
        {"question": row["question"], "gold": row["answer"].split("####")[-1].strip()} for row in rows.to_pylist()
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
