# Qwen3 MoE on eight Ascend NPUs

These training and resume recipes require the independent MoE ZeRO-2
synchronization and MoE checkpoint restoration fixes in addition to the Ascend
backend. The backend-only PR does not yet satisfy those prerequisites. Integrate
both fixes before running the commands below; Gemini is not required for this
ZeRO-2 recipe.

This example reproduces the December 2026 smoke run of Qwen3-30B-A3B-Base. It uses BF16, TP=2, DP=4, EP=1, ZeRO-2, and CPU AdamW. Each TP pair sees the same two examples per step. The two checkpointed forwards feed one backward, for eight distinct examples per optimizer update. The scripts fix the topology, model shape, dataset digest, optimizer, and step counts.

Run the commands from this directory with this checkout installed in the active Linux environment. The original run recorded PyTorch `2.13.0+cpu`, torch_npu `2.13.0.rc1`, and Transformers `5.17.0`. The eight local ranks need access to the same model, data and output directories. Allow host RAM for CPU optimizer state and at least 62 GB of free storage for the exported weights.

### Prepare the inputs

Set `MODEL` to the local safetensors snapshot of `Qwen/Qwen3-30B-A3B-Base` at revision `1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9`, `DATA` to the frozen UTF-8 JSONL path, and `OUT` to the output parent directory. If you already have the frozen fixture, skip its generation. To generate it, set `PARQUET` to the local `main/train` Parquet file of `openai/gsm8k` at revision `740312add88f781978c0658806c59bc2815b9866`. Run this with `pyarrow` and `tokenizers` installed.

```bash
python - "$PARQUET" "$MODEL/tokenizer.json" "$DATA" <<'PY'
import json
import sys
from pathlib import Path
from pyarrow.parquet import ParquetFile
from tokenizers import Tokenizer

parquet, tokenizer, out = sys.argv[1:]
encoder = Tokenizer.from_file(tokenizer)
batch = next(ParquetFile(parquet).iter_batches(batch_size=400, columns=["question", "answer"]))
with Path(out).open("xb") as writer:
    for index, row in enumerate(batch.to_pylist(), start=1):
        prefix = encoder.encode("Question: " + row["question"] + "\nAnswer:", add_special_tokens=False).ids
        answer = encoder.encode(" " + row["answer"], add_special_tokens=False).ids + [151643]
        record = dict(source_row=index, input_ids=prefix + answer, labels=[-100] * len(prefix) + answer)
        writer.write((json.dumps(record, separators=(",", ":")) + "\n").encode("ascii"))
PY
python tp2_50.py --check-data --data "$DATA"
```

The input check expects SHA256 `e713a8e3a5a82c38989103a05e66fd467972b87232320c6301613fda38d127de`, 400 records, 76,869 input tokens, and 51,091 supervised tokens.

### Run the one-step check and the 50-step smoke test

```bash
export GLOO_SOCKET_IFNAME=lo HCCL_SOCKET_IFNAME=lo HCCL_DETERMINISTIC=true
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
torchrun --standalone --nproc-per-node=8 tp2_real.py \
  --model "$MODEL" --data "$DATA" --out "$OUT/one-step" --checkpoint-joint
torchrun --standalone --nproc-per-node=8 tp2_50.py \
  --model "$MODEL" --data "$DATA" --out "$OUT/train-50" --checkpoint-joint --proof "$OUT/one-step"
python checkpoint_tp2.py verify --model "$OUT/train-50/model" --out "$OUT/train-50/readback.json"
```

Use fresh output directories. The 50-step run reads the eight one-step rank logs, verifies the matching mode and first batch (797 supervised tokens), then starts again from the original model weights. Each run records one JSONL per rank. The 50-step run also produces `steps.csv`, `summary.json`, `loss.svg`, and BF16 model weights in the original HF shard layout. The final command independently rereads every exported file and compares its digest with the export manifest. The export contains model weights only.

### Check the topology with a tiny model

This check uses generated inputs and requires no model snapshot or dataset. Four local NPUs exercise TP=2, DP=2, EP=1. The test checks TP groups, expert sharding, the optimizer stage, CPU offload and a training update against HF eager. Each rank writes its result into the fresh output directory.

```bash
export GLOO_SOCKET_IFNAME=lo HCCL_SOCKET_IFNAME=lo HCCL_DETERMINISTIC=true
torchrun --standalone --nproc-per-node=4 tp2_tiny.py --out "$OUT/tiny-four-ranks"
```
