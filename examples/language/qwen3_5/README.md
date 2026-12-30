# Text-only training for Qwen3.5-9B and Qwen3.8-27B

Both checkpoints use Transformers' `Qwen3_5ForConditionalGeneration`. These examples train the text
parameters in BF16 with a frozen vision tower, disabled KV cache and non-reentrant gradient checkpointing.
The regular ShardFormer policy keeps the HF modules by default. The examples explicitly request CUDA
Gated DeltaNet (GDN) replacements with `ShardConfig(enable_tensor_parallelism=False, extra_kwargs={"fused_gdn": True})`.
They check that all 24 linear attention layers of the 9B model or all 48 of the 27B model were replaced.

## Prerequisites

Run from the root of a ColossalAI source checkout in a CUDA environment with PyTorch 2.13,
Transformers 5.17.0 and Triton. Install the [optional FLA packages](../../../requirements-gdn.lock.txt)
in an environment that has their dependencies. The 9B data preparation and GSM8K fine-tuning also use PyArrow.

```bash
python -m pip install --no-deps --require-hashes -r requirements-gdn.lock.txt
export PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false TRITON_F32_DEFAULT=ieee
export HF_HUB_OFFLINE=1
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
RUN="$(mktemp -d)"
EXAMPLE=examples/language/qwen3_5
```

Use a prepopulated Hugging Face Hub cache. The examples load weights and tokenizers locally.
Each process writes `rank-<rank>.jsonl` and refuses to overwrite an existing log. These verification
runs record metrics and provenance and do not save trained checkpoints.

## Checking the fused path

Set `TRITON_F32_DEFAULT=ieee` before starting Python. The numerical suite registers the fused tiny
models when this setting and the pinned CUDA dependencies are available. A skipped CUDA test does
not establish kernel coverage. Use two visible GPUs for the distributed checks.

```bash
python -m pytest -ra tests/test_shardformer/test_layer/test_gated_delta_net.py \
  tests/test_shardformer/test_model/test_qwen3_5_fused.py \
  tests/test_shardformer/test_model/test_shard_qwen3_5.py \
  tests/test_benchmark/test_qwen3_5_benchmark.py tests/test_examples/test_qwen3_5_data.py
for tier in 0_8b_tiny_conditional 2b_tiny 27b_tiny_conditional; do
  python -m tests.kit.numerics.acceptance --entry "transformers_qwen3_5_${tier}_fused" \
    --out "$RUN/$tier.json"
done
```

The 27B tiny configuration tests an untied output head and three value heads per key head. The
real 27B example below separately checks sharded training. The FP16 checks use the same initial
loss scale of 1024 for both implementations, with the standard numerical tolerances.

For 0.8B or 2B, set `SNAPSHOT` to the local checkpoint directory. The first command compares
BF16 logits and causal cross-entropy directly. The shared three-step check uses a projection of
the outputs for its backward objective and records gradients and first-step weights. The last
command checks two ranks against single-device gradient accumulation.

```bash
ALIGN=tests.test_shardformer.test_model.run_qwen3_5_real
python -m "$ALIGN" --snapshot "$SNAPSHOT" --forward-only --precision bf16 --out "$RUN/forward.json"
for precision in bf16 fp32; do
  PYTORCH_NO_CUDA_MEMORY_CACHING=1 python -m "${ALIGN}_alignment" --snapshot "$SNAPSHOT" \
    --config "shardformer_$precision" --steps 3 --out "$RUN/$precision.json"
done
python -m "${ALIGN}_alignment" --snapshot "$SNAPSHOT" --config shardformer_bf16 \
  --data-parallel --out "$RUN/dp.json"
```

## 9B on one GPU with ZeRO-2 CPU offload

Cache `Qwen/Qwen3.5-9B` at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, at least two
`sample/10BT/*.parquet` shards of `HuggingFaceFW/fineweb-edu`, and the `main` train and test parquet
files of `openai/gsm8k`. The datasets use each cached `refs/main` by default. Use `--fineweb-revision`
and `--gsm8k-revision` with snapshot SHAs to reproduce a specific manifest.

```bash
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
python "$EXAMPLE/prepare_data.py" --hub "$HF_HUB_CACHE" --out "$RUN/data.pt"
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 "$EXAMPLE/train_9b.py" \
  --data "$RUN/data.pt" --out "$RUN/smoke" --steps 2 --length 128 --kernel-audit
```

The smoke run checks finite loss, a changed weight probe and CPU placement of the FP32 master weights
and both AdamW moments. Allow about 100 GiB of host RAM for those weights and moments alone, plus
memory for loading, gradients and temporary buffers. The data manifest records the snapshot paths,
source shards and hashes of the training and validation token streams.

### Paired GSM8K evaluation

```bash
for mode in fused reference; do
  flags=()
  if [ "$mode" = reference ]; then flags+=(--reference); fi
  CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 "$EXAMPLE/train_9b.py" \
    --data "$RUN/data.pt" --out "$RUN/$mode" --gsm8k-sft --steps 64 --batch 8 \
    --lr 5e-6 --eval --eval-every 16 --kernel-audit "${flags[@]}"
done
```

Both runs use eager full attention and the same ZeRO-2 optimizer with PyTorch AdamW. The
`--reference` path uses the [HF numerical reference](../../../tests/kit/model_zoo/transformers/qwen3_5_reference.py)
to force the original PyTorch GDN even when FLA is installed. `--kernel-audit` counts Triton score
kernel launches. The fused path must launch both forward and backward kernels, while the reference
must launch neither.

With these arguments, training covers the first 512 training rows once, validation covers the next 128,
and testing covers rows 16–143 of the test split (zero-based). Split hashes include the tokenized prompts
and answers. The script rejects overlapping questions across splits. The loss covers only the numeric
answer and EOS. Evaluation records validation answer NLL every 16 steps and greedy numeric answers
before and after training, with a 12-token generation limit. Interpret the results as a small answer-only
comparison.

### Throughput and memory

Use the [benchmark runner](../../../tests/kit/benchmark/README.md) for performance measurements.
Its 9B entry uses synthetic text, SDPA and HybridAdam for the offloaded optimizer. Keep those
measurements separate from the answer-only training logs.

```bash
CUDA_VISIBLE_DEVICES=0 python -m tests.kit.benchmark.run \
  --entry transformers_qwen3_5_9b_text --size 9b --config zero2_bf16_offload \
  --devices 1 --seq-len 512 --micro-batch 1 --gradient-checkpointing \
  --implementation fused --compare implementation=default --out "$RUN/benchmark.json"
```

## 27B Gemini ZeRO-3 smoke test

Cache `Qwen/Qwen3.8-27B` at revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.
Run on one host with eight visible GPUs and enough host memory to load the checkpoint on each rank.
This example uses the tokenizer and a fixed text prompt, so it does not need the 9B data files.

```bash
torchrun --standalone --nproc-per-node=8 "$EXAMPLE/train_27b_zero3.py" \
  --out "$RUN/zero3" --steps 2 --seq-len 128
```

The script checks an eight-rank sharding group, finite losses and a HybridAdam state update on every
rank at every step. All ranks use identical input. These checks cover the training and sharding path
only. Two updates on a fixed prompt do not measure convergence.
