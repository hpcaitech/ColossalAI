# Benchmark the shared Qwen3-MoE implementation

Use the existing benchmark protocol in `README.md` and, on Ascend, `ASCEND.md`.
The configurations below explicitly install `MoeHybridParallelPlugin` and verify
the resulting `EPMoELayer` and `MoeHybridParallelZeroOptimizer`. The existing
`zero2_bf16` configuration remains a `LowLevelZeroPlugin` measurement of the model
as built; it does not select this shared MoE path.

## Configurations

| Config | TP | ZeRO | CPU optimizer offload | `offload_writeback_cache` |
| --- | ---: | ---: | --- | --- |
| `moe_zero1_bf16` | 1 | 1 | no | `True` |
| `moe_zero2_bf16` | 1 | 2 | no | `True` |
| `moe_zero1_bf16_offload` | 1 | 1 | yes | `True` |
| `moe_zero2_bf16_offload` | 1 | 2 | yes | `True` |
| `moe_tp2_zero1_bf16_offload` | 2 | 1 | yes | `True` |
| `moe_tp2_zero2_bf16_offload` | 2 | 2 | yes | `True` |
| `moe_tp2_zero1_bf16_offload_temporary_writeback` | 2 | 1 | yes | `False` |
| `moe_tp2_zero2_bf16_offload_temporary_writeback` | 2 | 2 | yes | `False` |

All use BF16, EP=PP=1, HF-eager-compatible combine and no communication or
all-gather overlap. CUDA selects the Torch dispatcher/grouped experts; Ascend
selects the NPU dispatcher/experts and requires Triton-Ascend for fused combine.
CPU execution is rejected rather than silently using a reference expert backend.
Offloaded AdamW uses the benchmark's existing HybridAdam translation.

The existing configuration names retain their writeback-cache default. The two
`temporary_writeback` configurations explicitly disable persistent working-dtype
writeback buffers for CPU offload. They retain synchronous all-gather and may
trade allocation/cast overhead for lower persistent device memory. Use the same
cache policy for both ZeRO stages when comparing their cost; changing the cache
policy as well would confound that comparison. Capacity must still be validated
for the target model, sequence length and device allocation before timing.

`--devices` is the physical device count and must be divisible by TP. The
micro-batch is per independent DP replica: TP partners receive identical inputs,
while different DP replicas use different generator seeds. An untimed collective
checks their input hashes. Eight devices with a TP2 configuration mean TP2/DP4,
so micro-batch 1 trains four independent sequences per update, not eight.

## Validate the wiring before timing the real model

`qwen3_moe_tiny`, size `tiny`, is an offline, random-weight model with two KV
heads. It supports TP1 and TP2 without changing the model_zoo correctness fixture.
Run from a clean checkout with the target runtime installed, using an allocated
device set. The benchmark spawns its own processes; do not wrap it in torchrun.

```bash
export HF_HUB_OFFLINE=1
export HCCL_DETERMINISTIC=true  # Ascend multi-rank validation
export COLOSSAL_BENCHMARK_TRACE_DIR=/path/outside-checkout/traces
python -m tests.kit.benchmark.run \
  --entry qwen3_moe_tiny --size tiny --weights random \
  --config moe_zero2_bf16 --devices 2 --micro-batch 1 \
  --warmup-steps 1 --timed-steps 2 --profile-steps 2 --repeats 1 \
  --out /path/outside-checkout/tiny-dp2.json

python -m tests.kit.benchmark.run \
  --entry qwen3_moe_tiny --size tiny --weights random \
  --config moe_tp2_zero2_bf16_offload --devices 4 --micro-batch 1 \
  --warmup-steps 1 --timed-steps 2 --profile-steps 2 --repeats 1 \
  --out /path/outside-checkout/tiny-tp2-dp2.json
```

These short runs validate the path, not performance. The device regression matrix
is opt-in: `COLOSSAL_RUN_MOE_BENCHMARK=1 python -m pytest
tests/test_benchmark/test_benchmark_moe_device.py -q`. It only uses visible
allocated devices and skips cases that need more. CPU test results and skipped
device cases must not be reported as native-device acceptance.

The JSON retains each rank's TP/DP coordinates, actual batch hash, expert shapes,
component classes, actual ZeRO partitioning, offload state and
`moe_path.offload_writeback_cache`. Path validation rejects a cache policy that
differs between the plugin and its optimizer. On NPU it also
requires successful forward, dInput and dWeight GMM host dispatches. Those
counters are path witnesses, not proof of device kernels; retain a device profile
when accepting native fusion. `--profile-steps` runs additional steps after the
timed and peak-memory interval. With `COLOSSAL_BENCHMARK_TRACE_DIR` set, each rank
and repeat keeps a unique raw Chrome trace and records its path in
`ranks[].timeline.trace_file`. Without it, only the parsed intervals are retained,
as before. Archive those trace files with the JSON; the path alone is not evidence
if the files are later removed.

## Real weights and comparisons

The existing `qwen3_moe --size 30b-a3b` entry pins the model revision, tokenizer and
FineWeb-Edu file in `entries.py`. Populate the standard HF cache in advance; even
random weights still need the real configuration and tokenizer/data. Historical
GSM8K smoke runs use different data and cannot be inserted into this comparison.

Once the tiny device gate passes, measure from a published commit available on
both machines, with the same inputs and settings:

```bash
python -m tests.kit.benchmark.run \
  --entry qwen3_moe --size 30b-a3b --weights pretrained \
  --config moe_tp2_zero2_bf16_offload_temporary_writeback --devices 8 \
  --seq-len 4096 --micro-batch 1 --gradient-checkpointing \
  --warmup-steps 5 --timed-steps 20 --profile-steps 2 --repeats 2 \
  --out /path/outside-checkout/qwen3-moe.json
```

This is a measurement configuration, not a capacity guarantee for a particular
machine. Keep available-device allocation, CANN/driver/container, CPU memory,
model/data hashes, commands and all rank records with the report.

For the ZeRO change's cost, compare the same physical topology with
`--compare config=moe_tp2_zero1_bf16_offload_temporary_writeback`. Both configurations
disable persistent writeback buffers and have overlap
disabled, as the old effective stage-1 implementation did. For the platform
comparison, run the same setup on H20 and Ascend and compare those two JSON files
with `tests.kit.benchmark.scenarios.report --against`; retain its stdout Markdown
as well as the JSON output. These are different comparison questions.

## FLOPs and throughput accounting

Step time still comes from the slowest physical rank. Tokens/s counts each DP
batch once, and per-device throughput divides that result by all physical
devices. Fixed-TP scaling uses device counts divisible by TP, e.g. 2,4,8 for TP2.
The CLI's maximum search supports the selected device count, which must be
divisible by the TP size. TP2 can therefore search on 2, 4 or 8 devices.

Device FLOPs sum the work of every TP shard and divide by logical tokens. The
MoE formula remains the source for MFU; the counter is its cross-check and can
include repeated Router work in TP. It is not a claim of bitwise equality or an
exact accounting of all TP overhead in HFU. NPU GMM counting recognizes only
N2's supported layouts and leaves the existing mismatch warnings intact. A
report with unresolved formula/count warnings is not a final verified MFU report.

Both device and meta counting retain TorchDispatch, all registered/custom matmul
and GMM formulas, and `AttentionCounter`. They replace `FlopCounterMode`'s
`ModuleTracker` with a hook-free tracker whose only parent is `Global`: Global
totals and per-operator counts remain, while module-level attribution is omitted.
This avoids retaining the module/autograd hooks used only for that attribution;
it does not reduce the existing FLOP formula coverage or change the MFU/HFU
definitions. The adapter checks the tracker protocol used by Torch 2.5 and 2.13
and fails explicitly on unsupported protocols, without returning a partial count.

The upstream counter pauses ordinary matmul counting while `AttentionCounter`
counts SDPA, preventing duplicate counts when math-SDPA decomposes into `bmm`.
The hook-free tracker retains this behavior and the Transformers grouped-matmul
fallback formulas. CPU checks cover those combinations; native-device MFU still
requires its own formula/count cross-check.

The upstream `--implementation colossalai_moe` remains available with generic
DP/Gemini configurations. These `moe_*` plugin configurations already replace
experts through Shardformer, so use `--implementation default` with them; applying
both replacement paths is rejected before constructing the model.

Some NPU runtimes keep ordinary linear backward opaque as `aten.matmul_backward`.
The counter adds a shape/mask formula when the installed Torch registry has none;
otherwise those dense gradients would be absent even when all expert GMM phases
were counted. The existing 5% mismatch gate still applies.

In containers that expose only a subset of device nodes, runtime ordinals can
differ from host board numbers. Select the intended host boards first, translate
them to this container's runtime ordinals, and verify the mapping through ACL.
The environment capture uses ACL's user-to-logic-to-physical mapping when the
installed version provides it, with the original environment fallback on older
versions. Retain the host allocation and physical mapping with each run.
