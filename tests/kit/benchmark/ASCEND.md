# Benchmark on Ascend 910B2

The framework in this directory runs on Ascend as it does on CUDA: it reaches the device through
`colossalai.accelerator`, and `metrics/compute.py` already carries the 910B2's peaks. This page is the part that is
not in `README.md`: how to run it on a shared Ascend host, what the NPU line owes, and how the figures that come
from the Ascend profiler are read. Read `README.md` first — everything there applies here unchanged.

## What the NPU line delivers

Two reports of the same model under the same setup, one on an H20 and one on a 910B2, and the comparison between
them. The line's charter is not to claim a performance figure for the hardware; it is to show that ColossalAI on
Ascend does the same work as ColossalAI on a GPU. MFU is read against the measured peak, not the nominal one.

## The entry needs a benchmark spec before any of this runs

`--entry` does not take every model_zoo name. The entry has to carry a `BenchmarkSpec` — the sizes the model is
actually trained at, how one batch is built, and the closed FLOPs formula the MFU is read against — and without one
the command stops before it takes a board:

```
ValueError: transformers_qwen3_5_for_conditional_generation declares no ModelAttribute.benchmark
```

Four names carry one today, and they do not all live in the same place: `config/model.py:spec_of` looks in
model_zoo first and then in `tests/kit/benchmark/entries.py`.

| `--entry` | where its spec is written | `--size` |
| --- | --- | --- |
| `transformers_qwen3_for_causal_lm` | `tests/kit/model_zoo/transformers/qwen3.py` | `0.6b`, `1.7b`, `8b` |
| `transformers_llama_for_causal_lm` | `tests/kit/model_zoo/transformers/llama.py` | `1b`, `8b` |
| `qwen3_moe` | `tests/kit/benchmark/entries.py` | `30b-a3b` |
| `wan2_2_ti2v` | `tests/kit/benchmark/entries.py` | `5b` |

### Qwen3-MoE has an entry, and it reaches the Hub

`qwen3_moe` is ready to measure at `30b-a3b`, with `moe_decoder_flops_per_token` and `count_on_device=True`, so
the routed FLOPs are counted where the routing runs rather than assumed from the dense shape. What it does not
have is a configuration written out in the repository, and that changes what the command needs: **`--weights
random` does not make this entry offline.** The model is still built through `AutoConfig.from_pretrained`, and its
batches come from `PackedText`, which needs the tokenizer and one `fineweb-edu` parquet file as well. Point
`HF_HUB_CACHE` at a cache that already holds all three, or populate it once from a host that can reach the Hub; an
Ascend host that cannot will fail while building the model, before it measures anything.

`transformers_qwen3_for_causal_lm` is the contrast: its spec writes the configuration out in `qwen3.py`, so
`--weights random` there needs no download at all. That is why the measured example further down this page uses
it.

### Adding one for a model that has none

Follow `qwen3.py`: a dict of sizes, the default sequence length, and the FLOPs formula.

```python
benchmark = BenchmarkSpec(
    models={size: qwen3(size) for size in QWEN3_SIZES},
    seq_len=4096,
    flops_fn=decoder_flops_per_token,
)
model_zoo.register(..., model_attribute=ModelAttribute(has_control_flow=True, benchmark=benchmark))
```

Two choices in it are worth making deliberately rather than by copying.

**Which FLOPs formula.** `metrics/compute.py` carries `decoder_flops_per_token` and
`moe_decoder_flops_per_token`. A mixture-of-experts model counted with the dense formula reports an MFU that is
wrong by roughly the ratio of its total experts to its routed ones, and nothing downstream can detect that from
the number alone.

**model_zoo or `entries.py`.** `entries.py` is for a model that has no model_zoo entry yet, and its own docstring
gives the reason to prefer it in that case: other tests select model_zoo entries by substring (`"transformers_qwen3"`),
so an entry added there to be benchmarked is also picked up by suites that were not asking for it. When the model
does get a model_zoo entry, the spec moves there and the `entries.py` one goes away.

## Running one measurement

```bash
python -m tests.kit.benchmark.run --entry <your entry> --size <size> --config zero2_bf16 \
    --micro-batch 1 --weights random --out qwen3-0.6b-910b2.json
```

Nothing in the command is Ascend-specific. What is Ascend-specific is the host.

### Take an idle board, and take it the way the rest of this repository does

This host is shared with other people's training jobs, and a board that is busy will both spoil the measurement and
slow down its owner. Do not pin a board by hand. Ask `tests/kit/npu_devices.py`, which the nightly run and the pull
request gate already share, and hold the device pool's lock while you run:

```bash
card=$(python -c "from tests.kit.npu_devices import choose_cards; print(choose_cards(None, None, 1)[0])")
flock -w 120 "$COLOSSAL_NPU_LOCK" env ASCEND_RT_VISIBLE_DEVICES=$card python -m tests.kit.benchmark.run ...
```

`choose_cards` reads `npu-smi` twice, two seconds apart, and takes only the boards that look free in both: one
reading cannot tell a free board from one between two steps of somebody else's job. Two things it cannot do, which
are the operator's to watch: `npu-smi` does not show a board somebody is about to take, and nobody else on the host
takes that lock.

The report is not defenceless either — it records how much device memory was in use when the run started and flags
a run that began on an occupied board — but a run that starts on a busy board can simply run out of memory before
reaching that check.

### Scenarios

The four scenarios of `README.md` all work. `--scaling` needs that many idle boards at once, which on a shared host
is the scenario to plan around rather than retry.

## The cross-device comparison

```bash
python -m tests.kit.benchmark.scenarios.report qwen3-0.6b-910b2.json --against qwen3-0.6b-h20.json \
    --out 910b2-vs-h20.json
```

The two runs must differ in the machine and in nothing else, and the report checks that: `scenarios/compare.py`
refuses a pair that does not differ in exactly one field — the device count included — and a pair that ran
different commits still renders, with a warning that the difference is not only the machine.

**Run both sides from a git checkout.** The commit is read from the repository the code sits in, so a tree
unpacked from an archive reports `unknown`, and the comparison then warns that the difference is not only the
machine. Clone the branch on the GPU host rather than copying a tree to it; `git bundle` from this repository does
not work, because the checkout here is shallow and the bundle references parent commits it does not carry.

### The order the two halves go in

The comparison is strict about the two runs matching, so most of the work is making them match before measuring
rather than reconciling them afterwards.

1. **Push the commit first.** Both sides report the commit of the checkout they ran from, and a pair that ran
   different commits still renders — with a warning that the difference is not only the machine, which is enough
   to make the report not worth submitting. Measure from a commit that exists on both machines.
2. **Keep the same command on both sides**, including `--devices`: the device count is one of the fields that
   must match, so an 8-device Ascend run and a 4-device GPU run are refused rather than compared.
3. **Write the output outside the checkout.** `repository_state()` (in `tests/kit/numerics/trace.py`, which
   `run.py` imports) reads `git status --porcelain`, and that counts untracked files, so a JSON report left in
   the tree from the previous run marks the next one `(dirty tree)`.
4. **Catch the Markdown.** `report --against` writes only JSON to `--out`; the table goes to stdout, so redirect
   it or you keep the machine-readable half and lose the readable one.

`report --against` is post-processing: it needs torch but no board, so the comparison itself does not queue for
the device pool.

## How the communication share is read on Ascend

`metrics/parallel.py` derives the share from the device timeline that `runner/timeline.py` builds from a Chrome
trace. `spans_from_trace` reads the CUDA trace; `spans_from_npu_trace` reads the Ascend one. Both return the same
three things — each step's range on the device, and the device time in which communication and other kernels ran —
so the metric has one definition and only the reading differs. In particular `exposed` is still derived by
`metrics/parallel.py`, by subtracting compute from communication, on both devices.

The two traces say the same thing differently. Measured on a 910B2 (CANN 9.1.0, torch_npu 2.13.0rc1):

| | CUDA | Ascend |
| --- | --- | --- |
| Trace shape | `{"traceEvents": [...]}` | a bare JSON array |
| `ts` | number | string, to keep digits a float would round |
| A step | `gpu_user_annotation`, already projected onto the device timeline | `cpu_op` on the host; the projection is not in the trace |
| A kernel | `cat == "kernel"` | `ph == "X"` in the process metadata names `Ascend Hardware`, with `args["Task Type"]` |
| Communication | a `kernel` whose name holds `nccl` | its own process, `Communication`, tasks named `hcom_*` |

**Two of those are worth stating plainly, because guessing either one wrong produces a plausible number rather than
no number.**

*Communication is recognized by its process, not by its name.* Nothing on the Ascend device timeline is named
`hccl`: an all-reduce appears as `hcom_allReduce__612_0_1` in the `Communication` process, while the name `HcclAllreduce`
appears only host-side, on `cpu_op`, `enqueue` and `dequeue`. Matching `COMMUNICATION_KERNELS` against device task
names therefore finds nothing at all.

*A step's device range comes from the flows, not from a correlation id on the annotation.* Neither `cpu_op` nor the
device tasks carry a correlation id — only `enqueue` and `dequeue` do. What links the two timelines is the
`async_npu` flow pair: its `s` event sits on the host at the call that launched the work, its `f` event on the device
at the task itself. A task belongs to the step whose annotation contains the host end of its flow, and a step's
range on the device is from the first of its tasks to the last. So the annotation being host-side is not an
obstacle: the flow carries the projection the CUDA profiler does for us.

The Ascend profiler also publishes its own `Overlap Analysis` process, with `Computing`, `Communication`,
`Communication(Not Overlapped)` and `Free` lanes. The reports do not read it — that would give Ascend a different
definition of the metric than CUDA has — but `npu_overlap_analysis` returns its lane totals, which is how the
derivation above is checked against the profiler's own: on a single-rank trace the lanes agree to a fraction of a
microsecond (communication 8.25 against 8.30, compute 396.00 against 396.12, the difference being the overlap that
`union` does not double-count).

### Read the share against the efficiency before concluding from it

The share is measured on `PROFILED_STEPS` steps run *after* the timed ones, not on the timed steps, so it is not a
decomposition of the step time the rest of the report describes. Measured here, 1/2/4 boards: communication 0.8% /
50.7% / 66.3%, exposed 0.7% / 35.0% / 47.6%, against scaling efficiency 100% / 90.0% / 88.8%. A device said to wait
47.6% of a step whose throughput only fell 11% is a tension, not a finding, and the CUDA side shows the same shape
(an H20 at 4 devices: 20.5% communication, 16.5% exposed, efficiency 102%). Treat the share as a pointer to where
to look, not as the quantity that explains the efficiency.

## What these reports do not carry on Ascend

**Current clock and drawn power.** `runner/environment.py` records the board's driver, nominal AI core clock and
core count, and deliberately not its current clock or power: the capture runs after the timed steps, with the board
back at idle, so both would be idle readings. What the board gave up under its 400 W cap is already carried by the
measured peak in `metrics/compute.py`.

## A measured example

`transformers_qwen3_for_causal_lm` at `0.6b`, `zero2_bf16`, sequence 4096 × micro-batch 1, random weights, one
device, 5 warmup and 20 timed steps twice — the same commit and the same command on both machines:

| machine | Tokens/s per device | MFU (measured peak) | Step time | Peak reserved | Repeat spread |
| --- | --- | --- | --- | --- | --- |
| Ascend910B2 | 9,568 | 16.4% | 428.1 ms | 30.15 GiB | 1.9% |
| NVIDIA H20 | 14,480 | 51.3% | 282.9 ms | 28.77 GiB | 0.1% |

Read it as a shape, not as a result for your model: it is a 0.6 B model at one micro-batch, chosen because it needs
no weights from the network, and the GPU side ran from a source tree with no compiled extensions. The FLOPs formula
and the counter agreed to +0.00% on both sides, so neither report carries an unverified MFU.

### Expect to repeat a run on this host

The repeat spread above is 1.9%, under the 5% at which a report declares the machine unstable and its numbers
incomparable. It is not reliably that low: the run before it, same command and same commit, came back at 15.2% and
was flagged, and the two are 0.8% apart in throughput — the spread moved by an order of magnitude while the number
it qualifies barely moved, because other people's jobs come and go on the host between runs. A
flagged run is not a run to explain away; measure it again. Boards that were busy when you started the search are
also the reason `--scaling` over 8 boards is the scenario to plan a quiet window around rather than to retry.

## Checking the measurement against an independent method

The framework's protocol is verified on CUDA by measuring the same run a second way and requiring both to agree
within 2% (step time against the profiler's device timeline, peak memory against `nvidia-smi` polling). The same
two checks on a 910B2, one board, `transformers_qwen3_for_causal_lm` 0.6b at `zero2_bf16`: step time **-0.315%**,
peak memory **0.003%**. Three things make the difference between that and a number that looks wrong.

**Put the profiler around the timed steps, not beside them.** A report's `timeline.steps` describes the
`profile_steps` run *after* the timed ones, so comparing them with the reported step time compares different
steps: here the profiler costs about **+48%** of a step (371-422 ms without it, 549 ms with it), which shows up
as a 45% gap that is not a measurement error. Every step is annotated with `record_function`, so profiling the
timed loop itself gives each `step_s` a device-timeline counterpart for the same step. Per step the device range
then came out 0.28-0.32% shorter than the host timer, the host side's trailing `synchronize()` falling outside
the annotation.

**`npu-smi` and torch do not count the same memory.** `npu-smi`'s HBM-Usage is against the whole 65,536 MiB of
the board, while `torch.npu.mem_get_info()` reports a total of 62,420 MiB: the 3,116 MiB difference is held by
the driver and is never visible to the allocator, so `device_peak` does not include it. Subtract the difference
of the two totals — both are recorded — before comparing, or a run that agrees to 0.9 MiB will look 9.9% apart.

**Do not poll `npu-smi` during a run whose timing you intend to use.** One `npu-smi info` takes about 1.3 s, and
the run polled for the memory check came back with a 13.6% repeat spread and was flagged. The peak is a plateau,
so a 1.3 s interval finds it; the step times from that run are not usable, and the step-time check above is a
separate run.
