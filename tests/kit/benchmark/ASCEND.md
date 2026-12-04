# Benchmark on Ascend 910B2

The framework in this directory runs on Ascend as it does on CUDA: it reaches the device through
`colossalai.accelerator`, and `metrics/compute.py` already carries the 910B2's peaks. This page is the part that is
not in `README.md`: how to run it on a shared Ascend host, what the NPU line owes, and which figure the reports do
not yet carry. Read `README.md` first — everything there applies here unchanged.

## What the NPU line delivers

Two reports of the same model under the same setup, one on an H20 and one on a 910B2, and the comparison between
them. The line's charter is not to claim a performance figure for the hardware; it is to show that ColossalAI on
Ascend does the same work as ColossalAI on a GPU. MFU is read against the measured peak, not the nominal one.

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

## What these reports do not carry on Ascend

**The communication share.** `metrics/parallel.py` derives it from the device timeline that
`runner/timeline.py` builds from a Chrome trace, and `runner/timeline.profile` only profiles on CUDA. The
reason is not that the Ascend profiler is missing — `torch_npu.profiler` has the same `profile(activities=...)`
and `export_chrome_trace` shape — but that its trace is categorized differently. Measured here on a 910B2
(CANN 9.1.0, torch_npu 2.13.0rc1), a trace of annotated steps contains:

| Category | What the CUDA parser wants |
| --- | --- |
| `cpu_op`, `enqueue`, `dequeue`, `async_task_queue`, `HostToDevice`, `async_npu` | `gpu_user_annotation` for a step, `kernel` for a kernel |

So `spans_from_trace` would find no steps and no kernels rather than a wrong number. A `record_function("benchmark/step0")`
annotation does appear, but as `cpu_op`: a host-side span, where the CUDA path uses the annotation already projected
onto the device timeline. Reading the share on Ascend therefore means correlating the host annotation to its device
work, not renaming a category — which is why this is left undone rather than approximated. `COMMUNICATION_KERNELS`
in that module already lists `hccl`, so the kernel-matching half needs nothing.

Single-device reports are unaffected: a one-rank run has no communication to attribute.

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
was flagged, and the two differ by 8% in throughput — other people's jobs come and go on the host between runs. A
flagged run is not a run to explain away; measure it again. Boards that were busy when you started the search are
also the reason `--scaling` over 8 boards is the scenario to plan a quiet window around rather than to retry.
