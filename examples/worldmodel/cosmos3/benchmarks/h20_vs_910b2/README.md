# Cosmos3-Edge DROID SFT on NVIDIA H20 and Ascend 910B2

With online VAE encoding, the ColossalAI run on eight Ascend 910B2 NPUs
processed **9.14 samples/s**. The historical `cosmos-framework` run on eight
NVIDIA H20 GPUs processed **6.16 samples/s**. That gives a throughput ratio of
**1.48×** and a **32.6% reduction in mean step time** for the 910B2 run.

Both runs used two nodes with four accelerators per node and a global batch
of 8,064 samples (24 samples per rank per microstep × 42 microsteps × 8 ranks).
Both started from Cosmos3-Edge base weights and used DROID success windows,
resolution 480, seed 42, BF16, full activation checkpointing and EMA.

The systems differed in hardware, training software, parameter freezing and
checkpoint activity. The throughput ratio describes the complete systems
and cannot isolate the effect of any one optimization. See the
[Edge configuration notes](../../upstream/README.md) for the recipe details.

## Online measurements

We excluded the first step to reduce startup effects and compared steps
2–50, giving **49 optimizer updates per system**.

| Metric | H20 | 910B2 |
| --- | ---: | ---: |
| Mean step time | 1,308.6 s | 882.5 s |
| Median step time | 1,294.7 s | 881.1 s |
| Minimum–maximum | 1,234.5–1,439.5 s | 875.5–909.6 s |
| Global throughput | 6.16 samples/s | 9.14 samples/s |
| Throughput per accelerator (global ÷ 8) | 0.77 samples/s | 1.14 samples/s |

We used the rank 0 iteration timer on H20 and the maximum `perf.step_ms`
across all eight ranks on 910B2. We divided 8,064 by the mean step time in
seconds to obtain global throughput. The H20 startup log reports the global
batch size, and the 910B2 rank records confirm it for every update. Ratios
use unrounded means. Each system contributed one run to this comparison.

![Figure 1. Mean online step times and the 910B2 timing breakdown.](figures/fig1_step_breakdown.png)

A separate six-step check gave the same **1.48×** throughput ratio.
Excluding the first step, mean times were **1,300.3 s** on H20 and
**878.4 s** on 910B2.

## Memory and throughput

![Figure 2. Online throughput and peak memory per accelerator.](figures/fig2_throughput_memory.png)

| Memory source | Peak allocated | Peak reserved |
| --- | ---: | ---: |
| H20 DeviceMonitor (reported maximum) | 36.46 | 41.25 |
| 910B2 allocator (maximum across ranks) | 43.46 GiB | 51.66 GiB |

The 910B2 allocator reserved up to **84.7%** of the 60.96 GiB visible to
the runtime. Total device usage peaked at 52.70 GiB in the end-of-step
records and 53.10 GiB in the separately sampled run summaries.

## Cost per training sample

![Figure 3. Estimated cost per training sample for hourly rental and purchase amortization.](figures/fig3_cost_comparison.png)

For two eight-accelerator systems processing the same workload, the cost per
sample ratio is the price ratio divided by the measured throughput ratio
(9.14 / 6.16 = 1.483×):

```
cost_per_sample(910B2) / cost_per_sample(H20)
    = (price_910B2 / price_H20) / 1.483
```

At equal prices, 910B2 costs **0.674×** as much per sample (32.6% lower); the
break-even price ratio is **1.483×**. Figure 3 marks the two dated price ratios
below against that break-even line.

| Cost basis (8 accelerators) | H20 | 910B2 | Price ratio | Cost per sample ratio | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hourly rental | ¥96.00/h | ¥33.60/h | 0.350 | **0.236×** | **76.4%** |
| Purchase, equal hours of use | ¥2.15M | ≈¥1.20M | 0.558 | **0.376×** | **62.4%** |

**Hourly rental (same price list).** [Gongji Computing's official bare-metal
price list](https://www.suanli.cn/product/metal/) (accessed 2026-12-26) lists
the 8-card hourly package at **¥96.00/h** for `H20-96GB` and **¥33.60/h** for
`昇腾910B2 64GB`. Both entries come from the same list and the same platform,
so the rental ratio is directly comparable: 33.60 / 96.00 = 0.350, giving
0.236× the H20 cost per sample (76.4% lower). These are list prices for
8-card hourly packages; they exclude volume discounts, power, facilities,
operations, storage or networking beyond the listed machine, can change over
time, and are not contract prices.

**Purchase (dated whole-system quotes).** Two public eight-card bare-metal
quotes, separated in time and not identical in configuration, give:

- **H20**: **¥2.15 million** per system (215万元; [SMM (Shanghai Metals Market), 2026-11-26
  17:11](https://news.smm.cn/news/7OGCXXI2TMO3BO3T5PKGMR7UC3DJVDHJVK63LCA)):
  three HGX systems quoted at 215万元 each, each with 8× H20 96GB modules,
  dual Intel 8468V CPUs, 16× 64GB DDR5, 4× CX-7 NDR200 200G dual-port IB NICs
  and a 3-year warranty (about 26.9万元 per accelerator).
- **910B2**: **≈¥1.20 million** per system (约120万元; [SMM (Shanghai Metals Market), 2026-09-22
  14:08](https://news.smm.cn/news/104128876)): the article cites a
  private-channel price of about 120万元 for an eight-card Ascend 910B2
  system and, separately, an operator procurement reference of about 100万元
  with a 10-year depreciation assumption.

Assuming both systems accumulate the same effective hours of use and have zero
residual value, purchase cost per sample scales with system price divided by
the throughput ratio: (1.20 / 2.15) / 1.483 = 0.376× the H20 cost per sample,
**62.4% lower**. Using the article's 100万元 operator procurement reference
instead of 120万元 gives 0.314× (68.6% lower). The 120万元 private-channel
quote is the main purchase point.

These are dated public quotes, not market medians, official list prices
(MSRP), or a complete total-cost-of-ownership comparison. The two purchase
quotes are about two months apart and differ in configuration and warranty
conditions (the H20 quote includes three-year warranty and full system
specifications; the 910B2 article gives a private-channel whole-machine
price without comparable configuration or warranty details). Power,
facilities, operations, maintenance and residual value are excluded on both
sides. The rental comparison is cleaner because both prices come from the
same list on the same day, but it is an hourly package list price rather than
a negotiated rate.

## Where the time went

### 910B2 stage timings

We averaged each stage over 392 rank records. These averages describe
a typical rank, while the end-to-end measurement uses the slowest rank
for each update.

| Component | Mean seconds per rank per step | Source |
| --- | ---: | --- |
| Online VAE encoding | 391.26 | `data.vae_ms` |
| Other input packing | 27.84 | `data.pack_ms` minus `data.vae_ms` |
| Data loader wait | 66.55 | `data.wait_ms` |
| Forward and loss | 89.79 | `perf.forward_ms` |
| Backward, including recomputation | 306.65 | `perf.backward_ms` |
| Optimizer, EMA and gradient clearing | 0.27 | `perf.optim_ms` |

Forward and backward together took **396.44 s** per step. Including the
optimizer brings the model update to **396.70 s**. In Figure 1, “Other”
includes input packing outside the VAE and a 0.11 s timing residual.

### Online VAE encoding

VAE encoding accounted for about **45% of step time** on both systems.
The 910B2 breakdown uses the main comparison data. For H20, we used
the available stage timings from steps 52–270, before a checkpoint timeout.

| Timing | H20 | 910B2 |
| --- | ---: | ---: |
| Mean step time | 1,330.7 s | 882.5 s |
| Mean VAE time | 597.3 s | 391.3 s |
| VAE share of mean step time | 44.9% | 44.3% |
| Remaining time after subtracting VAE | 733.4 s | 491.2 s |

H20 spent **206.0 s more** per update on VAE encoding (**1.53×**).
The remaining time was **242.2 s longer** (**1.49×**) and includes data
handling, model computation and communication. The H20 log provides no
separate DiT or data-wait timer.

![Figure 4. Mean step times and the differences in VAE encoding and other work.](figures/fig4_time_difference.png)

Figure 4 accounts for the 22.1 s difference between the two H20 means
when relating the component times to the **426.2 s** overall gap.

### Estimated impact of removing VAE encoding or data wait

These estimates subtract one timer from the corresponding mean step time,
holding all other work fixed and assuming zero replacement overhead.

| Hypothetical change | System | Remaining time per step | Estimated throughput |
| --- | --- | ---: | ---: |
| Subtract VAE time | H20 | 733.4 s | 11.00 samples/s |
| Subtract VAE time | 910B2 | 491.2 s | 16.42 samples/s |
| Subtract only data loader wait | 910B2 | 815.9 s | 9.88 samples/s |

We did not benchmark an offline cache or a faster data loader. A cache
adds storage and loading costs and preserves the augmentation used to
create each latent. Host wait can overlap device work, so reducing it
may save less wall time than the table suggests.

## Loss and compute estimates

The H20 column uses the loss printed by rank 0. The 910B2 column averages
`loss.total` over all eight ranks per step, each contributing 1,008 samples.
The H20 log does not establish the same reduction over microsteps and ranks.

| Logged objective | H20 | 910B2 |
| --- | ---: | ---: |
| Main comparison, mean | 3.7942 | 3.5937 |
| Main comparison, final update | 2.5428 | 2.3029 |
| Short check, last three updates | 5.25 → 14.65 → 18.89 | 10.02 → 7.06 → 5.45 |

Loss rose toward the end of the short H20 run. The logs do not confirm
identical action head initialization or sample order. These values alone
cannot establish numerical equivalence or convergence.

The 910B2 trainer estimated **80.19 PFLOP per rank per step** on average,
including 11.75 for forward, 35.17 for backward with recomputation and 33.26
for VAE encoding. The mean of `perf.tflops` was **90.88 TFLOP/s**. The mean
of `perf.mfu` was **25.68%** using the trainer's 353.9 TFLOP/s denominator.
These are [trainer estimates](../../../cosmos3_harness/training_metrics.py),
including work outside the model. For each record, divide `perf.flops` by
the rank's step time in seconds and by 10¹², then divide by
`perf.peak_tflops_per_npu` for the utilization fraction.

Across all eight ranks, the 910B2 logs record 26.19 million tokens per step
on average (156,612 autoregressive and 3,117,744 generation tokens per rank).
H20 recorded 29.76 million tokens per step in its stage logs.
The logs do not establish common padding, token counting or FLOP accounting,
so we use samples/s for the cross-system comparison.

## Evidence and verification

The files below are sanitized extracts. CSV rows preserve the selected
numeric values, with one row per H20 update or per 910B2 rank and update.
Configuration extracts retain relevant settings and omit machine and user
identifiers. We excluded partial console aggregates, operational state,
unrelated messages and stack traces. The logs do not identify the exact
source revision for either run.

| Evidence | Contents |
| --- | --- |
| [H20 main run](logs/h20_50_steps.csv) and [short check](logs/h20_6_steps.csv) | Rank 0 time and loss, with checkpoint starts flagged |
| [H20 stage timers](logs/h20_stage_timers.csv) | Step, VAE and data preparation times |
| [H20 run excerpts](logs/h20_run.txt) | Configuration, memory statistics and checkpoint events |
| [910B2 main run](logs/910b2_50_steps.csv) and [short check](logs/910b2_6_steps.csv) | 400 and 48 rank records, respectively |
| [910B2 settings](logs/910b2_run.json) and [rank summaries](logs/910b2_rank_summary.csv) | Selected manifest fields, completion status and sampled device peaks |

To check file integrity, run `shasum -a 256 -c SHA256SUMS` in this directory.
To reproduce the primary comparison, exclude the first update in both
main files. For 910B2, group by step, verify eight distinct ranks
and 8,064 samples, then take the maximum `perf.step_ms` divided by 1,000.
Average the resulting 49 times and the 49 H20 `step_s` values separately.
Divide the H20 mean by the 910B2 mean to obtain the throughput ratio.

For the H20 breakdown, average `step_s` and `vae_avg_s` over the 219
updates before the failed checkpoint. The `prepare_data` timer overlaps
VAE encoding, so it is excluded from the sum.
