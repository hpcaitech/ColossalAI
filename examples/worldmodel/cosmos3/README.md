# Cosmos 3 DROID Vision+Action SFT

This example follows `action_policy_droid_nano` with the diffusers Cosmos 3 model and ColossalAI two-way attention. It trains the generation tower and action heads while freezing the AR tower. It supports Ascend and CUDA; the accelerator chooses the device and communication backend, independently of the attention and optimizer choices.

## Getting started

The rest of this file is the contract: what each flag means and what was measured. This section is the path
through it -- what to install, what has to be on disk, one command that proves the install, the recipe that was
actually trained, and what a resume refuses to do.

### What it runs on

The accelerator chooses the device and communication backend. The recipe in this file was trained on **six
nodes of eight Ascend 910B2 (64 GB)**; CUDA is supported by the same entry. One card is enough for the smoke
run below, and the tests under `tests/` run on CPU.

### Install

To reproduce the environment the published training ran in, rather than to assemble a working one, start from
the Ascend base image **by digest** and install
[requirements-training-env.txt](requirements-training-env.txt):

```bash
docker run -it --privileged --network host --shm-size 32g \
    -v /your/work:/work \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    m.daocloud.io/docker.io/ascendai/torch-npu@sha256:b0ebb6df588886dfd9cebd175d45681408fe03bd260bc0ee8c334f0fb578a004 \
    bash
# inside the container, and not through a login shell -- see below
python3.12 -m venv --system-site-packages /work/cai-npu
. /work/cai-npu/bin/activate
pip install -r /work/ColossalAI/examples/worldmodel/cosmos3/requirements-training-env.txt
pip install loguru        # needed by this tree, not by the run the file above froze; see below
pip install --no-deps -e /work/ColossalAI
```

The four read-only mounts are not optional. The image does not ship the driver, and `torch` auto-loads
`torch_npu` on import, so without them the first `import torch` raises
`Failed to load the backend extension: torch_npu` -- before anything about this example is reached. Mounting
them grants access; it does not occupy a card. `--privileged` is required for the same reason: `dcmi`
initialisation fails without it and reports a device as in use even when every card is free.

Run commands with `bash -c`, not `bash -lc`: the image's `/etc/profile` rewrites `LD_LIBRARY_PATH` and drops
the driver directory, so a login shell breaks the same import the mounts above fix.

The digest matters more than the tag: `2.13.0rc1-cann9.1.0-910b-openeuler24.03-py3.12` can be re-pushed, and
torch and torch_npu come from the image rather than from an index, so a moved tag silently changes the two
packages nothing else pins. The digest above is the one that image was pulled through -- a mirror of Docker
Hub, because these hosts cannot reach `registry-1.docker.io`. That digest was checked against Docker Hub on
2026-12-16 from a host that can reach it: `registry-1.docker.io` returns the same
`docker-content-digest` for the tag, so pulling `ascendai/torch-npu@sha256:b0ebb6df...` directly gives the same
image and either registry can be used. `--system-site-packages` is required -- the CANN toolchain lives in the image's
own interpreter, and 34 of the environment's packages are installed from `file:///` paths by that installer
and cannot be fetched from any index. Those 34, and the 27 the image already carries that the recipe relies
on, are listed in
[requirements-training-env-image.txt](requirements-training-env-image.txt)
together with the `pip freeze` commands that regenerate them, so the whole environment can be checked against
the recorded run and not just the part this directory installs.

`requirements-training-env.txt` is `pip freeze` from the run's own virtual environment minus what the image
provides: 72 pinned packages, and the file says which two it upgrades over the image. Read it rather than
[requirements.txt](requirements.txt) when the question is "what did the published numbers run on".
`requirements.txt` states the intended pins for this example and two of them did not take effect in that
environment -- numpy is satisfied by the image at 2.5.1 and pillow was installed at 13.0.0. Neither difference
has been measured.

`loguru` is the one package this tree needs that the frozen environment does not have, and the reason is worth
knowing: that run built its prompts with a reimplementation of upstream's formatter, which imports nothing. The
reimplementation had drifted -- it emitted a JSON shell where upstream returns an empty caption, for 21.3 % of
the frames in the success split -- so this tree calls the vendored formatter instead, and that reaches
`cosmos_framework.utils.log`. Without `loguru`, 25 of the tests under `tests/` fail or error; with it, 351 pass
and 3 skip. The version resolved and tested here is `loguru==0.8.0`; it is left unpinned above because nothing
in this tree depends on its version. So "the environment the numbers were measured in" and "an environment that
runs this tree" differ by exactly this one package, and the difference is the fix, not an omission.

One package in the published environment cannot be installed from an index: `tilelang`, which
`--vae-norm-kernel` imports. That run used a locally built wheel,
`tilelang-0.1.4+ubuntu.24.3.cann910-cp312-cp312-linux_aarch64.whl`
(`sha256:6545d48550959eef4208c934d09c5a529ce720ff8a8bcd3e0f9e5a7687138922`), built against this CANN. PyPI
carries `tilelang` only from 0.1.6.post2 upward and not for this platform, so the versions there are not that
build. Everything else in the recipe reproduces without it; run with `--no-vae-norm-kernel` until you have a
wheel, and the fused channel-first RMSNorm is the only thing you lose (it is bit-identical to the path that
replaces it, so the numbers do not move).

The published run used `--dataset example`, so `lerobot`, `torchcodec` and `datasets` are **not** in its
environment and are not installed here -- they are reached only through the vendored upstream reader, which
`--dataset upstream` selects. (`loguru` is the exception and is installed above: the ordinary action-prompt path
reaches the vendored formatter's logging module too, not only `--dataset upstream`.) Install those three only if
you want that path, with the `--no-deps` rule
[vendor/README.md](vendor/README.md) explains: resolving `lerobot`'s own closure pulls diffusers and PyAV back
down over the versions above.

On a machine that is not this one -- CUDA, or an Ascend host with a different CANN -- install ColossalAI in
that accelerator's supported PyTorch environment and then this directory's
[requirements.txt](requirements.txt) instead. That path is not pinned to the published run.

### What has to be on disk

| | |
| --- | --- |
| checkpoint | A directory with `transformer/`, `vae/` and `text_tokenizer/`. `Cosmos3-Edge` to train the released recipe from the base model; `Cosmos3-Edge-Policy-DROID` with `--no-reinit-action-head` to continue from a trained policy. |
| dataset | DROID in LeRobot v3 layout. A parent holding `success/` and `failure/` uses both; `--success-only` limits it to success. |
| curated windows | The recipe's `keep_ranges_1_0_1.json`, through `--keep-ranges`. Its keys are composite `gs://` URIs, so the reader also needs the prefix in front of the episode ids -- `export DROID_FILTER_SOURCE_PREFIX=gs://xembodiment_data/r2d2/r2d2-data-full` for the released file. Without the file every eligible window is trained, and the manifest records which. |
| action cache (optional) | `--action-cache` keeps decoded action/state tensors off the hot path. |

### Prove the install on one card

```bash
python -m torch.distributed.run --nproc_per_node=1 train_sft.py \
    --data /path/to/Cosmos3-DROID/success \
    --checkpoint /path/to/Cosmos3-Edge-Policy-DROID \
    --no-reinit-action-head --zero-stage 0 \
    --samples-per-rank 1 --grad-accum 1 --max-iter 10 --max-episodes 8
```

Ten optimizer steps on eight episodes. What to read in the first lines: `[data] N window(s) from reader ...`
has to be non-zero, and `[data] pipeline from ...` has to name the copy under `vendor/` unless you meant to run
against an installed cosmos-framework -- the whole point of the vendored tree is that a run which quietly used
the other one is comparing something else.

### The recipe that was trained

Six nodes, `--nnodes=6 --nproc_per_node=8`, one `torch.distributed.run` per node:

```bash
python -m torch.distributed.run --nnodes=6 --node_rank=$RANK --master_addr=$MASTER --nproc_per_node=8 \
    train_sft.py \
    --checkpoint /path/to/Cosmos3-Edge --reinit-action-head \
    --data /path/to/Cosmos3-DROID --dataset example --success-only \
    --keep-ranges /path/to/keep_ranges_1_0_1.json \
    --action-cache /path/to/action_cache \
    --out /local/disk/run --metrics-dir /shared/runs/<name>/metrics --run-name <name> \
    --samples-per-rank 24 --grad-accum 7 --hsdp-shard-size 8 \
    --max-iter 15523 --save-every 500 \
    --num-workers 4 --worker-threads 8 --prefetch-factor 4 --vae-encode-batch 8 \
    --image-augmentation torchvision --ema \
    --fast-vae-encoder --vae-norm-kernel --dit-sum-mean-norm --video-uint8
```

The groups, in the order they appear: what to train and from where; which windows; where the run is written;
the batch shape; how long and how often to checkpoint; the host-side data pipeline; and the Ascend
optimizations, each of which is an opt-in documented under [Experimental VAE options](#experimental-vae-options).

Effective global batch is `samples_per_rank × grad_accum × independent_DP_replicas` = `24 × 7 × 48` = **8064**.
Changing the node count changes that product, so `--samples-per-rank` and `--grad-accum` are not portable
defaults -- they encode this topology.

`--out` on each node's **local** disk is deliberate and resume handles it; `--metrics-dir` can be shared so one
place holds every node's JSONL. Note that the control directory follows the metrics directory, not `--out`.

### Resuming, and what it refuses

`--resume <run dir or checkpoint-*>` continues the same trajectory, skipping the batches the saved step already
consumed instead of re-decoding them. It is refused unless the topology, batching, data and seed fingerprint
match, which is the point: a resume that quietly trains something else is worse than one that stops.

Before resuming a multi-node run, `scripts/check_checkpoint_complete.py <run-dir> --world 48 --local-ranks 0-7`
checks the node holding global ranks 0–7; use the actual global rank range for each node. Each node holds the
only copy of its own ranks' RNG, master weights and EMA shadow. For an unpublished `.incomplete-*` staging
directory, also pass `--manifest /path/to/rank0/checkpoints/checkpoint-<step>/complete.json` for the same
generation; without it the staged files cannot be verified.

On `--resume`, a preexisting unstamped stop request is retired at startup. Rank 0 retains handled request keys
in `control/handled.json`, and `request.json` is not deleted. A fresh start can accept an unretired request;
include the current manifest's `started_at` as `run_started_at` to target a specific attempt. See
[What a run writes](#what-a-run-writes).

## Alignment reference

The integration uses the numerical/data contracts merged into official `npu/dev` at `7c8bd8af36ef5f095c855193ae77c2366c5865f5` (2026-11-12): [6516](https://github.com/hpcaitech/ColossalAI/pull/6516), [6518](https://github.com/hpcaitech/ColossalAI/pull/6518), [6519](https://github.com/hpcaitech/ColossalAI/pull/6519), [6522](https://github.com/hpcaitech/ColossalAI/pull/6522), [6525](https://github.com/hpcaitech/ColossalAI/pull/6525) and the follow-up [6526](https://github.com/hpcaitech/ColossalAI/pull/6526). This branch syncs that state and keeps the local CP, HSDP, selective checkpointing, VAE and replay extensions on top; where the two implement the same contract, the official data/precision semantics are unchanged. The synced reference recipe is under [upstream](upstream/README.md).

The default contract is:

- Shared torchvision v2 crop, resize and color jitter across all three views, followed by camera composition, uint8 truncation, capped canvas resize and reflection padding.
- Gripper inversion for both the action and initial state, random annotation selection, full JSON prompt metadata, EOS and generation markers.
- Online VAE encode in BF16, checkpoint channel normalization, latent-space removal of canvas padding, then FP32 noise, sigma, interpolation and targets. Only the model payload is cast to BF16.
- FP32 fractional mRoPE positions and rotary constants. The action temporal offset is zero with initial state and one without. Patch grids round up for odd latent sides; padded noisy action channels are zero.
- FP32 timestep MLP arithmetic and unrounded sinusoidal features, while trainable parameter storage stays BF16. Plugin-wide input and buffer casts default off for this entry.
- The DROID loss is a weighted sum of modality means averaged per sample. The noisy mask removes conditioning errors while conditioning elements remain in the denominator. Unequal-length samples distinguish this objective from a global supervised-element mean.

The upstream augmentation, collate, packed layout, position and target regression assertions are preserved. The former arbitrary `--latents` route has been removed: a latent file without complete normalization, geometry and augmentation provenance cannot stand in for online DROID training. Complete replay packs have their own entry in [cosmos3_harness](../cosmos3_harness/README.md).

## Environment

Install ColossalAI in the accelerator's supported PyTorch environment, then install this directory's [requirements.txt](requirements.txt). The value-transforming dependencies are pinned, including diffusers 0.40.0 and PyAV 18.1.0. Install torchvision matched to that environment's torch/torch_npu build. Run manifests record the resolved versions.

The repository-wide diffusers pin is 0.40.0, the version whose model classes this example requires. Transformers follows the repository's 5.17.0 pin. CUDA attention uses the `ColoAttention` FA3/FA2/SDPA adapters; the legacy `cuda` label is an alias for that CUDA `auto` path, so PyTorch's native `torch.nn.attention.varlen` adapter is no longer required by this entry.

A checkpoint directory must contain `transformer/`, `vae/` and `text_tokenizer/`. The dataset is DROID in LeRobot v3 layout. A parent containing both `success/` and `failure/` includes both roots; `--success-only` limits it to success. The episode split excludes validation episodes. Supply the recipe's `keep_ranges_1_0_1.json` through `--keep-ranges` to use the curated windows; omitting it trains all eligible windows and is recorded in the manifest.

## Run

From this directory:

```bash
python -m torch.distributed.run --nproc_per_node=8 train_sft.py \
    --data /path/to/Cosmos3-DROID \
    --checkpoint /path/to/Cosmos3-Edge \
    --keep-ranges /path/to/keep_ranges_1_0_1.json \
    --filter-dict-source-prefix gs://xembodiment_data/r2d2/r2d2-data-full \
    --out runs/cosmos3-sft
```

Defaults are 32 samples per independent DP pack and 32 microsteps per optimizer step, with LR `2e-4`, action-head LR multiplied by five, betas `(0.9, 0.99)`, epsilon `1e-8`, weight decay `0.05` and gradient clipping at `1.0`. VAE sample microbatching (`--vae-encode-batch`, for example 4) limits encode-call memory without changing packing or loss.

Logs and metrics report `loss/vision` and `loss/action` in the upstream convention: the masked squared error uses
the full element count as its denominator, averaged per sample, with the recipe's fixed modality weight removed.
This makes these two values directly comparable with upstream flow-matching references. Separate
`loss/vision_supervised_mse` and `loss/action_supervised_mse` metrics renormalize by the supervised element count;
conditioning frames/states and padded action channels do not enter those denominators. `loss/total` and
`loss/objective` both hold the weighted scalar used for backward. For example, an old weighted vision value `1.7`
with 9 latent frames maps to upstream vision loss `1.7 / 10 = 0.17`; its supervised-element MSE is
`0.17 * 9 / 8 = 0.19125`. Historical records are converted on read, without rewriting their JSONL files. This
reporting change does not change the training objective or gradients. The direct stdout line is explicitly rank
0's local pack; aggregated lines show the reporting rank coverage.

The base recipe reinitializes the two action projections and modality embedding. When starting from a trained policy checkpoint, pass `--no-reinit-action-head`. For a pinned comparison, `--action-head-from` imports a complete reference head export or an explicitly named domain slice after initialization.

A single-device smoke run:

```bash
python -m torch.distributed.run --nproc_per_node=1 train_sft.py \
    --data /path/to/Cosmos3-DROID/success \
    --checkpoint /path/to/Cosmos3-Edge-Policy-DROID \
    --no-reinit-action-head --zero-stage 0 \
    --samples-per-rank 1 --grad-accum 1 --max-iter 10 --max-episodes 8
```

`--attn-backend auto` delegates to the `ColoAttention` registry: FA3, FA2 and SDPA on CUDA, or the NPU fusion backend on Ascend; on CPU it resolves to the `naive` reference. `--attn-backend fa2|fa3|sdpa|npu` selects one adapter strictly, `--attn-backend cuda` is a legacy alias for the CUDA `auto` path, and `--attn-backend naive` is the portable reference. `--backend` is a compatible alias. `--optimizer hybrid-adam` preserves the FP32-master recipe optimizer; `--optimizer adamw --adamw-mode plain|foreach|fused|auto` selects an explicit comparison. Fused NPU AdamW rejects unsupported devices and missing implementations instead of falling back silently.

## Online training throughput

We compared two Cosmos3-Edge DROID SFT runs with online VAE encoding. Each
system used two nodes with four accelerators per node. The global batch was 8,064
samples (24 per rank × 42 microsteps × 8 ranks).

| Training system | Mean step time | Median step time | Global throughput |
| --- | ---: | ---: | ---: |
| NVIDIA H20, `cosmos-framework` with the Edge configuration | 1,308.6 s | 1,294.7 s | 6.16 samples/s |
| Ascend 910B2, ColossalAI | 882.5 s | 881.1 s | 9.14 samples/s |

Over steps 2–50, the 910B2 run delivered **1.48× the throughput** of the
historical H20 run, with **32.6% shorter mean step time**. We excluded the
first step to reduce startup effects. We used the H20 rank 0 iteration timer
and the maximum step time across the eight NPU ranks for each update.
Throughput is the global batch size divided by mean step time.

The H20 run marked all 549 model tensors trainable and selected 294 for
optimizer updates. The ColossalAI example freezes parameters outside
`TRAINABLE_KEYS`, which can reduce backward work. The systems also differed
in optimizer, sharding, sampling and checkpoint activity. The result compares
the two complete systems. It cannot isolate a single optimization or establish
equivalent training quality. See the
[benchmark report and sanitized logs](benchmarks/h20_vs_910b2/README.md)
for timing breakdowns, memory measurements, cost comparisons and limitations.

On [Gongji Computing's official bare-metal price list](https://www.suanli.cn/product/metal/)
(accessed 2026-12-26), the 8-card hourly package is ¥96.00/h for H20-96GB and
¥33.60/h for Ascend 910B2 64GB; at the measured throughput this implies
**76.4% lower rental cost per sample** for 910B2. Two dated whole-system
purchase quotes — H20 ¥2.15M ([SMM, 2026-11-26](https://news.smm.cn/news/7OGCXXI2TMO3BO3T5PKGMR7UC3DJVDHJVK63LCA))
versus 910B2 ≈¥1.20M ([SMM, 2026-09-22](https://news.smm.cn/news/104128876)) —
imply **62.4% lower amortized purchase cost per sample** under equal effective
hours of use. See the [benchmark report](benchmarks/h20_vs_910b2/README.md)
for the derivations, quote conditions and caveats.

## Parallel and checkpoint contracts

`--sp-size` enables Ulysses CP. Only each CP group's leader starts decoding workers, builds the VAE, and draws augmentation, caption dropout and noise. It broadcasts the complete inputs, targets, sample IDs and per-sample AR/DM boundaries. `--cp-debug-identity` hashes these before forward. Independent DP groups use distinct sample partitions; the sampler drops incomplete tails instead of padding them with duplicate examples.

Effective global batch is:

` samples_per_rank × grad_accum × independent_DP_replicas `

CP copies do not multiply it. Counts include every microstep and are reported only once per CP group. The loader cycles across epochs until `--max-iter` optimizer steps have completed. Metrics separate synchronized end-to-end step time from host dispatch time, label device-event/fallback section timings, and record process-group ranks and actual hostnames.

`--hsdp-shard-size` partitions the mixed DP group into logical shard and replica groups. Contiguous ranks are on one host only if the launcher places them there; the manifest makes this observable. HSDP needs ZeRO stage 1 or 2. CPU tests cover four-rank AdamW, accumulation, nonzero gradient clipping, state round trips and async all-gather; actual accelerator streams/offload transfers and multi-host NCCL/HCCL remain device validation work.

`--activation-checkpointing full|selective|none` (`--checkpoint-mode` alias) selects one mode. Full and selective cannot be stacked. `--selective-budget-gib` is an estimate of saved activations, re-evaluated when pack geometry/dtype changes, not a hard HBM limit. Statistics expose the chosen mode, estimates, actual attention dispatch hits and saves. `--dit-sum-mean-norm` rewrites `Cosmos3NemotronRMSNorm`'s `pow(2).mean(-1)` to `square().sum(-1)/H` on NPU (bitwise exact). `--dit-norm-kernel` (off by default) patches `Cosmos3NemotronRMSNorm` on NPU after boost to run `torch_npu.npu_rms_norm` in the forward with a reference-exact autograd backward (~1.2 ppm 1-ulp forward difference, bit-identical backward). `--compile-blocks` compiles only after booster replacements, attention installation, precision wrappers, norm patching and checkpoint configuration. Compiler `auto` resolves to Inductor on CUDA or npugraph_ex on NPU.

For host scheduling and CPU data pipeline tuning on multi-socket NPU nodes:

- **Socket NUMA pinning**: export `COSMOS3_NUMA_PIN=$(python -m examples.worldmodel.cosmos3.numa_affinity --print-map)` so `train_sft.py` pins each rank (and its spawned DataLoader workers) to its NPU's physical socket (48 cores) before allocations, eliminating cross-socket stragglers; unset is a no-op. In a heterogeneous job prefer `COSMOS3_NUMA_PIN=auto`, which derives each node's own map in-process (some nodes have 4 domains, others 8); a failed derivation logs a note and continues unpinned.
- **Threads**: combine socket pinning with `OMP_NUM_THREADS=6` and `--num-workers 4 --worker-threads 4` (`--worker-threads` restores intra-op threads inside PyTorch workers, which `OMP_NUM_THREADS` cannot reach). `COSMOS3_FAST_JITTER=1` compiles `ColorJitter`'s hue pass via Inductor (set `TORCHINDUCTOR_CACHE_DIR` on local disk). `--prefetch-factor` defaults to `0` (PyTorch's default 2; deeper queues are exposed only for diagnostics).

`--save-every` writes the same immutable, checksummed generations the harness uses, under `<out>/checkpoints/`: model/optimizer shards, one RNG file per rank, the rank-local noise generator, and a public `training_state.pt` with step, epoch and sampler cursor. `latest.json` is replaced only after the SHA256 completion manifest is written, so an incomplete generation is never resumed. `--resume <run dir or checkpoint-*>` continues the same trajectory: the sampler skips the batches that step already consumed instead of re-decoding them, and the resume is rejected unless the topology, batching, data and seed fingerprint matches.

`--save-every-epoch` additionally publishes a generation at the end of every pass over the dataset. The boundary falls inside an optimizer step, since a step is `--grad-accum` microsteps, so the save lands at the end of the step that crossed it; a step that is already a `--save-every` step is not saved twice, and neither is a graceful stop on a step that just saved.

The action head contains `action_proj_in`, `action_proj_out`, and `action_modality_embed`. On resume, `COSMOS3_CHECK_ACTION_HEAD=1` compares their live fp32 master entries on each rank with the corresponding entries in the `master-<rank>.pt` it read. It prints the modules actually covered, tensor count and digest, and fails if the compared entries differ or fp32 masters are unavailable. This can catch a fresh `--reinit-action-head` draw surviving the restore for the entries it covers.

`--async-save` stages the shards into pinned host buffers and hands them to a background writer; rank 0 publishes the generation from a first background thread and every rank confirms it at the next checkpoint entry or at the end of the run. The step therefore pays the device-to-host copy only — serialization, hashing and the rename overlap the following steps. It needs no TensorNVMe: when that extension is absent the same contract is served by a background thread (`colossalai.utils.safetensors.ThreadedSafetensorsWriter`). `--no-async-save` keeps the previous fully synchronous behaviour, matching the upstream Cosmos recipe default.

Online augmentation replays exactly. Each visit seeds the transforms and the caption draw from `(seed, epoch, index)` (`runtime.VisitRandomness`), so the draw is a property of the visit rather than of which DataLoader worker fetched it; the sampler emits the epoch alongside each index, because a worker outlives an epoch under `persistent_workers` and prefetches across the boundary, so an epoch read inside `__getitem__` is the one that happened to be current when the worker ran rather than the one the index belongs to. `--num-workers` therefore no longer changes what a resumed run produces, and the streams are restored around each visit so the rest of the step's randomness is untouched. The order itself is shuffled per epoch by the sampler, whose seed is identical on every rank, so the per-rank partition stays disjoint.

`sampler_cursor` counts batches consumed from **this epoch's** index stream, so it only means something against the order that produced it. The order is therefore part of the resume fingerprint, and a generation written by an entry that did not shuffle is refused with `data.order: checkpoint '<absent>', this run 'shuffled'` rather than resumed. That refusal is deliberate: replaying such a cursor against a shuffled epoch shows some windows twice and never shows others (measured on an 8-window toy epoch, a 2-batch cursor replays as `[7, 3, 2, 5, 1, 6]`, repeating window 1 and skipping window 4). A run already in flight has two options: finish it on the entry that started it, or start a fresh run -- there is no way to replay the old cursor exactly. The draws differ from the pre-seeding behaviour (the global worker RNG used to decide), which is the point: two runs with the same seed and the same data now augment identically.

Multi-node runs keep `--out` on each node's local disk, and resume handles that layout. Rank 0's node publishes the generation (model/optimizer/`training_state.pt`); every other node keeps only the `rng-<rank>.pt` and `master-<rank>.pt` files its ranks wrote, and `complete.json` covers all of them because each rank gathers its own digests before the save barrier. On `--resume`, rank 0 shares the generation name and manifest, each rank says whether its node is complete, and a node missing the shared files receives them over the training interconnect (one stream per file, `COSMOS3_CHECKPOINT_TRANSFER_CHUNK_MIB` chunks, written by each node's `LOCAL_RANK` 0) before validation and loading. The node then keeps a published copy, so its next resume is local. `scripts/check_checkpoint_complete.py <run-dir> --world 48 --local-ranks 0-7` checks whether the node holding global ranks 0–7 can take part; specify the actual global ranks for each node. It counts `rng-`, `master-` and `ema-` as rank-local, matching the harness. On a node with only an unpublished `.incomplete-*` staging directory, also pass `--manifest /path/to/rank0/checkpoints/checkpoint-<step>/complete.json` for the same generation. Without a manifest, staging is unverified; exit code 2 also indicates insufficient evidence.

## Experimental VAE options

BF16, the diffusers encoder and its default window are the baseline. FP16, fused norm, fast convolution, wider chunk windows and compilation are independent opt-ins:

- `--vae-dtype float16`, `--fuse-vae-norm`, `--vae-norm-kernel`, `--fast-vae-encoder`.
- `COSMOS3_VIDEO_NORM_KERNEL=1` enables the TileLang uint8 device normalization kernel (`video_pad_norm.py`) when `--video-uint8` is active; `--vae-norm-kernel` runs the TileLang channel-first RMSNorm kernel on NPU (bitwise exact).
- `COSMOS3_EMPTY_CACHE_GIB` sets the free-memory floor for an `empty_cache()` cleanup, evaluated once per optimizer step; its default is `8` with `--vae-norm-kernel` and `0` (off) otherwise. The decision is all-reduced, so when one rank is below the floor every rank empties its allocator together.
- Both TileLang paths take a file lock while they compile, so the first step's identical shapes are not built and dlopened by every rank at once. The lock lives in `COSMOS3_TILELANG_LOCK_DIR`, else `TILELANG_CACHE_DIR`, else `~/.tilelang`; keep it on storage shared by the ranks and nodes that share the TileLang cache.
- `--vae-chunk-frames N` for a positive multiple of four; zero leaves the diffusers loop intact.
- `--vae-compile jit|aot`; the legacy `--compile-vae` and `--compile-vae-aot` aliases remain. JIT and AOT are mutually exclusive. AOT requires CUDA and chooses a four-frame chunk when none was specified.

The RMSNorm path preserves FP32 normalization before casting and affine operations; it does not clamp an FP16 reciprocal. Chunk tests cover first frames, tails and repeated calls. CPU equivalence does not imply identical output on every accelerator.

AOT uses private runner/rank/process package paths, negative-caches compile/gate/runtime failures and keys variants by input/cache layouts, dtype, device, weight identity/version and compiler settings. A correctness gate checks latent and every returned cache, finite values and structure, per-element error and independent relative L2. Default absolute tolerance scales by each reference tensor's RMS and dtype epsilon; the default L2 budget is twice dtype epsilon. `--vae-gate-rtol`, `--vae-gate-atol` and `--vae-gate-relative-l2` expose the budgets. They still need calibration on real checkpoints. `.data` or external-storage weight changes require `runner.invalidate()`.

Historical speed figures measured before the alignment fixes or with the old loose AOT gate do not establish the speed or correctness of this version. No new GPU/NPU performance claim is made here.

## What a run writes

`train_sft.py` writes per-rank JSONL metrics, a run manifest, and (on rank 0) one aggregated record per log step, all under `<out>/metrics/` by default. With `--metrics-dir <dir>`, those files are written under `<dir>` instead. On the way out each rank writes a terminal record there as well, with the final phase and whether the run completed, stopped or failed; that file is how a reader tells a failure from a run that silently disappeared, so it is written even when the shutdown itself raises.

`--no-aggregate-metrics` turns off the rank-0 aggregation for a benchmark that must be free of it. `--run-name` and `--log-path` are recorded in the manifest and change nothing else.

`--graceful-stop` (default on) stops the run after its current step so it can be resumed later. A watcher thread reads `<out>/control/request.json` by default (or `<metrics-dir parent>/control/request.json` with a custom `--metrics-dir`); when the loop agrees it writes one more generation for exactly that step and exits as `stopped` (not `failed`), so `--resume` continues from there.

Requests should name the run they belong to and appear whole. Set `run_started_at` to the current manifest's `started_at` so the watcher can distinguish attempts, and move the file into place rather than writing it where the watcher can read a half-written copy. Set `METRICS` to `<out>/metrics` for the default layout, or to the exact `--metrics-dir` value when specified. The control directory is a sibling of that metrics directory:

```bash
METRICS=/path/to/run/metrics
python - "$METRICS" <<'PY'
import json, os, sys, time, uuid
from pathlib import Path

metrics = Path(sys.argv[1])
control = metrics.parent / 'control'
with (metrics / 'run.json').open() as manifest:
    started_at = json.load(manifest)['started_at']
payload = {
    "action": "stop",
    "request_id": uuid.uuid4().hex,
    "requested_at": time.time(),
    "run_started_at": started_at,
}
control.mkdir(parents=True, exist_ok=True)
tmp = control / '.request.json.new'
tmp.write_text(json.dumps(payload))
os.replace(tmp, control / 'request.json')  # same directory, so the rename is atomic
PY
```

For unstamped requests, rank 0 records handled request keys in `control/handled.json` and reloads them on later starts; `control/status.json` also supplies a previously recorded request. Request files are left in place. These records protect against replay while available, but an unstamped request not recorded there can be accepted by a later run. On a fresh start, rank 0 prints a notice when a preexisting, unretired unstamped stop will be honoured. A `--resume` ignores unstamped requests already present at startup; a new unstamped request can still be accepted afterward. Include `run_started_at` to target a specific attempt. The agreement is one four-byte all-reduce per step — the only per-step collective this entry adds — because every rank must leave on the same iteration. `--no-graceful-stop` removes it; `--stop-poll-every N` trades a later stop for fewer collectives and `--control-poll-seconds` tunes the watcher.

## Validation

Run from the repository root:

```bash
python -m pytest -q -o addopts='' examples/worldmodel/cosmos3/tests examples/worldmodel/cosmos3_harness/tests tests/test_booster/test_plugin/test_hybrid_casting.py tests/test_shardformer/test_model/test_cosmos3_policy.py tests/test_shardformer/test_model/test_cosmos3_fp32_timestep.py tests/test_shardformer/test_model/test_cosmos3_fp32_sinusoid.py tests/test_shardformer/test_model/test_cosmos3_runtime_contracts.py tests/test_shardformer/test_model/test_cosmos3_selective_checkpointing.py tests/test_shardformer/test_model/test_cosmos3_hsdp_optimizer.py tests/test_shardformer/test_model/test_hsdp_and_context_parallel.py tests/test_shardformer/test_model/test_cosmos3_example_helpers.py tests/test_shardformer/test_layer/test_two_way_attn.py tests/test_shardformer/test_model/test_cosmos_mot_packing.py tests/test_shardformer/test_model/test_shard_cosmos3.py
```

CPU coverage includes data/targets, whole-window SFT updates, unequal-length loss/gradient oracles, all input/buffer cast combinations, FP32 timestep wrappers under fullgraph AOT-eager, real Gloo CP contracts, HSDP AdamW and uninterrupted-versus-resumed replay. VAE microbatch 0/1/2 compares inputs, FP32 targets, metadata, RNG, loss and gradients; tiny random Wan encoders cover FP16/BF16/FP32 causal caches. CUDA-only and optional real-checkpoint tests skip without their prerequisites.

The local verification environment is Python 3.11, torch 2.15.0, diffusers 0.40.0 and transformers 5.22.1. The torch/transformers versions differ from the repository's declared training environment. CPU results establish regression contracts, not full numerical alignment on CUDA/NPU. Real production checkpoints, target compiler backends, real AOT packages, multi-host training and loss curves still require device validation.

For a real checkpoint conditioning check:

```bash
python examples/worldmodel/cosmos3/scripts/smoke_conditioning.py --data /path/to/data --checkpoint /path/to/checkpoint --device cuda:0
```

## Acknowledgements

This example would not exist without the work below, and we are grateful to the people who built it and
published it openly.

- **[NVIDIA/cosmos-framework](https://github.com/NVIDIA/cosmos-framework)** -- our thanks to the Cosmos team.
  The Cosmos 3 Edge model this example trains and the DROID recipe it follows are theirs, and the DROID data
  pipeline under [`vendor/cosmos_framework/`](vendor/) is 34 of their files copied byte for byte from commit
  `5950e7b4` under OpenMDW-1.1. Keeping the copy exact is how we make sure we have not quietly changed their
  behaviour; [`vendor/README.md`](vendor/README.md) records what was taken and what was left out, and
  [`THIRD_PARTY_NOTICES.md`](../../../THIRD_PARTY_NOTICES.md) carries the licence inventory.
- **[NVlabs/RoboLab](https://github.com/NVlabs/RoboLab)** -- thanks for the DROID closed-loop evaluation
  client and runner, pinned here at `9cce00ca`. Having an official harness to evaluate against is what lets
  the numbers in this directory mean anything to anyone outside it; the bridge and the conventions it has to
  match are documented in [`../cosmos3_harness/ROBOLAB.md`](../cosmos3_harness/ROBOLAB.md).

What this directory contributes on top is the training entry, the parallel and checkpoint contracts, the
Ascend NPU path and the measurements.
