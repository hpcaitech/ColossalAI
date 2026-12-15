# CI/CD workflows

## Overview

Colossal-AI uses GitHub Actions for pull-request checks, GPU regressions,
documentation, releases, and repository maintenance. This document describes
the workflow files that are currently present in this directory.

A pull request that changes `version.txt` is treated as a release pull request
by the release workflows.

## Ascend 910B CI

With the project dependencies installed and an NPU allocated, the Qwen
backbone owners can run the commands below from the repository root of their
own branch. `core` completes one BF16 forward, backward, and parameter update
on a single card, and then builds an HCCL communicator and runs one collective
through it. In a verified FLA environment, `gdn` additionally checks the Gated
DeltaNet forward and backward.

The collective is in the smoke profile because a single-card step alone says
nothing about whether this environment can run a distributed suite, and all
three Qwen L1 backbones are distributed. One rank is enough to catch that
class: the failure is in building the communicator, not in the exchange
between ranks.

```bash
python -m tests.kit.run_npu_ci --smoke --profile core --output ../results/npu-core
python -m tests.kit.run_npu_ci --smoke --profile gdn --output ../results/npu-gdn
```

To test your own change, put a pytest file or node ID after `--`. The example
below uses a test file that already exists in the repository to show the
selection syntax; once N2 and N3 have training cases, substitute the
corresponding node. Multi-card cases check the visible card count through
`--devices N`, and each case decides how it launches its own processes.

```bash
python -m tests.kit.run_npu_ci --devices 1 --output ../results/npu-selected -- tests/test_shardformer/test_npu_attention_args.py
```

### Nightly batch runs on the host

Run this on a 910B2 host that has the project training dependencies and the
CANN environment configured, from a checkout that contains the model tests.
Set the three environment variables to the pytest files or node IDs that exist
on that branch. **Each value is one path**: the launcher checks every selector
against the checkout, so a space-separated list in a single value is rejected
before any card is taken. Repeat the argument when a model has several files,
which is what a backbone with four suites looks like. `--devices` takes the
number of cards this round needs, and `--pool` restricts which physical cards
may be used.

```bash
python -m tests.kit.run_npu_nightly --output-dir ../results/npu-nightly \
  --lock ../npu-ci.lock --devices 2 --profile core \
  --qwen3-moe tests/test_moe/test_npu_qwen3_moe.py \
  --qwen3-moe tests/test_moe/test_npu_qwen3_moe_zero1.py \
  --qwen3-5 "$QWEN35_DENSE_TEST" \
  --qwen3-5-moe "$QWEN35_MOE_TEST"
```

Selectors of one backbone all go into a single pytest invocation, so what a
round runs is that backbone's suites together rather than one file at a time.

Some suites opt in by environment switch rather than by selector alone: they
call `pytest.skip` unless their own name is set, and a skip looks very much
like a pass. The container environment is an explicit allowlist, so the
launcher forwards those switches by name. The Ascend MoE suites use
`COLOSSAL_RUN_MOE_ZERO1_NPU=1`, `COLOSSAL_RUN_MOE_ZERO2_NPU=1` and
`COLOSSAL_MOE_DDP_DEVICE=npu`; their `_CUDA` counterparts are not forwarded,
because no Ascend container exposes that device. A forgotten switch does not
report green -- `run_qwen_l1.py` grades any suite that records a skip as
`incomplete` and returns 2 -- but the round still spends its cards without
testing the model, so set the switch for every suite a selector names.

`COLOSSAL_MOE_DDP_WORLD_SIZE` is deliberately **not** read from the caller. The
TorchDDP MoE suite asserts that the visible device count equals the world size
it is handed, and the boards are chosen inside the pool lock from whatever is
idle, so the launcher derives the value from the boards the round actually
selected. A round holding two boards runs that suite's two-card
configuration. Its one-card configuration runs in the same round rather than
needing a second one, because the suites assert `1 <= world <= visible` and a
single-rank worker uses logical device 0 of the pair; a round of four suites on
two boards was measured at 23 passed and nothing skipped.

A suite that decides for itself how many boards it was given has to read
`get_accelerator().device_count()`. The launcher restricts a round to its own
boards with `--device /dev/davinciN` and leaves `ASCEND_RT_VISIBLE_DEVICES` and
`ASCEND_VISIBLE_DEVICES` unset, so inside the container the device count is the
only statement of what the round holds and a suite that parses those variables
reads an empty string instead. One that parameterizes over several board counts
and relies on such a variable to skip the configurations it cannot run will not
skip them here: it runs them against the wrong count and fails on its own
assertion. That makes it unusable as a nightly selector, because the nightly
gives a backbone one selector and one board count per round.

The `gdn` profile needs a C++ toolchain: the Triton-Ascend backend compiles a
pybind11 extension on the fly during initialization and accepts only
`clang++`, `g++`, or `CC`. The official images ship the toolchain and its
headers. When no toolchain is present the launcher takes no card and no lock;
it steps aside with exit code 2 and records the reason in `run.log`.

The owner of `BMS-JSMX-20260720-02` installed `gcc-c++` and `libstdc++-devel`
on 2026-11-26, **so `gdn` now runs on bare metal on that host and no longer
requires `--container`** (before then the host had only `gcc`, and GDN could
run only inside the image). Running `gdn` on bare metal requires `PYTHONPATH`
to include the directory holding FLA and Triton-Ascend: that environment
installs them into a `--target` overlay, and the CANN initialization script
runs `unset PYTHONPATH`, so the overlay has to be added back after sourcing
it. The `core` profile deliberately leaves the overlay out, to preserve the
"no FLA installed" semantics.

FLA derives its chunk size from the Unified Buffer capacity, and in most
environments it cannot import `tbe.common.platform` (CANN keeps it under its
own site-packages and it depends on scipy), so it falls back to a conservative
65536 bytes -- **the real figure for a 910B2 is 196608**, from the
`data/platform_config/Ascend910B2.ini` shipped with CANN. FLA reads
`ASCEND_UB_CAPACITY_BITS` in **bits**, so this host sets
`196608 * 8 = 1572864`. The container launcher forwards this variable into the
container; the container environment is an explicit allowlist, so not
forwarding it is the same as not setting it. On a different machine, read the
SoC name `torch_npu` reports and then the matching `.ini`, and do not copy
this number.

The launcher holds the lock shared by the card pool and reads `npu-smi info`
twice, two seconds apart. A 910B2 is selected only when both samples show no
compute process, zero AICore utilization, a healthy state, and no more than
4096 MB of HBM in use. That memory threshold follows the roughly 3.4 GiB a
resident driver keeps on an idle card on this host. When
`COLOSSAL_NPU_DEVICES` or `ASCEND_RT_VISIBLE_DEVICES` is set, selection stays
within that range. If too few cards are free or the lock is held, the reason
is recorded, this round exits, and the next scheduled run retries.

Each run creates a `nightly-*` directory under the output directory holding
the card state, `run.log`, `junit.xml`, and `summary.md`. Once the model tests
have run, `l1/` also keeps their individual pytest logs. Exit code 0 means the
smoke test and all three models passed, 1 means a run or test failure, and 2
means uncovered cases or too few idle cards. A model that is not wired up yet
can have its argument omitted, and the summary states that its cases are
missing.

For scheduled runs, add the line below to the crontab of the account that owns
scheduling. A shared account may not have that permission: `devuser` on
`BMS-JSMX-20260720-02` is refused by both `crontab` and `at` and has no usable
`systemd --user`, so such a host needs a privileged account, a system-level
`cron.d` entry, or a resident process to trigger it. Replace the example
absolute paths with real ones. `npu-nightly.env` is the host's shell
configuration and carries the same CANN initialization, `PATH`, and three test
nodes as an interactive run. The example uses the scheduling host's local time
and starts one round at 00:10 every day.

Each variable may name several files, so the line splits them and repeats the
argument; a selector flag takes one path per occurrence, and a whole list in one
value is rejected at argument parsing.

```cron
10 0 * * * /bin/bash -c '. /path/to/npu-nightly.env && cd /path/to/colossalai-npu && args=(); for s in $QWEN3_MOE_TEST; do args+=(--qwen3-moe "$s"); done; for s in $QWEN35_DENSE_TEST; do args+=(--qwen3-5 "$s"); done; for s in $QWEN35_MOE_TEST; do args+=(--qwen3-5-moe "$s"); done; exec /path/to/train-env/bin/python -B -m tests.kit.run_npu_nightly --output-dir /path/to/results/npu-nightly --lock /path/to/npu-ci.lock --devices 2 --profile core "${args[@]}"'
```

When the official image is already loaded on the host, set
`COLOSSAL_NPU_IMAGE` to the full image ID for that profile and add
`--container` to the nightly command; card selection, batching, and the
summary stay the same. Manual container smoke runs and the nightly run should
use the same lock file.

### Building the image and manual Actions runs

Build the dependency image from the repository root on an ARM64 host that is
able to build. The base image uses the project's pinned Python 3.12, CANN
9.1.0, and torch-npu 2.13.0rc1; `NPU_IMAGE` can point at the same base on an
internal registry. Take the local image ID once the build succeeds.

```bash
docker build -f docker/torch213-npu/Dockerfile \
  --build-arg NPU_IMAGE=image-cloud.luchentech.com/ascendai/torch-npu:2.13.0rc1-cann9.1.0-910b-openeuler24.03-py3.12 \
  -t colossalai-npu-ci:torch213 .
docker image inspect --format '{{.Id}}' colossalai-npu-ci:torch213
```

Docker on `BMS-JSMX-20260720-02` is **18.09.0 (API 1.39)**, which settles
three things. First, the container launcher cannot use flags that exist only
in later versions: `--pull` did not reach `docker create` until 20.10, and
18.09 exits on an unknown flag before it creates the container, which would
mean not a single NPU job starts on this machine. The
`test_launcher_avoids_flags_newer_than_docker_18_09` case in
`test_npu_container.py` guards this, because the fake docker the unit tests
use accepts anything and would never catch it on its own.

Second, `RUN --mount=type=bind` in the `Dockerfile` is BuildKit syntax, and
BuildKit on 18.09 is opt-in and not yet validated on this host. If the build
reports a syntax error, move to a newer ARM64 builder, or change the wheel
cache to fetch from the fixed URLs and hashes in the lock file inside the same
`RUN`, deleting them right after install so they never land in a layer.

Third, the runc on this machine cannot load a seccomp filter into its 5.10
kernel and reports `unable to init seccomp: error loading seccomp filter into
kernel: errno 524`, so **every container exits 125 at the `docker create`
stage**. Measured A/B: the default profile exits 125, and with
`--security-opt seccomp=unconfined` it exits 0, with `/dev/davinci0` visible
inside the container, `torch.npu.is_available() == True`, and a BF16 matrix
multiply completing. The container launcher therefore supports
`COLOSSAL_NPU_SECCOMP`: left empty it keeps the daemon's default profile, so
other runners stay tight, and it relaxes only when the value is `unconfined`
or a readable profile path, which should be set only on the hosts that need
it. Seccomp is the only thing relaxed; the rest stands -- non-root user,
`no-new-privileges`, `--network none`, and a read-only source mount. This
variable is validated along with the other inputs before the card-pool lock is
taken, so a job with an invalid value never queues.

**`docker build` does not work on this machine; the image is produced with
`docker run` plus `docker commit`.** The seccomp relaxation above applies only
to `docker run`. The classic builder's CLI accepts `--security-opt`, but the
daemon refuses it outright (`The daemon on this platform does not support
setting security options on build`), and `DOCKER_BUILDKIT=1` does not help
either: its executor hits the same `errno 524` on the **first COPY step**. So,
until the work moves to an ARM64 host that can build normally, the procedure
here is to start a container from the pinned base with `seccomp=unconfined`,
run the `Dockerfile` steps in order, and `docker commit`. **The `Dockerfile`
remains the single source of truth** -- when reproducing it, the file list and
the `sha256sum` order must match the recipe, so that the `npu-inputs.sha256`
the container launcher verifies does not change. Use a bind mount instead of
`COPY` for the wheel cache; a bind mount never enters the writable layer,
which is equivalent to a multi-stage build keeping it out of the published
image.

**The container gets an account for the uid it runs as.** The launcher copies
the image's `/etc/passwd` and `/etc/group`, appends an entry for the host user,
and binds both in read-only. Ascend's trace layer resolves the caller through
`getpwuid` while the device initialises and treats a miss as fatal, after which
HCCL cannot start: `hcclGetRootInfo` returns 19 and every collective fails with
`ra init failed, return[19]`. On `BMS-JSMX-20260720-02` a one-rank HCCL
`all_reduce` fails as uid 1001 and passes as uid 0, and still passes as uid 0
with `--cap-drop=ALL`, so this is neither capabilities nor file permissions; it
is also unaffected by `/etc/hccn.conf`, the log directory and `--network none`.
Running the container as root would fix it too, and would trade the sandbox for
a line of text.

**Where dependencies come from.** This host measures roughly 30 kB/s to
`pypi.org`, 7 minutes 40 seconds for a 14 MB numpy, so a build that goes
straight to pypi times out. Point `PIP_INDEX_URL` at a local PEP 503 index.
Note also that `requirements-vision.lock` pins torchvision by direct https
URL, which pip fetches regardless of `--index-url`, so a fully offline build
fails at that step on DNS; the remaining 114 shared locks are verified to
resolve completely offline.

`devuser` reaches the root daemon through the **`docker` group**, with no
sudo. Two things follow from that: membership in the group is equivalent to
host root, so it is used only to build and run this project; and
`/var/lib/docker` shares `/dev/sda2` with the workspace while several
colleagues run containers on this machine. Check `df -h /` and
`docker system df` before building, and do not fill the shared root partition.

The GDN candidate image adds `--build-arg NPU_PROFILE=gdn` to the same build
command and uses a separate tag. It pins the FLA and Triton-Ascend versions
the team validated and keeps the record of known version conflicts between the
vendor wheels and the shared dependencies. On its first run against a card,
assign the candidate image ID to `COLOSSAL_NPU_IMAGE`, run the container
launcher below with `COLOSSAL_NPU_PROFILE=gdn`, check the `pip-check.txt` it
writes and the GDN JUnit results, and only then register the Actions
variables. [Image recipe and dependency notes](../../docker/torch213-npu/README.md)

Give the private repository's Linux ARM64 self-hosted runner the label
`colossalai-npu-910b` and configure the table below in the repository's
Actions variables. Device mapping uses the driver's `/dev/davinciN` nodes and
read-only driver directories. [Ascend container device mounting](https://www.hiascend.com/document/detail/en/mindie/230/quickstart/mindiesd_quickstart_0003.html)

| Variable | Value |
| --- | --- |
| `COLOSSAL_NPU_IMAGE` | Full `sha256:…` ID of the core image from the step above, or a `repository@sha256:…` already loaded on the host. |
| `COLOSSAL_NPU_GDN_IMAGE` | Full image ID or digest that passed GDN validation, used by jobs that select `gdn` manually. |
| `COLOSSAL_NPU_DEVICES` | Physical card indices assigned to CI, comma separated. One card is enough for the default smoke test. |
| `COLOSSAL_NPU_LOCK` | Absolute path of the lock file shared by this set of cards; the parent directory must be writable by the runner. Manual container jobs use the same lock, and so must anything else on the host that takes boards -- see the note below. |

**The lock path is configured in two places, and they have to name the same
file.** This variable is what the workflow takes; anything else on the host that
allocates boards -- a nightly batch run, a hand-driven container -- takes a lock
of its own from its own configuration. When the two paths differ, each side
serialises only against itself, the "select the cards inside the lock" step buys
nothing, and two runs can pick the same board. The failure does not look like
contention: a container sitting between two test cases has no compute process,
zero AICore utilisation and only baseline HBM, so the idle check reports that
board as free, and the run that loses sees no device at all rather than a slow
one -- `Need N visible Ascend device(s), found 0` outside the container and
`dcmi model initialized failed, because the device is used` inside it. So when
you move this to another machine or another checkout, change both; changing only
this variable fails silently.

The workflow runs on a private repository only. Under **CI / Ascend 910B** in
Actions you can dispatch it by hand against your branch, choosing `core` or
`gdn` and optionally one pytest node. A dispatched run takes **one board by default** and the `boards`
input raises it, so a selector that spawns two or four ranks can be dispatched
directly instead of on a scratch branch with an edited workflow. Ask for as many
boards as the selector spawns ranks: the suites assert that the visible device
count equals the world size. A pull request always runs at one board, because
what it runs is the single-card smoke test. When first configuring the runner,
export `COLOSSAL_NPU_IMAGE`, `COLOSSAL_NPU_DEVICES`, and `COLOSSAL_NPU_LOCK`
and use the same launcher to validate the core path.

```bash
bash .github/scripts/ci/run_npu_container.sh ../results/npu-first-run
```

### Running on every pull request

The same workflow also runs on `pull_request` against `npu/dev` and `main`,
narrowed by `paths:` to the sources that can change what a board runs, so a
documentation-only change never queues for hardware. Two jobs then make the
run itself safe to put on a machine other people are working on.

`Check idle 910B capacity` asks `check_idle_npus.py` how many boards are free.
If the answer is short of what the run needs, the job still succeeds, writes
the reason into the job summary, and the run below is **skipped rather than
failed** -- somebody else's training job is not a defect in the pull request.

`Smoke on an idle 910B` then runs the container launcher with
`COLOSSAL_NPU_DEVICES=auto`, which picks the boards again **inside the pool
lock**, immediately before `docker create`. The capacity job decides whether
starting is worth it; this second choice is what keeps a run off a board that
was taken while the job waited. If that second pick comes up short the job
**fails** rather than skipping: a green check that ran nothing would be worse
than a red one somebody has to read, so expect an occasional red that belongs
to the host's other users rather than to the pull request. Results go to the
job summary as a table of
suites, counts, and any failure message, so reviewing a run does not mean
downloading an artifact. The artifact is still uploaded for the full logs.

Both jobs carry the same guard, which `check_pr_runner_policy.py` and
`test_draft_pr_workflows.py` enforce: a private repository, a head branch in
this repository rather than a fork, an author who is an owner, member, or
collaborator, and a pull request that has left draft. `concurrency` cancels a
superseded run, because queuing work for a commit nobody will look at spends
capacity that belongs to somebody else.

Three settings control how boards are chosen.

| Variable | Meaning |
| --- | --- |
| `COLOSSAL_NPU_DEVICES` | Explicit board indices, or `auto` to choose from whatever is free at launch time. |
| `COLOSSAL_NPU_POOL` | With `auto`, the boards CI may use at all. Empty means every board on the host. Keep this set to the indices the host's owner allocated. |
| `COLOSSAL_NPU_DEVICE_COUNT` | With `auto`, how many boards one run needs. Empty means one. |

Three more repository variables carry the host's own quirks into the run. Each
is empty by default and empty means the strict behaviour, so a host that does
not need one simply never sets it.

| Variable | Set it when |
| --- | --- |
| `COLOSSAL_NPU_SECCOMP` | The host's runc cannot load a seccomp filter, as described below. `unconfined` on the reserved 910B; without it every container exits 125 at `docker create`. |
| `COLOSSAL_NPU_INIT` | The daemon has no `docker-init` binary. `0` on the reserved 910B. |
| `ASCEND_UB_CAPACITY_BITS` | Running the `gdn` profile, which otherwise falls back to a third of the real Unified Buffer. `1572864` for a 910B2; read the SoC's own `.ini` on any other machine. |

**Two limits worth stating plainly.** `npu-smi` reports what is running now, so
this can refuse a board somebody is using but cannot know about one somebody is
about to use. And the pool lock only coordinates the jobs that take it; a
colleague starting work by hand does not. Choosing inside the lock shortens the
exposure to about a second and the run releases its boards as soon as it is
done, but neither removes it. Narrowing `COLOSSAL_NPU_POOL` is the lever if the
host's owner wants more headroom; the `boards` input moves the other way, so a
dispatch that asks for more than it needs holds boards somebody else is waiting
on for the length of the run.

## Three-layer CI rollout

The replacement test pipeline is being qualified in three resource tiers. The
legacy example and compatibility workflows remain enabled for non-Draft PRs
while the new tiers are validated. Retiring any additional legacy workflow
must also account for required checks, notifications, and repository rules.

The initial `e1-gpu-on-pr.yml` host-venv workflow has been retired in favor of
the container-based Layer 2 workflow. Its accelerator test is covered by batch
2 and its two-rank DP dataloader test by batch 5. Do not restore the personal
Python-environment path as a fallback. The `colossalai-e1-h20` runner label and
the infrastructure-only `e1-runner-bootstrap.yml` probe are retained; retiring
a workflow does not unregister or reconfigure the runner.

Before merging this retirement, check branch protection and rulesets for the
old `gpu-smoke` check from `ColossalAI GPU on internal PR`. If it is required,
migrate that specific requirement to the qualified full Layer 2 check
`Torch 2.13 GPU core (batches 2 and 5) / run-batches`; do not substitute the
Draft-only smoke check or remove unrelated requirements. Removing a workflow
file does not update repository settings or cancel existing runs. Other PRs
will stop using E1 once their workflow snapshot includes this removal.

The legacy `Build on PR` workflow (`build_on_pr.yml`) and its dedicated
`report_test_coverage.yml` consumer have also been retired. CPU checks and GPU
regressions use the three-layer pipeline; container batch 3 retains the
`BUILD_EXT=1` AOT compilation check. The batch manifest, not the old broad
`pytest tests/` invocation, defines the replacement's coverage. Dependency,
toolchain, and kernel changes still need the relevant Layer 3 batches; a Layer
2 pass alone does not replace that validation.

Before merging, also check for required statuses named `Detect file change`
or `Build and Test Colossal-AI` from the old PR build and migrate their policy
to qualified layer checks. Deleting these files does not change branch
protection, cancel queued/running jobs, or unregister any runner. Old runs
retain their workflow snapshots. The old coverage-comment feature is removed,
not migrated: the new pytest reports do not imply code-coverage measurement.
Legacy scheduled builds, example/compatibility checks, and release workflows
are outside this retirement and remain enabled.

| Layer | Workflow file | Trigger | Coverage and resources |
| --- | --- | --- | --- |
| 1 | `ci_layer_1_pr.yml` | Every pull request to `main` | Formatting and genuinely CPU-only unit tests on GitHub-hosted runners. |
| Draft smoke | `ci_layer_2_gpu_pr.yml` | Trusted same-repository Draft pull requests | Only batch 4a, in a container on `colossalai-e1-h20`, using the separate smoke GPU pool. |
| 2 | `ci_layer_2_gpu_pr.yml` | Trusted same-repository Ready pull requests and manual dispatch | Core batches 2, 4a and 5 in containers on the `colossalai-e1-h20` runner. |
| 3 | `ci_layer_3_full.yml` | Weekly schedule and manual dispatch | The complete GPU batch set, including four- and eight-GPU coverage. |
| Monitor | `ci_gpu_idle_monitor.yml` | Hourly schedule and manual dispatch | Probes the authorized H20 pool; runs layer 2 with at least two idle GPUs and layer 3 with all eight idle GPUs. |
| Shared | `ci_reusable_gpu_batches.yml` | Called by layers 2 and 3 | Fetches the pinned source, runs selected batches, uploads reports, and writes the run summary. |

Layer 2 retains its historical check name, `Torch 2.13 GPU core (batches 2 and 5)`,
so existing required-check rules do not break; its actual batch list now also
includes `4a`. Rename that check only together with branch-protection settings.

### Draft PR container validation

A trusted same-repository Draft PR runs the separate check
`Torch 2.13 container smoke (batch 4a)`. It calls the same container executor as
the full GPU jobs, tests the PR merge SHA, uploads its own reports, and removes
only its own containers. Batch 4a requires one GPU, runs with `FAST_MODE=0`, and
is unaffected by `FAST_TEST`. The entire smoke job has a 15-minute limit,
including source download and waiting for the shared GPU lock.

Set `COLOSSAL_CI_SMOKE_GPU_POOL` to GPUs explicitly authorized for the smoke
test window (for example `3` for physical GPU 3 on the runner host). It is a
separate repository variable, **not** a replacement for `COLOSSAL_GPU_POOL`.
An unset/empty smoke pool fails before starting containers or allocating GPUs;
it never falls back to the main pool. Clear the smoke variable when temporary
authorization expires. Both profiles use the same `COLOSSAL_GPU_LOCK` and
`COLOSSAL_CI_IMAGE`; a smoke-only lock would not coordinate with scheduled CI.

When the PR becomes Ready, `ready_for_review` starts the full `2 4a 5` check
using the main pool. Converting it back to Draft cancels the previous Layer 2
run through the existing per-PR concurrency group and starts the smoke route.
The two jobs have different check names: a green smoke is not evidence that
the skipped full regression passed. Do not bypass required full checks to merge.
External forks and authors outside OWNER/MEMBER/COLLABORATOR do not run either
GPU route. Manual Layer 2 dispatch remains a full regression, not a smoke run.

Remaining legacy PR GPU/private-runner jobs are gated out for Draft PRs,
including compatibility matrices and CUDA extension builds. Their Ready-PR
behavior and existing explicit manual triggers are retained. These admission conditions do
not cancel legacy runs already started while a PR was Ready; inspect those runs
separately before assuming that converting a PR to Draft has freed every GPU.
Scheduled jobs are unchanged and may still hold the shared lock. CPU/lint jobs
remain available for Drafts and forks.

Execution path:

```text
layer trigger
    -> reusable GPU workflow
        -> git mode (default): original pinned Git fetch on the GPU runner
           OR artifact mode (opt-in): hosted pack -> Actions artifact -> GPU import
        -> verify the preloaded dependency image by immutable image ID
        -> run_gpu_batch.py (host GPU lock + idle-device checks)
            -> container_batch.py (one disposable container per batch)
                -> run_container_batch.sh (install this source SHA)
                    -> run_colossalai_batch.sh (existing test membership)
```

The default `source_transport: git` retains the original two bounded Git fetch
attempts and verification. Existing Layer 3 and monitor callers omit the input
and keep that default. Only `source_transport: artifact` runs hosted preparation
and artifact download; there is no automatic fallback between the two modes.

For a trusted Layer 2 PR, add the `ci/source-relay` label **before** the next
push/ready/reopen event to opt in. Label changes alone do not start a new run,
and rerunning an old event does not refresh its label payload. Manual Layer 2
dispatch has an explicit `git`/`artifact` choice, defaulting to `git`. The label
does not bypass the existing head-repository/author-association/Draft guards.

The opt-in source relay avoids Git smart-HTTP access from the private GPU network.
It transfers Git objects, rather than executing a downloaded source script.
The GPU runner rebuilds a private shallow repository, verifies the requested
commit, checks object integrity and requires a clean working tree. It receives
neither checkout credentials nor an alternate object store. The artifact ID is
the output of the hosted job in this workflow run, so rerunning only a failed
GPU job reuses the same producer's source artifact. If the artifact has expired,
rerun the producer as well. Missing, corrupted or mismatched source fails closed.
No proxy configuration or host Git configuration is required.

The existing `run-batches` check starts its validation gate even if preparation
failed; producer failure or an empty/non-numeric artifact ID makes that check
fail before source execution or GPU allocation. Whole-workflow cancellation
still stops it. Artifact download has a five-minute limit and digest mismatch
is an error. A failed artifact verification never silently falls back to Git.

This is a compatible opt-in extension, not a zero-cost equivalence: artifact
mode adds hosted-runner queue time (preparation has a separate ten-minute cap),
artifact-service availability/storage/retention, and download time. A failed
producer still needs a short GPU-runner job slot to report the existing check
as failed, but acquires no GPUs. Its shallow checkout preserves original object
IDs and file modes, but has no `origin` or `FETCH_HEAD`; consumers requiring those
must use Git mode. Even with a conditional step skipped, the Actions runner can
resolve/download the pinned action during job setup, so the default mode is not
a claim of identical network dependencies. Public/private runner admission,
permissions, images, GPU pools/locks and batch/test membership are unchanged.

Rollback of an opted-in PR means removing its label before a fresh PR event,
or selecting `git` on a new manual run. It does not change the event payload or
source revision of an already-running/historical run. When reviewing this change,
distinguish unchanged source/test semantics from the additional service and job
dependencies; successful relay tests do not establish zero operational impact.

`.github/scripts/ci/run_colossalai_batch.sh` is the source of truth for batch
membership and per-batch GPU counts. Layer 2 selects the fast core subset;
layer 3 selects the full set. Keeping batch definitions in one place prevents
the two layers from silently diverging.

The `cpu` batch used by layer 1 is deliberately different from the historical
GPU batch 1. It hides CUDA and verifies that CUDA is unavailable before running
tests. GPU selection fails closed when device occupancy cannot be determined,
and a host lock prevents two CI jobs on this runner from selecting the same
devices. The host lock complements rather than replaces the team's external
reservation policy.

The hourly monitor is deliberately capacity-aware. It skips layer 2 unless
all of its batches can be admitted, and skips the full layer 3 matrix unless
all eight GPUs are idle. The normal per-batch selector checks occupancy again
immediately before every launch, so a stale hourly probe still fails closed.

### Rollout configuration

1. Keep the `colossalai-e1-h20` runner label restricted to this repository.
2. Set `COLOSSAL_GPU_POOL` to the **authorized** comma-separated physical GPU
   indices, and `COLOSSAL_GPU_LOCK` to the shared lock file used by every CI
   executor on this machine. Both variables are required; there is no personal
   directory default. The monitor and GPU jobs must use the same lock.
3. Build and validate the [dependency image](../../docker/torch213/README.md)
   on the runner's Docker daemon (or import it once with `docker load`). Set
   `COLOSSAL_CI_IMAGE` to its full local `sha256:<64 hex digits>` image ID.
   The runner needs Docker access, NVIDIA Container Toolkit, a compatible driver,
   and host Python 3.10+ with PyYAML. Publishing the image is **not required**.
   The Docker daemon/context used for provisioning and CI must match. CI no longer needs
   `COLOSSAL_TORCH213_VENV` or `COLOSSAL_CUDA130_HOME`. Layer 1 remains CPU-only.
4. Make `Formatting` and `CPU unit tests` required only after layer 1 has passed
   repeatedly. Make layer 2 required only after GPU capacity and the trusted-PR
   policy have been agreed.
5. Never execute unreviewed fork pull-request code on the persistent
   self-hosted runner. External contributions must be reviewed and tested from
   a trusted ref.
6. Add another Torch/CUDA profile to layer 3 only after its isolated environment
   or pinned image has been provisioned.

### Container execution and image rollout

The image holds Python dependencies and CUDA build tools, **not ColossalAI**.
The workflow fetches the exact source SHA into a standalone shallow Git checkout
without stored credentials. Commit/tree metadata uses a blob-filtered Git fetch;
the compressed source archive supplies the working files. HEAD and the clean
working tree are verified against the commit's Git tree without lazy network
fetches before the read-only mount. Git metadata is retained for numerical
acceptance report provenance; it never
points into a personal host worktree. Each batch copies it into its private
tmpfs workspace and creates a small writable venv that
references the image dependencies, and installs the checkout with `--no-deps
--no-build-isolation`. Batch 3 sets `BUILD_EXT=1` to check AOT compilation;
other batches use source-specific JIT kernels as needed. Compiler caches are
fresh per container. The initial rollout intentionally has no shared cache or
testmon incremental selection.

The container rejects a mismatch between the source's image recipe/locks and
the files embedded in the image. Updating a lock file alone cannot make CI
silently validate the old dependency environment.

The host selector passes **GPU UUIDs** to Docker, not `--gpus all`. Inside the
container, the allocated devices become logical `0,1,...`; host indices must
not be reused there. The launcher resolves the allocated UUIDs to device minors
and explicitly grants only those GPU nodes plus the CUDA control nodes. This
preserves device access across container resource updates with the systemd
cgroup driver. Before tests, every visible GPU must complete a small CUDA
allocation, computation and synchronization; enumeration alone is insufficient.
No personal venv, host CUDA toolkit, home directory,
credentials or Docker socket is mounted. Only the report bind is writable;
containers run as the runner UID/GID so artifact ownership stays correct.
Containers are not a security boundary for hostile pull requests: the host
scripts still have Docker access. Keep the trusted-ref policy and runner-group
restrictions.

Disposable source, HOME and compiler caches use a private `/tmp` tmpfs instead
of the overlay2 writable layer. Its maximum size equals `COLOSSAL_CI_MEMORY`;
tmpfs pages and test processes share that existing memory budget. This avoids
the observed overlay2 removal failure under the temporary HOME directory; it
does not repair containers already stuck in removal. Cleanup errors remain
failures and are recorded separately from the container's exit code.

| Repository variable | Default / purpose |
| --- | --- |
| `COLOSSAL_CI_IMAGE` | Required, full local `sha256:image-ID` (or an already-loaded registry digest). No tag, automatic pull or host-environment fallback. |
| `COLOSSAL_GPU_POOL` | Required, GPUs reserved/authorized for CI. Idle does not mean authorized. |
| `COLOSSAL_CI_SMOKE_GPU_POOL` | Required for Draft smoke only. Authorized candidate GPUs for its one-GPU batch 4a; never falls back to the main pool. |
| `COLOSSAL_GPU_LOCK` | Required, agreed shared host lock. Use the same path as legacy executors. |
| `COLOSSAL_CI_CPUS` | `8`, CPU quota per active container. |
| `COLOSSAL_CI_MEMORY` | `64g`, RAM limit; swap does not add to this limit. |
| `COLOSSAL_CI_SHM` | `8g`, private shared memory for multiprocessing/NCCL. |

Tune RAM/CPU limits with the administrator before the full eight-GPU matrix;
CPU-offload tests can need more RAM than the initial smoke profile. These limits
do not reserve GPU memory or cap image/layer disk usage. Docker build/load/run
write to daemon storage, so keeping the checkout and exported image `.tar` in a
personal directory is **not** equivalent to confining all writes there. Do not
move the shared daemon's data root or restart it to achieve personal isolation.

Bootstrap with **one PR**: first build the candidate from the local branch on
an approved builder; verify dependencies; build/load it on the test daemon;
qualify batches `4a`, `3`, `4b`, then `2 5` and cancellation cleanup on allocated
GPUs using `run_gpu_batch.py --image sha256:...`. None of these steps requires
opening or merging a PR, publishing the image, or upgrading the host venv.
Save the qualified image ID, source SHA and test reports, optionally archive the
image with `docker save`, then configure the runner/repository variables and
open the single combined PR. GitHub event triggering, permissions and artifact
upload still need verification on that PR; fix them on the same branch/PR.
Open it as a **Draft** first to qualify only the container smoke route. Configure
the smoke pool independently; do not shrink the main pool to one GPU, which
would prevent normal two-/four-/eight-GPU jobs from running. After the Draft
check succeeds, arrange resources for the full Layer 2 job and mark the same PR
Ready. The GPU profile is not fully qualified by one FP8 smoke test alone.
Merge only after reviewing failures and skipped coverage.
Do not merge the workflow switch before the image and runner are ready.
Subsequent code-only PRs reuse the image and install their own source. Rebuild
the image when the lock files, base/toolchain or Dockerfile change, not on every
PR or `version.txt` change. This CI image is separate from the user release image.

An image tar is a portable backup, not an executable container directory.
Load it once into the actual runner daemon when restoring or moving machines;
ordinary runs reuse the local image without repeatedly loading the tar. If
several machines share the runner label, preload the same image on each one
or restrict the job to the provisioned runner. No registry credentials are needed.

For rollback, select a previously **qualified** image ID compatible with
the source under test, or revert the executor switch. Do not silently fall back
to a developer's venv. The E1 host-venv PR workflow and legacy `Build on PR`
workflow are retired. Legacy scheduled builds, example/compatibility checks,
and the release pipeline are retained. The remaining legacy GPU/private-runner
PR jobs are gated out for Drafts.

`FAST_MODE=1` continues to reduce the model matrices of batches 2 and 5; batch
4a is unaffected. Layer 3 defaults to `FAST_MODE=0`, which unsets `FAST_TEST`.
Installing testmon does not enable selection: a later change must validate
coverage recording, image/batch-scoped persistent data, multiprocessing and
CUDA/C++ change invalidation before opting in. Core smoke and full regressions
must remain unconditional.

### Failure diagnosis and targeted validation

Layer 3 accepts an explicit `batches` input. After changing code, rerun the
affected batches (for example `10 8 9 9q`) with `fast_mode=false` before another
complete matrix. A capacity skip is not a successful GPU test, and an optional
dependency skip is not validation of that dependency's kernel. Keep skipped
test counts and reasons visible in the uploaded pytest reports.

Qwen2/Qwen3 combine pipeline and sequence parallelism: later pipeline stages
receive a local sequence slice, but both query and key mask lengths must match
the full sequence used by attention. A rank-local shape error can otherwise
look like a communication timeout if collective process-group destruction
blocks while the other ranks wait for messages. Avoid collective destruction
while unwinding an exception so the original worker error can reach pytest.

The batch wrapper uses `run_with_timeout.py` to supervise a dedicated test
process group and clean its workers before the logging `tee` waits for EOF.
The GPU runner also checks whether the batch process exited
while streaming logs; it must not wait indefinitely for EOF held open by
orphaned workers. In container mode it also removes the uniquely named container
while still holding the lock; both ownership labels and the exact name must
match. An `always()` step retries cleanup for this job's scope on cancellation.
It never runs `docker system prune`, daemon-wide cleanup or unrelated-process
termination. A runner crash, forced kill or unavailable Docker daemon can still
prevent cleanup: stop admitting jobs and have the administrator inspect the
reported container name/scope before returning the runner to service.

## Active workflow inventory

### Fork-safe pull request checks

| Workflow file | Trigger | Purpose |
| --- | --- | --- |
| `fork_pr_checks.yml` | Every pull request to `main` | Runs repository lint, runner-policy checks, and selected CPU unit tests on isolated GitHub-hosted runners. |

The workflow uses the `pull_request` event, a read-only token, no secrets, and no
GPU or self-hosted runner. Results are reported on the upstream pull request's
Checks page, including pull requests from forks. GitHub may require a maintainer
to approve the first workflow run from an outside contributor.

This existing fork-safe gate remains enabled alongside layer 1 during rollout.
Consolidating their overlapping CPU and formatting checks and migrating required
check names is a separate change.

Existing jobs that execute unmerged code on GPU or private runners are limited
to branches in this repository. Because a `pull_request` workflow definition is
itself part of the untrusted pull request merge commit, that condition is defense
in depth rather than an administrative security boundary. Repository owners must
also enforce organization or enterprise Actions policies, or restrict self-hosted
runner groups to approved workflows, in GitHub settings.

### Tests and builds

| Workflow file | Trigger | Purpose |
| --- | --- | --- |
| `build_on_schedule.yml` | Schedule or manual dispatch | Legacy scheduled full unit tests. |
| `example_check_on_pr.yml` | Pull request | Runs tests for examples affected by a pull request. |
| `example_check_on_schedule.yml` | Schedule or manual dispatch | Runs the scheduled example suite. |
| `example_check_on_dispatch.yml` | Manual dispatch | Runs one or more explicitly selected example directories. |
| `compatibility_test_on_pr.yml` | Changes to `version.txt` or `.compatibility` in a pull request | Tests the compatibility matrix used by a release pull request. |
| `compatibility_test_on_schedule.yml` | Schedule or manual dispatch | Runs the compatibility matrix from `.compatibility`. |
| `compatibility_test_on_dispatch.yml` | Manual dispatch | Runs the required Torch and CUDA version inputs. Neither input has an implicit `all` default. |
| `cuda_ext_check_before_merge.yml` | Release pull request or manual dispatch | Checks CUDA extension builds before release. |
| `requirements_compatibility.yml` | Scoped requirements changes or manual dispatch | Validates dependency installation and compatibility. |
| `run_chatgpt_examples.yml` | Pull request | Runs ChatGPT example checks when their scoped files change. |
| `run_chatgpt_unit_tests.yml` | Pull request | Runs ChatGPT unit tests when their scoped files change. |
| `run_colossalqa_unit_tests.yml` | Pull request | Runs ColossalQA unit tests when their scoped files change. |

### Documentation

| Workflow file | Trigger | Purpose |
| --- | --- | --- |
| `doc_check_on_pr.yml` | Pull request | Checks documentation changes. |
| `doc_test_on_pr.yml` | Pull request | Builds and tests documentation for a pull request. |
| `doc_test_on_schedule.yml` | Schedule or manual dispatch | Runs scheduled documentation tests. |
| `doc_build_on_schedule_after_release.yml` | Schedule, release, or manual dispatch | Builds published documentation on schedule and after a release. |

### Releases

| Workflow file | Trigger | Purpose |
| --- | --- | --- |
| `draft_github_release_post_after_merge.yml` | Release pull request, release event, or manual dispatch | Drafts the GitHub release notes. |
| `release_pypi_after_merge.yml` | Merged release pull request or manual dispatch | Publishes a release to PyPI. |
| `release_test_pypi_before_merge.yml` | Release pull request | Publishes a candidate build to TestPyPI. |
| `release_nightly_on_schedule.yml` | Schedule or manual dispatch | Publishes the nightly package. |
| `release_docker_after_publish.yml` | Published release or manual dispatch | Publishes the release Docker image after the GitHub release is published. |

### Runner qualification

| Workflow file | Trigger | Purpose |
| --- | --- | --- |
| `e1-runner-bootstrap.yml` | Scoped push or manual dispatch | Qualifies the E1 self-hosted runner and its runtime. |

### Repository maintenance

| Workflow file | Trigger | Purpose |
| --- | --- | --- |
| `close_inactive.yml` | Schedule | Closes inactive issues according to the repository policy. |
| `translate_comment.yml` | Issue or issue-comment event | Translates issue content and comments. |
| `report_leaderboard_to_lark.yml` | Schedule or manual dispatch | Sends the community activity report to Lark. |

## Compatibility configuration

`.compatibility` lists supported Torch/CUDA image tags, one per line. The
compatibility PR and scheduled workflows read this file to build their container
matrix. The manual compatibility workflow instead requires explicit comma-
separated Torch and CUDA version inputs.

## CUDA extension configuration

`.cuda_ext.json` controls which CUDA versions are checked by the extension build
workflow. Each entry defines the Torch installation command and CUDA image used
for the check.

```json
{
  "build": [
    {
      "torch_command": "",
      "cuda_image": ""
    }
  ]
}
```

## Manual runs

See the GitHub documentation for
[manually running a workflow](https://docs.github.com/en/actions/managing-workflow-runs/manually-running-a-workflow).
