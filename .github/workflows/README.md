# CI/CD workflows

## Overview

Colossal-AI uses GitHub Actions for pull-request checks, GPU regressions,
documentation, releases, and repository maintenance. This document describes
the workflow files that are currently present in this directory.

A pull request that changes `version.txt` is treated as a release pull request
by the release workflows.

## 昇腾 910B CI

在已装好项目依赖、已分配 NPU 的开发环境，行嘉和 Yixuan 可以从各自分支的仓库根目录直接跑以下命令。`core` 在单卡上完成一次 BF16 前向、反向和参数更新。在已验证的 FLA 开发环境，`gdn` 还会检查 Gated DeltaNet 的前向和反向。

```bash
python -m tests.kit.run_npu_ci --smoke --profile core --output ../results/npu-core
python -m tests.kit.run_npu_ci --smoke --profile gdn --output ../results/npu-gdn
```

测试自己的改动时，将 pytest 文件或节点 ID 放在 `--` 后面。下面使用仓库中已有的测试文件示范选择方式，N2、N3 有训练用例后可直接换成对应的节点。多卡用例通过 `--devices N` 检查可见卡数，进程启动方式由各自用例决定。

```bash
python -m tests.kit.run_npu_ci --devices 1 --output ../results/npu-selected -- tests/test_shardformer/test_npu_attention_args.py
```

### 本机夜间批跑

在已配置项目训练依赖及 CANN 环境的 910B2 主机，从含有模型用例的 checkout 运行。把三个环境变量设为该分支实际的 pytest 文件或节点 ID，同一模型有多组测试时可以重复对应参数。`--devices` 取本轮用例需要的卡数，`--pool` 可以限定允许使用的物理卡。

```bash
python -m tests.kit.run_npu_nightly --output-dir ../results/npu-nightly \
  --lock ../npu-ci.lock --devices 2 --profile core \
  --qwen3-moe "$QWEN3_MOE_TEST" --qwen3-5 "$QWEN35_DENSE_TEST" \
  --qwen3-5-moe "$QWEN35_MOE_TEST"
```

`gdn` profile 需要 C++ 工具链：Triton-Ascend 的后端在初始化时会现场编译一个 pybind11 扩展，只认 `clang++`、`g++` 或 `CC`。正式镜像自带工具链和配套头文件。缺工具链时入口不占卡、不取锁，直接以退出码 2 退让并在 `run.log` 写明原因。

`BMS-JSMX-20260720-02` 的宿主在 2026-11-26 补装了 `gcc-c++` 与 `libstdc++-devel`，**因此这台机器上 `gdn` 现在裸机即可运行，不再必须配 `--container`**（在那之前宿主只有 `gcc`，GDN 只能跑在镜像里）。裸机跑 `gdn` 要让 `PYTHONPATH` 含 FLA 与 Triton-Ascend 所在的目录：该环境把它们装在一个 `--target` 叠加层里，而 CANN 的初始化脚本会 `unset PYTHONPATH`，所以叠加层必须在 source 之后再加回去。`core` 档刻意不挂该叠加层，以保持「无 FLA 环境」的语义。

FLA 的分块大小取自 Unified Buffer 容量，而它在多数环境里 import 不到 `tbe.common.platform`（CANN 把它放在自己的 site-packages 下，且依赖 scipy），于是退到保守的 65536 字节——**910B2 的实际值是 196608**，见 CANN 自带的 `data/platform_config/Ascend910B2.ini`。FLA 的 `ASCEND_UB_CAPACITY_BITS` 以 **bit** 为单位，所以这台机器上设 `196608 * 8 = 1572864`。容器入口会把该变量转发进容器（容器环境是显式白名单，不设就等于没有）。换机器时先看 `torch_npu` 报的 SoC 名，再读对应的 `.ini`，不要照抄这个数。

入口持有卡池共用的锁，间隔两秒读取两次 `npu-smi info`。两次均无计算进程、AICore 为零、健康正常且 HBM 占用不超过 4096 MB 的 910B2 才会被选中。这个显存阈值依据本机闲卡约 3.4 GiB 的常驻占用。设置了 `COLOSSAL_NPU_DEVICES` 或 `ASCEND_RT_VISIBLE_DEVICES` 时只在指定范围内选卡。卡数不足或锁被占用时记录原因，本次退出，由下次调度重试。

每次会在输出目录下新建 `nightly-*`，保存卡状态、`run.log`、`junit.xml` 和 `summary.md`。模型测试运行后，`l1/` 下还会保留各自的 pytest 日志。退出码 0 表示冒烟和三个模型都通过，1 表示运行或测试失败，2 表示有未覆盖的用例或空闲卡不足。尚未接入的模型可省略其参数，汇总会标明缺少用例。

需要定时运行时，可将下面一行加入负责调度的账号的 crontab。共用账号可能没有调度权限，`BMS-JSMX-20260720-02` 的 `devuser` 就同时被 `crontab` 和 `at` 拒绝，也没有可用的 `systemd --user`，这种情况需要由有权限的账号、系统级 `cron.d` 条目或常驻进程来触发。将示例绝对路径换成实际值；`npu-nightly.env` 是本机的 shell 配置，包含与交互运行相同的 CANN 初始化、PATH 和上述三个测试节点。示例使用调度主机的本地时间，每天 00:10 启动一轮。

```cron
10 0 * * * /bin/bash -c '. /path/to/npu-nightly.env && cd /path/to/colossalai-npu && exec /path/to/train-env/bin/python -B -m tests.kit.run_npu_nightly --output-dir /path/to/results/npu-nightly --lock /path/to/npu-ci.lock --devices 2 --profile core --qwen3-moe "$QWEN3_MOE_TEST" --qwen3-5 "$QWEN35_DENSE_TEST" --qwen3-5-moe "$QWEN35_MOE_TEST"'
```

正式镜像已在本机加载时，设置 `COLOSSAL_NPU_IMAGE` 为对应 profile 的完整镜像 ID，可在夜跑命令中加 `--container`，使用同一套选卡、批跑和汇总流程。手动容器冒烟和夜跑应使用同一个锁文件。

### 构建镜像与手动 Actions

在有构建权限的 ARM64 主机上，从仓库根目录构建依赖镜像。基础镜像使用项目指定的 Python 3.12、CANN 9.1.0 和 torch-npu 2.13.0rc1，可用 `NPU_IMAGE` 指定内部镜像站的相同基座。构建成功后取本地镜像 ID。

```bash
docker build -f docker/torch213-npu/Dockerfile \
  --build-arg NPU_IMAGE=image-cloud.luchentech.com/ascendai/torch-npu:2.13.0rc1-cann9.1.0-910b-openeuler24.03-py3.12 \
  -t colossalai-npu-ci:torch213 .
docker image inspect --format '{{.Id}}' colossalai-npu-ci:torch213
```

`BMS-JSMX-20260720-02` 上的 Docker 是 **18.09.0（API 1.39）**，这决定了两件事。一是容器入口不能用更新版本才有的 flag：`--pull` 到 20.10 才进 `docker create`，而 18.09 遇到未知 flag 会在建容器之前就退出，等于这台机器上一个 NPU 作业都起不来。`test_npu_container.py` 里的 `test_launcher_avoids_flags_newer_than_docker_18_09` 守住这条，因为单元测试用的假 docker 来者不拒，光靠它发现不了。二是 `Dockerfile` 里的 `RUN --mount=type=bind` 属于 BuildKit 语法，18.09 的 BuildKit 只是 opt-in 且在本机尚未验证；若构建报语法错，改用较新的 ARM64 构建机，或把 wheel 缓存改成在同一个 `RUN` 内按锁文件里的固定 URL 和哈希取得（装完即删，不落层）。

三是这台机器的 runc 无法把 seccomp 过滤器装进 5.10 内核，报 `unable to init seccomp: error loading seccomp filter into kernel: errno 524`，**每一个容器都在 `docker create` 阶段就以 125 退出**。实测对照：默认 profile 退出 125，加 `--security-opt seccomp=unconfined` 后退出 0，并能在容器内看到 `/dev/davinci0`、`torch.npu.is_available() == True`、完成一次 BF16 矩阵乘。因此容器入口支持 `COLOSSAL_NPU_SECCOMP`：留空则沿用守护进程的默认 profile（其他 runner 保持收紧），值为 `unconfined` 或一个可读的 profile 文件路径时才放宽，且只在需要的主机上设置。放宽的只有 seccomp 一项，其余限制照旧——非 root 用户、`no-new-privileges`、`--network none`、源码只读挂载。该变量与其他入参一起在取卡池锁之前校验，值非法时作业不会排队。

**这台机器上 `docker build` 走不通，镜像要用 `docker run` + `docker commit` 产出。** 上面那条 seccomp 放宽只对 `docker run` 有效：经典构建器虽然 CLI 接受 `--security-opt`，守护进程却直接拒绝（`The daemon on this platform does not support setting security options on build`）；`DOCKER_BUILDKIT=1` 也不行，它的执行器在**第一个 COPY 步**就撞同一个 `errno 524`。因此在换到可正常构建的 ARM64 主机之前，本机的产出方式是：以固定基座启动一个带 `seccomp=unconfined` 的容器，按 `Dockerfile` 的步骤顺序执行，再 `docker commit`。**`Dockerfile` 仍是唯一事实来源**——复刻时文件清单与 `sha256sum` 的顺序必须与配方一致，这样容器入口校验的 `npu-inputs.sha256` 不变；wheel 缓存用绑定挂载代替 `COPY`，绑定挂载不进可写层，等效于多阶段构建把它挡在发布层之外。

**依赖来源。** 本机到 `pypi.org` 实测仅约 30 kB/s（14 MB 的 numpy 要 7 分 40 秒），直连 pypi 构建会超时。应把 `PIP_INDEX_URL` 指向本地 PEP 503 索引。另注意 `requirements-vision.lock` 用直接 https URL 钉 torchvision，pip 会无视 `--index-url` 去取该 URL，所以完全断网的构建会在这一步因 DNS 失败；其余 114 项共享锁已验证可完全离线解析。

`devuser` 通过 **`docker` 组**访问 root 守护进程，不需要 sudo。注意两点：该组成员等价于宿主 root，所以只用于本项目的构建和运行；`/var/lib/docker` 与工作区同在 `/dev/sda2`，而这台机器上另有多位同事的容器在跑。构建前务必先看 `df -h /` 和 `docker system df`，别把共用根分区写满。

GDN 候选镜像在相同构建命令中增加 `--build-arg NPU_PROFILE=gdn`，并使用单独的镜像标签。它锁定群里验证的 FLA 和 Triton-Ascend 版本，保留供应商 wheel 与共用依赖之间的已知版本冲突记录。首次上卡时，将候选镜像 ID 赋给 `COLOSSAL_NPU_IMAGE`，并设 `COLOSSAL_NPU_PROFILE=gdn` 运行下方容器入口，检查输出的 `pip-check.txt` 和 GDN 的 JUnit 结果，再登记 Actions 变量。[镜像配方与依赖说明](../../docker/torch213-npu/README.md)

给私有仓库的 Linux ARM64 self-hosted runner 加上标签 `colossalai-npu-910b`，并在仓库的 Actions variables 配置下表。设备映射采用驱动的 `/dev/davinciN` 节点和只读驱动目录。[昇腾容器设备挂载说明](https://www.hiascend.com/document/detail/en/mindie/230/quickstart/mindiesd_quickstart_0003.html)

| 变量 | 值 |
| --- | --- |
| `COLOSSAL_NPU_IMAGE` | 上一步得到的 core 镜像完整 `sha256:…` ID，也可用本机已加载的 `仓库@sha256:…`。 |
| `COLOSSAL_NPU_GDN_IMAGE` | 通过 GDN 验证的完整镜像 ID 或摘要，用于手动选择 `gdn` 的任务。 |
| `COLOSSAL_NPU_DEVICES` | 分给 CI 的物理卡号，以逗号分隔。一张卡即可跑默认冒烟。 |
| `COLOSSAL_NPU_LOCK` | 这组卡共用的锁文件绝对路径，父目录须对 runner 可写。手动容器任务也使用同一把锁。 |

此工作流只接受私有仓库手动触发。工作流进入默认分支并有可接单的 runner 后，可在 Actions 的 **CI / Ascend 910B** 选择自己的分支、`core` 或 `gdn`，按需填写一个 pytest 节点。Actions 保存运行日志和 JUnit XML。首次配置 runner 时，导出 `COLOSSAL_NPU_IMAGE`、`COLOSSAL_NPU_DEVICES`、`COLOSSAL_NPU_LOCK`，可用同一入口验证 core 流程。

```bash
bash .github/scripts/ci/run_npu_container.sh ../results/npu-first-run
```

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
        -> verify the preloaded dependency image by immutable image ID
        -> run_gpu_batch.py (host GPU lock + idle-device checks)
            -> container_batch.py (one disposable container per batch)
                -> run_container_batch.sh (install this source SHA)
                    -> run_colossalai_batch.sh (existing test membership)
```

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
