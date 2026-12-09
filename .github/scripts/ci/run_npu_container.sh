#!/usr/bin/env bash
# Run one CI invocation on the operator's reserved physical NPUs.
set -euo pipefail
results=${1:?Usage: bash run_npu_container.sh RESULT_DIR [PYTEST_NODE_ID ...]}
shift
: "${COLOSSAL_NPU_IMAGE:?Set the immutable local dependency image ID or digest}"
: "${COLOSSAL_NPU_DEVICES:?Set the reserved physical NPU indices, e.g. 4 or 4,5}"
: "${COLOSSAL_NPU_LOCK:?Set the common lock file for users of this CI device pool}"
profile=${COLOSSAL_NPU_PROFILE:-core}
case "$profile" in
    core|gdn) ;;
    *) echo "COLOSSAL_NPU_PROFILE must be core or gdn" >&2; exit 2 ;;
esac
if ! [[ "$COLOSSAL_NPU_IMAGE" =~ ^(sha256:|[a-zA-Z0-9][a-zA-Z0-9._:/-]*@sha256:)[0-9a-f]{64}$ ]]; then
    echo "COLOSSAL_NPU_IMAGE must be pinned to a full image ID or digest" >&2
    exit 2
fi
if ! [[ "$COLOSSAL_NPU_DEVICES" =~ ^(auto|(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*)$ ]]; then
    echo "Invalid comma-separated physical NPU indices: $COLOSSAL_NPU_DEVICES" >&2
    exit 2
fi
device_count=${COLOSSAL_NPU_DEVICE_COUNT:-1}
if ! [[ "$device_count" =~ ^[1-9][0-9]*$ ]]; then
    echo "COLOSSAL_NPU_DEVICE_COUNT must be a positive integer number of boards" >&2
    exit 2
fi
script_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
# Keep the daemon's seccomp profile unless an operator opts out, so only a host that needs it
# loosens the sandbox. BMS-JSMX-20260720-02 needs it: its runc cannot load a filter into the 5.10
# kernel ("unable to init seccomp: errno 524"), so every docker create there fails at exit 125
# until the profile is relaxed. The container keeps its other limits either way: a non-root user,
# no-new-privileges, no network, and a read-only source bind. Validated here, with the other
# inputs, so a bad value fails before this job queues for the device pool.
seccomp=()
if [[ -n "${COLOSSAL_NPU_SECCOMP:-}" ]]; then
    if [[ "$COLOSSAL_NPU_SECCOMP" != unconfined && ! -r "$COLOSSAL_NPU_SECCOMP" ]]; then
        echo "COLOSSAL_NPU_SECCOMP must be 'unconfined' or a readable profile path" >&2
        exit 2
    fi
    seccomp=(--security-opt "seccomp=$COLOSSAL_NPU_SECCOMP")
fi
# --init needs a docker-init binary beside the daemon. The openEuler 18.09 package on
# BMS-JSMX-20260720-02 ships none and none is available from its repositories, so docker create
# fails there with 'exec: "docker-init": executable file not found in $PATH'. Keep the default on,
# since reaping orphans is the right behaviour wherever the binary exists; a host without it sets
# COLOSSAL_NPU_INIT=0. The container's PID 1 is the bash entry script, which reaps the pytest
# processes it spawns itself, so this workload stays well behaved without it.
init=(--init)
case "${COLOSSAL_NPU_INIT:-1}" in
    1) ;;
    0) init=() ;;
    *) echo "COLOSSAL_NPU_INIT must be 0 or 1" >&2; exit 2 ;;
esac

# FLA reads its Unified Buffer size from tbe.common.platform, which is not installed in the
# image, so it silently falls back to a conservative 65536 bytes -- a third of what a 910B2
# actually has. The host knows its own SoC and can pass the real figure, but the environment
# here is a deliberate allowlist, so forward this one name explicitly rather than leaking the
# ambient environment into an otherwise hermetic container.
ub=()
if [[ -n "${ASCEND_UB_CAPACITY_BITS:-}" ]]; then
    if [[ ! "$ASCEND_UB_CAPACITY_BITS" =~ ^[1-9][0-9]*$ ]]; then
        echo "ASCEND_UB_CAPACITY_BITS must be a positive integer number of bits" >&2
        exit 2
    fi
    ub=(--env "ASCEND_UB_CAPACITY_BITS=$ASCEND_UB_CAPACITY_BITS")
fi

# The Ascend MoE suites are opt-in: each one skips itself unless its own switch is set, so naming
# one as a selector without the switch produces a silent skip rather than a run. Forward only the
# NPU switches -- the suites also accept a _CUDA pair, which names a device this container never
# exposes -- and validate here, with the other inputs, so a typo fails before the job queues for
# the device pool. COLOSSAL_MOE_DDP_WORLD_SIZE is derived below instead of taken from the caller.
moe=()
for switch in COLOSSAL_RUN_MOE_ZERO1_NPU COLOSSAL_RUN_MOE_ZERO2_NPU; do
    if [[ -n "${!switch:-}" ]]; then
        if [[ "${!switch}" != 1 ]]; then
            echo "$switch must be 1 or unset, got ${!switch}" >&2
            exit 2
        fi
        moe+=(--env "$switch=1")
    fi
done
if [[ -n "${COLOSSAL_MOE_DDP_DEVICE:-}" ]]; then
    if [[ "$COLOSSAL_MOE_DDP_DEVICE" != npu ]]; then
        echo "COLOSSAL_MOE_DDP_DEVICE must be npu or unset: this container exposes no other accelerator" >&2
        exit 2
    fi
    moe+=(--env "COLOSSAL_MOE_DDP_DEVICE=npu")
fi
if [[ -n "${COLOSSAL_MOE_DDP_WORLD_SIZE:-}" ]]; then
    echo "COLOSSAL_MOE_DDP_WORLD_SIZE follows the boards this run selects; unset it" >&2
    exit 2
fi
source_dir=$(cd -- "$(dirname -- "$0")/../../.." && pwd -P)
results=$(realpath -m -- "$results")
if [[ "$results" == / || "$results" == "$source_dir" || "$results" == "$source_dir/"* || "$source_dir" == "$results/"* ]]; then
    echo "Choose a dedicated results directory separate from the source checkout" >&2
    exit 2
fi
if [[ "$results$source_dir" == *','* || "$results$source_dir" == *$'\n'* ]]; then
    echo "Docker bind paths must not contain commas or newlines" >&2
    exit 2
fi
mkdir -p -- "$results"
# The nightly launcher holds this same lock from idle sampling through teardown.
if [[ -n "${COLOSSAL_NPU_POOL_FD:-}" ]]; then
    pool_fd=$COLOSSAL_NPU_POOL_FD
    if ! [[ "$pool_fd" =~ ^[0-9]+$ && /proc/self/fd/$pool_fd -ef "$COLOSSAL_NPU_LOCK" ]]; then
        echo "Inherited pool lock does not match COLOSSAL_NPU_LOCK" >&2; exit 2
    fi
else
    exec {pool_fd}>>"$COLOSSAL_NPU_LOCK"
fi
flock -w 120 "$pool_fd" || { echo "Timed out waiting for the NPU CI device pool" >&2; exit 1; }
# Choose the boards inside the lock rather than before it. This host is shared with other
# people's training jobs, so the whole risk lives in the gap between "that board looked free"
# and "this container has it". Deciding here keeps the gap to about a second instead of however
# long the job sat in a queue. The rule itself is the nightly run's, in tests/kit/npu_devices.py.
if [[ "$COLOSSAL_NPU_DEVICES" == auto ]]; then
    COLOSSAL_NPU_DEVICES=$(python3 -B "$script_dir/check_idle_npus.py" \
        --devices "$device_count" --pool "${COLOSSAL_NPU_POOL:-auto}" \
        --no-lock --print-devices) || exit $?
fi
IFS=, read -ra cards <<< "$COLOSSAL_NPU_DEVICES"
declare -A seen=()
devices=()
for card in "${cards[@]}"; do
    if [[ -n "${seen[$card]:-}" ]]; then echo "Duplicate NPU index $card" >&2; exit 2; fi
    seen[$card]=1
    devices+=(--device "/dev/davinci$card")
done
for node in davinci_manager devmm_svm hisi_hdc; do devices+=(--device "/dev/$node"); done

# The TorchDDP MoE suite asserts that the visible device count equals COLOSSAL_MOE_DDP_WORLD_SIZE,
# and the boards above were chosen inside the lock from whatever was idle. A caller-supplied world
# size would be a second source of truth that disagrees whenever a run gets a different number of
# boards, failing the suite on its configuration instead of on the code under test. The suite's own
# bound on the value stays the suite's to state, so it is not repeated here.
if [[ -n "${COLOSSAL_MOE_DDP_DEVICE:-}" ]]; then
    moe+=(--env "COLOSSAL_MOE_DDP_WORLD_SIZE=${#cards[@]}")
fi
image_id=$(docker image inspect --format '{{.Id}}' "$COLOSSAL_NPU_IMAGE")
[[ "$image_id" =~ ^sha256:[0-9a-f]{64}$ ]]
printf 'Image %s\nSmoke profile %s\nPhysical NPUs %s\n' "$image_id" "$profile" "$COLOSSAL_NPU_DEVICES"

# Keep the container ID outside all container mounts. Cleanup uses that exact ID.
control=$(mktemp -d -- "$(dirname -- "$results")/.npu-ci.XXXXXXXX")
cleanup() {
    if [[ -s "$control/cid" ]]; then
        docker rm -f "$(cat "$control/cid")" >/dev/null || return 1
    fi
    rm -f -- "$control/cid" "$control/passwd" "$control/group"
    rmdir -- "$control"
}
trap 'status=$?; trap - EXIT; cleanup || exit 1; exit "$status"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mounts=(--mount type=bind,src=/usr/local/Ascend/driver,dst=/usr/local/Ascend/driver,readonly)
for path in /usr/local/dcmi /usr/local/bin/npu-smi /etc/ascend_install.info /etc/hccn.conf; do
    if [[ -e "$path" ]]; then mounts+=(--mount "type=bind,src=$path,dst=$path,readonly"); fi
done

# Give the container an account for the uid it runs as. Ascend's trace layer resolves the caller
# through getpwuid during device init and treats a miss as fatal ("get uid and gid failed,
# uid=..."), after which HCCL cannot start: hcclGetRootInfo returns 19 and every collective dies
# with "ra init failed". The image has no entry for an arbitrary host uid, so a single-card smoke
# passed while every distributed suite failed. Copy the image's own passwd and group and append
# this user, rather than running the container as root, which would also fix it and give up the
# sandbox. The copies are read-only to the container and live with the other per-run scratch.
account=$control/passwd
group_file=$control/group
docker run --rm --entrypoint cat --network none "${seccomp[@]}" "$image_id" /etc/passwd > "$account"
docker run --rm --entrypoint cat --network none "${seccomp[@]}" "$image_id" /etc/group > "$group_file"
printf 'ci:x:%s:%s:CI:/tmp/ci-home:/bin/bash\n' "$(id -u)" "$(id -g)" >> "$account"
printf 'ci:x:%s:\n' "$(id -g)" >> "$group_file"
mounts+=(--mount "type=bind,src=$account,dst=/etc/passwd,readonly")
mounts+=(--mount "type=bind,src=$group_file,dst=/etc/group,readonly")

# No --pull flag: it reached the CLI in Docker 20.10, and the reserved 910B2 hosts run 18.09.
# The image_id gate above already pins this to a local image, which docker never resolves remotely.
docker create --cidfile "$control/cid" "${init[@]}" \
    --user "$(id -u):$(id -g)" --security-opt=no-new-privileges "${seccomp[@]}" \
    --network none --shm-size 8g --tmpfs /tmp:rw,exec,nosuid,nodev,mode=1777 \
    --env HOME=/tmp/ci-home --env PYTHONDONTWRITEBYTECODE=1 \
    --env "COLOSSAL_NPU_PROFILE=$profile" \
    --env HF_HUB_OFFLINE=1 --env HF_DATASETS_OFFLINE=1 \
    --env PIP_DISABLE_PIP_VERSION_CHECK=1 --env PIP_NO_INDEX=1 "${ub[@]}" "${moe[@]}" \
    "${devices[@]}" "${mounts[@]}" \
    --mount "type=bind,src=$source_dir,dst=/ci-source,readonly" \
    --mount "type=bind,src=$results,dst=/ci-results" \
    "$image_id" bash /ci-source/.github/scripts/ci/run_inside_npu_container.sh "${#cards[@]}" "$@"
cid=$(cat "$control/cid")
docker start --attach "$cid"
status=$(docker inspect --format '{{.State.Status}} {{.State.ExitCode}}' "$cid")
if [[ "$status" != 'exited 0' ]]; then
    echo "NPU CI container: $status" >&2
    if [[ "$status" =~ ^exited\ ([1-9][0-9]*)$ ]]; then exit "${BASH_REMATCH[1]}"; fi
    exit 1
fi
