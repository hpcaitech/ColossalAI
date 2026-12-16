#!/bin/bash
# Start six-node training from the workstation.
#
#   NODES="host0 host1 host2 host3 host4 host5" MASTER=<rank0-address> \
#     LOCAL=<local-dir> CKPT=<checkpoint-dir> DATA=<dataset-dir> \
#     CONTAINER=<container-name> bash run_6node_train.sh TAG
#
# The paths must be available inside the container on each node. Optional REPO_DIR
# defaults to $LOCAL/ColossalAI; STEP6 defaults to its six-node training script.
# VENV_BIN, BENCH, ACTION_CACHE (empty disables caching), HCCL_SOCKET_IFNAME,
# NPROC_PER_NODE, HSDP_SHARD_SIZE, ASCEND_RT_VISIBLE_DEVICES, RESUME, SAVE_EVERY, OMP_THREADS,
# RUN_NAME, MASTER_PORT, NUMA_PIN and TRAIN_ARGS can be configured as needed.
#
#   RESUME=<checkpoints dir>  restarts from a published generation: same weights, optimizer, step and sampler
#                       cursor. Point it at the *stopped* run's <run>/checkpoints (each node reads its own copy;
#                       format 3 publishes per node). Use a new TAG so the stopped run keeps its charts, or the
#                       same TAG to continue in place -- and note the out directory is then not wiped.
#
#   NUMA_PIN=1 ...      pins each rank's process tree to the socket its NPU sits on (numa_affinity.py). The map is
#                       derived per node from npu-smi + sysfs; the trainer logs one "[numa]" line per node.
#
# Rank 0 must be the first node in NODES (it is the torchrun master). Every node needs the repo and configured
# data paths available, and the configured container idle.
set -uo pipefail

TAG=${1:-}
NODES=${NODES:-}
MASTER=${MASTER:-}
LOCAL=${LOCAL:-}
CKPT=${CKPT:-}
DATA=${DATA:-}
CONTAINER=${CONTAINER:-}

if [ -z "$TAG" ] || [ -z "$NODES" ] || [ -z "$MASTER" ] || [ -z "$LOCAL" ] ||
   [ -z "$CKPT" ] || [ -z "$DATA" ] || [ -z "$CONTAINER" ]; then
  echo "usage: NODES=\"host0 host1 host2 host3 host4 host5\" MASTER=<rank0-address> LOCAL=<local-dir> CKPT=<checkpoint-dir> DATA=<dataset-dir> CONTAINER=<container-name> bash $0 TAG" >&2
  exit 2
fi
read -r -a NODE_LIST <<<"$NODES"
if [ "${#NODE_LIST[@]}" -eq 0 ]; then
  echo "usage: NODES=\"host0 host1 host2 host3 host4 host5\" MASTER=<rank0-address> LOCAL=<local-dir> CKPT=<checkpoint-dir> DATA=<dataset-dir> CONTAINER=<container-name> bash $0 TAG" >&2
  exit 2
fi
BENCH=${BENCH:-$LOCAL/bench_online}
REPO_DIR=${REPO_DIR:-$LOCAL/ColossalAI}
OUT=$BENCH/runs/$TAG
STEP6=${STEP6:-$REPO_DIR/examples/worldmodel/cosmos3/scripts/bench_online_step_6node.sh}
PORT=${MASTER_PORT:-30400}

# Refuse to start on a node that is already training, and report per-node counts.
busy=$(for node in "${NODE_LIST[@]}"; do
  ssh -o ConnectTimeout=15 "$node" "docker exec $CONTAINER bash -lc 'ps -eo args | grep \"[t]rain_sft.py\" | grep -vc cosmos3_monitor'" 2>/dev/null
done | paste -sd, -)
if echo "$busy" | grep -qvE '^(0,)*0$'; then
  echo "refusing to start: per-node train_sft.py counts are [$busy] over ${NODE_LIST[*]}" >&2
  exit 3
fi

for node in "${NODE_LIST[@]}"; do
  if [ -n "${RESUME:-}" ]; then
    # Never wipe a directory a resume may be reading from; only make sure the logs exist.
    ssh -o ConnectTimeout=15 "$node" "mkdir -p $BENCH/logs" 2>/dev/null || true
  else
    ssh -o ConnectTimeout=15 "$node" "mkdir -p $BENCH/logs; docker exec $CONTAINER bash -lc 'rm -rf $OUT' 2>/dev/null || true"
  fi
done

echo "=== $TAG over ${#NODE_LIST[@]} nodes x ${NPROC_PER_NODE:-8} cards, master $MASTER, numa_pin=${NUMA_PIN:-0}, resume=${RESUME:-none}, $(date -u +%H:%M:%S)"
# Pass the node count and required paths into every container. Quote each value
# for the remote shell, including an explicitly empty ACTION_CACHE.
DOCKER_ENV=""
add_docker_env() {
  local pair
  printf -v pair '%q' "$1=$2"
  DOCKER_ENV="$DOCKER_ENV -e $pair"
}
add_docker_env MASTER_PORT "$PORT"
add_docker_env NUMA_PIN "${NUMA_PIN:-0}"
add_docker_env NNODES "${#NODE_LIST[@]}"
add_docker_env LOCAL "$LOCAL"
add_docker_env BENCH "$BENCH"
add_docker_env CKPT "$CKPT"
add_docker_env DATA "$DATA"
add_docker_env REPO_DIR "$REPO_DIR"
for var in VENV_BIN HCCL_SOCKET_IFNAME NPROC_PER_NODE HSDP_SHARD_SIZE ASCEND_RT_VISIBLE_DEVICES ACTION_CACHE RESUME SAVE_EVERY OMP_THREADS RUN_NAME; do
  if [ "${!var+x}" = x ]; then
    add_docker_env "$var" "${!var}"
  fi
done
rank=0
for node in "${NODE_LIST[@]}"; do
  # Match the redirect target to the path train_sft.py records as --log-path (TAG.n<rank>.log).
  ssh -o ConnectTimeout=15 "$node" "setsid nohup docker exec $DOCKER_ENV $CONTAINER bash $STEP6 \
      $TAG $rank $MASTER ${TRAIN_ARGS:-} > $BENCH/logs/$TAG.n$rank.log 2>&1 < /dev/null & echo $node-started"
  rank=$((rank + 1))
  sleep 12
done

cat <<EOF

started. first step includes cold data fill and kernel compiles (~5-10 min).

  watch:   ssh ${NODE_LIST[0]} 'docker exec $CONTAINER tail -f $BENCH/logs/$TAG.n0.log' | grep -E '^\\[step|TRAIN6'
  stop:    for n in ${NODE_LIST[*]}; do ssh \$n "docker exec $CONTAINER pkill -f train_sft.py"; done
EOF
