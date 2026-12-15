#!/usr/bin/env bash
set -euo pipefail
cache_root=${DIFFUSIONGEMMA_CACHE_ROOT:-/tmp/diffusiongemma}
export TRITON_CACHE_DIR="$cache_root/triton-rank-${LOCAL_RANK:?}"
export TORCHINDUCTOR_CACHE_DIR="$cache_root/inductor-rank-${LOCAL_RANK}"
exec python -m examples.language.diffusiongemma.train_zero3 "$@"
