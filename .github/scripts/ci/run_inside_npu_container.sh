#!/usr/bin/env bash
# The dependency image ENTRYPOINT initializes CANN, IR and ATB before this runs.
set -euo pipefail
devices=$1
shift
(cd /ci-source/docker/torch213-npu && sha256sum -c /opt/colossalai-ci/npu-inputs.sha256)
cat /opt/colossalai-ci/npu-profile
cp /opt/colossalai-ci/pip-check.txt /ci-results/pip-check.txt
if [[ "$(cat /opt/colossalai-ci/npu-profile)" != "${COLOSSAL_NPU_PROFILE:?}" ]]; then
    echo "Dependency image does not match requested $COLOSSAL_NPU_PROFILE profile" >&2
    exit 1
fi
mkdir -p "$HOME" /tmp/ci-repo
tar -C /ci-source --exclude=./.git -cf - . | tar -C /tmp/ci-repo --no-same-owner -xf -
cd /tmp/ci-repo
python3.12 -m venv --without-pip --system-site-packages /tmp/ci-venv
ci_python=/tmp/ci-venv/bin/python
export PATH="/tmp/ci-venv/bin:$PATH"
BUILD_EXT=0 "$ci_python" -m pip install --no-deps --no-build-isolation -e .
"$ci_python" -m tests.kit.run_npu_ci --devices "$devices" --output /ci-results/smoke --smoke --profile "$COLOSSAL_NPU_PROFILE"
if [[ "${1:-}" == --qwen-l1 ]]; then
    shift
    "$ci_python" -m tests.kit.run_qwen_l1 --output-dir /ci-results/l1 "$@"
elif (( $# )); then
    "$ci_python" -m tests.kit.run_npu_ci --devices "$devices" --output /ci-results/selected -- "$@"
fi
