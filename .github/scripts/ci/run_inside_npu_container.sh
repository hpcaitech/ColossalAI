#!/usr/bin/env bash
# The dependency image ENTRYPOINT initializes CANN, IR and ATB before this runs.
set -euo pipefail
devices=$1
shift
(cd /ci-source/docker/torch213-npu && sha256sum -c /opt/colossalai-ci/npu-inputs.sha256)
cat /opt/colossalai-ci/npu-profile
cp /opt/colossalai-ci/base-pip-check.{txt,exit} /ci-results/
cp /opt/colossalai-ci/pip-check.txt /ci-results/pip-check.txt
if [[ "$(cat /opt/colossalai-ci/npu-profile)" != "${COLOSSAL_NPU_PROFILE:?}" ]]; then
    echo "Dependency image does not match requested $COLOSSAL_NPU_PROFILE profile" >&2
    exit 1
fi
mkdir -p "$HOME" /tmp/ci-repo
tar -C /ci-source --exclude=./.git -cf - . | tar -C /tmp/ci-repo --no-same-owner -xf -
cd /tmp/ci-repo
# Keep the image venv read-only. The per-run venv holds the editable checkout.
. /opt/colossalai-ci/train-env.sh
train_python="$VIRTUAL_ENV/bin/python"
"$train_python" -m venv --without-pip --system-site-packages /tmp/ci-venv
ci_python=/tmp/ci-venv/bin/python
ci_site=$("$ci_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
"$train_python" - <<'PY' > "$ci_site/ci-training.pth"
import sysconfig

for directory in dict.fromkeys(sysconfig.get_path(key) for key in ("purelib", "platlib")):
    print(f"import site; site.addsitedir({directory!r})")
PY
export VIRTUAL_ENV=/tmp/ci-venv
export PATH="/tmp/ci-venv/bin:$PATH"
BUILD_EXT=0 "$ci_python" -m pip install --no-deps --no-build-isolation -e .
"$ci_python" /opt/colossalai-ci/install.py --profile "$COLOSSAL_NPU_PROFILE" --check-runtime /ci-results/runtime-pip-check.txt
"$ci_python" -m tests.kit.run_npu_ci --devices "$devices" --output /ci-results/smoke --smoke --profile "$COLOSSAL_NPU_PROFILE"
if [[ "${1:-}" == --qwen-l1 ]]; then
    shift
    "$ci_python" -m tests.kit.run_qwen_l1 --output-dir /ci-results/l1 "$@"
elif (( $# )); then
    "$ci_python" -m tests.kit.run_npu_ci --devices "$devices" --output /ci-results/selected -- "$@"
fi
