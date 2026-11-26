# Build from the repository root on a Linux ARM64 builder.
ARG NPU_IMAGE=ascendai/torch-npu:2.13.0rc1-cann9.1.0-910b-openeuler24.03-py3.12
FROM ${NPU_IMAGE} AS dependencies
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG NPU_PROFILE=core
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
COPY docker/torch213/requirements.lock /opt/torch213/requirements.lock
COPY docker/torch213-npu/Dockerfile docker/torch213-npu/Dockerfile.dockerignore \
    docker/torch213-npu/install.py docker/torch213-npu/train-env.sh docker/torch213-npu/requirements-*.lock /opt/colossalai-ci/
COPY docker/torch213-npu/wheelhouse/ /wheelhouse/
# The base image sets umask 0027, so anything a RUN step writes is unreadable outside root's
# group. CI runs the container as an unprivileged --user, and the first thing it does is read
# npu-inputs.sha256, so every RUN here resets the mask and the install is opened up afterwards.
# Keep a record of the vendor tool environment before installing any CI packages.
RUN umask 0022 \
    && status=0; python3.12 -m pip check > /opt/colossalai-ci/base-pip-check.txt 2>&1 || status=$?; \
    cat /opt/colossalai-ci/base-pip-check.txt && echo "$status" > /opt/colossalai-ci/base-pip-check.exit && test "$status" -le 1
RUN umask 0022 \
    && . /opt/colossalai-ci/train-env.sh \
    && python3.12 -m venv --without-pip --system-site-packages "$VIRTUAL_ENV" \
    && "$VIRTUAL_ENV/bin/python" /opt/colossalai-ci/install.py --index-url "${PIP_INDEX_URL}" \
        --profile "${NPU_PROFILE}" --fla-wheelhouse /wheelhouse \
    && cd /opt/colossalai-ci \
    && sha256sum Dockerfile Dockerfile.dockerignore install.py train-env.sh requirements-*.lock \
        ../torch213/requirements.lock > npu-inputs.sha256 \
    && chmod -R a+rX /opt/colossalai-ci /opt/torch213

# Inherit the base entrypoint that sets up CANN, Ascend NPU IR and ATB.
FROM ${NPU_IMAGE}
ARG NPU_IMAGE
ARG SOURCE_COMMIT=unknown
LABEL org.opencontainers.image.title="ColossalAI Ascend 910B CI dependencies" \
    org.opencontainers.image.base.name="${NPU_IMAGE}" \
    org.opencontainers.image.revision="${SOURCE_COMMIT}"
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
COPY --from=dependencies /opt/colossalai-ci/ /opt/colossalai-ci/
COPY --from=dependencies /opt/torch213/requirements.lock /opt/torch213/requirements.lock
WORKDIR /workspace
CMD ["/bin/bash"]
