# Build from the repository root on a Linux ARM64 builder.
ARG NPU_IMAGE=ascendai/torch-npu:2.13.0rc1-cann9.1.0-910b-openeuler24.03-py3.12
FROM ${NPU_IMAGE}

ARG NPU_IMAGE
ARG SOURCE_COMMIT=unknown
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG NPU_PROFILE=core
LABEL org.opencontainers.image.title="ColossalAI Ascend 910B CI dependencies" \
    org.opencontainers.image.base.name="${NPU_IMAGE}" \
    org.opencontainers.image.revision="${SOURCE_COMMIT}"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
COPY docker/torch213/requirements.lock /opt/torch213/requirements.lock
COPY docker/torch213-npu/Dockerfile docker/torch213-npu/Dockerfile.dockerignore \
    docker/torch213-npu/install.py docker/torch213-npu/requirements-*.lock /opt/colossalai-ci/
# A cached FLA wheel is a build input and is never copied into an image layer.
RUN --mount=type=bind,source=docker/torch213-npu/wheelhouse,target=/wheelhouse,readonly \
    python3.12 /opt/colossalai-ci/install.py --index-url "${PIP_INDEX_URL}" \
        --profile "${NPU_PROFILE}" --fla-wheelhouse /wheelhouse \
    && cd /opt/colossalai-ci \
    && sha256sum Dockerfile Dockerfile.dockerignore install.py requirements-*.lock \
        ../torch213/requirements.lock > npu-inputs.sha256

# Inherit the base entrypoint that sets up CANN, Ascend NPU IR and ATB.
WORKDIR /workspace
CMD ["/bin/bash"]
