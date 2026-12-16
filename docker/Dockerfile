# Build from the repository root. No GPU is required on the build host.
# Example:
#   DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile -t hpcaitech/colossalai:0.6.0 .
ARG CUDA_IMAGE=nvidia/cuda:13.0.3-cudnn-devel-ubuntu22.04
FROM ${CUDA_IMAGE}

ARG SOURCE_COMMIT=unknown
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130
ARG BUILD_EXT=1
ARG TORCH_CUDA_ARCH_LIST=""
ARG COLOSSAL_CPU_ARCH=x86-64
ARG MAX_JOBS=4
ARG DEBIAN_FRONTEND=noninteractive

LABEL org.opencontainers.image.title="Colossal-AI GPU Release Image (PyTorch 2.13 / CUDA 13.0)" \
      org.opencontainers.image.source="https://github.com/hpcaitech/ColossalAI" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.base.name="${CUDA_IMAGE}" \
      org.opencontainers.image.revision="${SOURCE_COMMIT}"

# System dependencies: Python 3.10, build toolchain, OpenSSH client, AIO and RDMA/InfiniBand libs.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3.10-venv \
    build-essential cmake ninja-build git curl ca-certificates openssh-client \
    libaio-dev infiniband-diags perftest ibverbs-providers \
    libibumad3 libibverbs1 libibverbs-dev libnl-3-200 libnl-route-3-200 librdmacm1 rdma-core \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN python3.10 -m venv /opt/venv
ENV PATH=/opt/venv/bin:/usr/local/cuda/bin:${PATH} \
    CUDA_HOME=/usr/local/cuda \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=180

# Install the CI-validated PyTorch 2.13 (CUDA 13.0) & Transformers 5.17 / Diffusers 0.40 stack.
COPY docker/torch213/requirements-torch.lock docker/torch213/requirements.lock /tmp/requirements/
RUN python -m pip install --no-cache-dir --no-deps \
      --index-url "${TORCH_INDEX_URL}" \
      --require-hashes -r /tmp/requirements/requirements-torch.lock \
    && python -m pip install --no-cache-dir --no-deps \
      --index-url "${PIP_INDEX_URL}" \
      -r /tmp/requirements/requirements.lock \
    && rm -rf /tmp/requirements \
    && python -m pip check

# Build and install Colossal-AI with precompiled AOT CUDA & portable x86-64 CPU extensions.
COPY setup.py version.txt README.md MANIFEST.in LICENSE THIRD_PARTY_NOTICES.md /tmp/colossalai-src/
COPY requirements /tmp/colossalai-src/requirements
COPY colossalai /tmp/colossalai-src/colossalai
COPY extensions /tmp/colossalai-src/extensions
RUN NVIDIA_VISIBLE_DEVICES=void CUDA_VISIBLE_DEVICES="" \
    FORCE_CUDA=1 \
    BUILD_EXT="${BUILD_EXT}" \
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
    COLOSSAL_CPU_ARCH="${COLOSSAL_CPU_ARCH}" \
    MAX_JOBS="${MAX_JOBS}" \
    python -m pip install --no-cache-dir --no-deps --no-build-isolation /tmp/colossalai-src \
    && rm -rf /tmp/colossalai-src

# Verify package metadata, runtime imports, and compiled CUDA extension architectures without a GPU.
COPY docker/verify_release_image.py /tmp/verify_release_image.py
RUN NVIDIA_VISIBLE_DEVICES=void CUDA_VISIBLE_DEVICES="" \
    BUILD_EXT="${BUILD_EXT}" \
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
    python /tmp/verify_release_image.py \
    && rm -f /tmp/verify_release_image.py \
    && python -m pip check

WORKDIR /workspace
CMD ["/bin/bash"]
