# Colossal-AI Official GPU Release Docker Image

`docker/Dockerfile` builds the official NVIDIA CUDA release image (`hpcaitech/colossalai:<version>`) on top of the CI-validated **PyTorch 2.13 + CUDA 13.0 + Transformers 5.17 + Diffusers 0.40** dependency profile (`docker/torch213/requirements*.lock`), with precompiled AOT CUDA extensions and portable x86-64 `cpu_adam`.

## Pull from DockerHub

```bash
docker pull hpcaitech/colossalai:0.6.0
docker run -ti --gpus all --rm --ipc=host hpcaitech/colossalai:0.6.0 bash
```

## Build Locally

Build from the **repository root**. No GPU is required on the build host — CUDA extensions cross-compile automatically for Ampere / Ada / Hopper / Blackwell (`sm_75` through `sm_120`).

```bash
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile -t colossalai:0.6.0 .
```

### Useful Build Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `CUDA_IMAGE` | `nvidia/cuda:13.0.3-cudnn-devel-ubuntu22.04` | Base NVIDIA CUDA devel image. |
| `PIP_INDEX_URL` | `https://pypi.org/simple` | PyPI mirror for Python dependencies (e.g., `https://repo.huaweicloud.com/repository/pypi/simple`). |
| `TORCH_INDEX_URL` | `https://download.pytorch.org/whl/cu130` | PyTorch CUDA 13.0 wheel index. |
| `BUILD_EXT` | `1` | Precompile AOT CUDA & CPU extensions (`0` skips AOT build and falls back to runtime JIT). |
| `TORCH_CUDA_ARCH_LIST` | `""` (auto) | Target GPU architectures (e.g., `9.0` for Hopper-only fast local builds). |
| `MAX_JOBS` | `4` | Parallel compilation jobs for Ninja / nvcc. |

Example (faster Hopper-only local build with a regional PyPI mirror):

```bash
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile \
  --build-arg PIP_INDEX_URL=https://repo.huaweicloud.com/repository/pypi/simple \
  --build-arg TORCH_CUDA_ARCH_LIST="9.0" \
  -t colossalai:0.6.0-hopper .
```

## Other Docker Recipes

- **GPU CI dependency base image** (no preinstalled `colossalai`): [`docker/torch213/README.md`](torch213/README.md)
- **Ascend 910B NPU & Cosmos3 World Model image**: [`docker/torch213-npu/README.md`](torch213-npu/README.md)
