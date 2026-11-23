# Ascend 910B CI dependency image

The core image extends the CANN 9.1.0, Torch 2.13 and Python 3.12 Ascend base.
It retains the base entrypoint and the base Torch, TorchNPU and any installed
TorchVision and TorchAudio packages. If TorchVision is absent, the installer
uses the ARM64 CPU wheel for Torch 2.13.0 to satisfy timm. ColossalAI is installed
from the CI checkout when the container starts.

The shared dependency locks use the checked-in GPU profile's versions, including
Transformers 5.17.0, PEFT 0.21.2 and Diffusers 0.35.2. Their hashes identify ARM64
CPython 3.12 wheels or universal wheels. Contexttimer and coverage retain the GPU
versions and build from hashed source archives using locked build tools.
Bitsandbytes and GaLore remain because ColossalAI imports both. The installed
bitsandbytes wheel supports ARM64 CPU and the image qualifies no Ascend
bitsandbytes kernels. [Bitsandbytes platform support](https://huggingface.co/docs/bitsandbytes/installation)

The tracked GPU lock and the project's FLA pins provide the version inputs here.
The complete GPU CI image inventory is available from its running environment.
Every install uses `--no-deps` and hash verification. The build checks exact
versions and preserves the base Torch distributions. The core build requires
a clean `pip check`. The image records the resulting package versions in
`/opt/colossalai-ci/installed-packages.txt` and the raw dependency check in
`/opt/colossalai-ci/pip-check.txt`.

## Build and verify

From the repository root, check the locks without installing any packages.

```bash
python3 -B docker/torch213-npu/install.py --check-lock
```

Use an approved ARM64 BuildKit host for the Docker build. The image digest below
identifies the cached Ascend base inspected for this profile.

```bash
docker build --platform linux/arm64 \
  --build-arg NPU_IMAGE=image-cloud.luchentech.com/ascendai/torch-npu@sha256:b0ebb6df588886dfd9cebd175d45681408fe03bd260bc0ee8c334f0fb578a004 \
  --build-arg SOURCE_COMMIT="$(git rev-parse HEAD)" \
  -f docker/torch213-npu/Dockerfile -t colossalai-ci:torch2.13-npu-candidate .
```

The image embeds the recipe, GPU version input and hashes at
`/opt/colossalai-ci/npu-inputs.sha256`. Compare that manifest from
`docker/torch213-npu` in the checkout with `sha256sum -c` before using a
preloaded image. Keep the base entrypoint for runtime so CANN and ATB are
initialized before invoking `python3.12`. The editable source install uses
`BUILD_EXT=0 python3.12 -m pip install --no-deps --no-build-isolation -e .`.

## GDN diagnostic profile

The core build omits FLA and Triton. The project pins
`flash-linear-attention==0.6.0`, `fla-core==0.6.0` and
`triton-ascend==3.6.0` for the FLA profile. Upstream FLA's `[npu]` extra
would install a different Torch/TorchNPU stack. [FLA install guide](https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/INSTALL.md)

Add `--build-arg NPU_PROFILE=gdn` to build a diagnostic image using the exact
official 3.6.0 Ascend artifact. The installer fetches the wheel from the vendor
mirror and verifies the official release hash. To reuse that same artifact from
local storage, place the wheel named in `requirements-triton.lock` in
`docker/torch213-npu/wheelhouse/`. The local wheel uses the same SHA-256 check.
[Triton-Ascend release and artifacts](https://github.com/triton-lang/triton-ascend/releases/tag/v3.6.0)

The official wheel bundles the `triton` module and native libraries. Its
metadata additionally requires the upstream `triton==3.6.0` distribution,
which would install files into the same namespace. The image uses the Ascend
wheel alone and preserves the shared versions below.

| Package | Triton-Ascend declaration | Shared version |
| --- | --- | --- |
| attrs | 24.2.0 | 26.1.0 |
| NumPy | 1.26.4 | 2.2.6 |
| decorator | 5.1.1 | 5.3.1 |
| psutil | 6.0.0 | 7.2.2 |
| pytest | 8.3.2 or later, below 9 | 7.4.4 |

The GDN build records the full `pip check` output and permits exactly these
five mismatches and the absence of upstream Triton for the locked vendor wheel.
Any other dependency error fails the build. The profile marker at
`/opt/colossalai-ci/npu-profile` contains `core` or `gdn`. The GDN result
requires Ascend backend and forward/backward checks on an allocated device and
GPU/NPU team agreement before promotion to CI.
