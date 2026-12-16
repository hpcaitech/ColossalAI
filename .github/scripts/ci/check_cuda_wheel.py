#!/usr/bin/env python3
"""Verify AOT CUDA extension wheel contents and compiled GPU architectures."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

CUDA_MODULES = {
    "layernorm_cuda",
    "moe_cuda",
    "fused_optim_cuda",
    "inference_ops_cuda",
    "scaled_masked_softmax_cuda",
    "scaled_upper_triangle_masked_softmax_cuda",
}


def verify_wheel(wheel_dir: Path) -> None:
    wheels = list(wheel_dir.glob("*.whl"))
    assert len(wheels) == 1, wheels
    with zipfile.ZipFile(wheels[0]) as wheel, tempfile.TemporaryDirectory() as temp:
        modules = {
            Path(name).name.split(".")[0]: name
            for name in wheel.namelist()
            if name.startswith("colossalai/_C/") and name.endswith(".so")
        }
        assert set(modules) == CUDA_MODULES | {"cpu_adam_x86"}, modules
        for name in sorted(CUDA_MODULES):
            binary = Path(temp) / f"{name}.so"
            binary.write_bytes(wheel.read(modules[name]))
            output = subprocess.check_output(["cuobjdump", "--list-elf", str(binary)], text=True)
            arches = set(re.findall(r"\bsm_\d+[af]?\b", output))
            assert {"sm_80", "sm_90"} <= arches, f"{name}: {sorted(arches)}"
            print(f"{name}: {sorted(arches)}")


if __name__ == "__main__":
    target_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
    verify_wheel(target_dir)
