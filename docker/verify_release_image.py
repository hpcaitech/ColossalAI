#!/usr/bin/env python3
"""Verify the built Colossal-AI GPU release image without requiring a GPU."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

EXPECTED_CUDA_MODULES = {
    "layernorm_cuda",
    "moe_cuda",
    "fused_optim_cuda",
    "inference_ops_cuda",
    "scaled_masked_softmax_cuda",
    "scaled_upper_triangle_masked_softmax_cuda",
}


def main() -> None:
    import diffusers
    import peft
    import torch
    import transformers

    import colossalai

    assert torch.version.cuda == "13.0", f"Unexpected torch CUDA version: {torch.version.cuda}"

    pkg_dir = Path(colossalai.__file__).resolve().parent
    ext_dir = pkg_dir / "_C"
    modules = {p.name.split(".")[0]: p for p in ext_dir.glob("*.so")} if ext_dir.exists() else {}
    print(
        f"colossalai={colossalai.__version__} torch={torch.__version__} "
        f"transformers={transformers.__version__} diffusers={diffusers.__version__} "
        f"peft={peft.__version__} extensions={sorted(modules)}"
    )

    if os.environ.get("BUILD_EXT", "1") == "1":
        expected = EXPECTED_CUDA_MODULES | {"cpu_adam_x86"}
        assert set(modules) == expected, f"Expected extensions {sorted(expected)}, got {sorted(modules)}"
        custom_arches = bool(os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip())
        for name in sorted(EXPECTED_CUDA_MODULES):
            output = subprocess.check_output(["cuobjdump", "--list-elf", str(modules[name])], text=True)
            arches = set(re.findall(r"\bsm_\d+[af]?\b", output))
            assert arches, f"No compiled GPU architectures found in {name}"
            if not custom_arches:
                assert {"sm_80", "sm_90"} <= arches, f"{name} missing sm_80/sm_90: {sorted(arches)}"
            print(f"  {name}: {sorted(arches)}")


if __name__ == "__main__":
    main()
