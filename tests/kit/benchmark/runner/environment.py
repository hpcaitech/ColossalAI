"""What a run records about the machine: software versions, the device, its clock and power limits, the allocator's
settings, and how much of the device was already in use when the run started."""

import os
import platform
import subprocess
from typing import Any, Dict, Optional

import torch

import colossalai
from colossalai.accelerator import get_accelerator
from tests.kit.numerics.trace import environment_meta


def device_used() -> Optional[int]:
    """Bytes of the current device in use, by any process; None on the CPU."""
    accelerator = get_accelerator()
    if accelerator.name == "cpu":
        return None
    free, total = getattr(torch, accelerator.name).mem_get_info()
    return total - free


def environment() -> Dict[str, Any]:
    accelerator = get_accelerator()
    env = environment_meta()
    env.update(colossalai=getattr(colossalai, "__version__", "unknown"), accelerator=accelerator.name)
    if accelerator.name == "cpu":
        env["cpu"] = platform.processor() or platform.machine()
        return env
    env["device_name"] = accelerator.get_device_name(0)
    env["device_count"] = accelerator.device_count()
    # the allocator's settings (e.g. expandable_segments) change how much fits
    env["alloc_conf"] = os.environ.get(
        "PYTORCH_CUDA_ALLOC_CONF" if accelerator.name == "cuda" else "PYTORCH_NPU_ALLOC_CONF", ""
    )
    if accelerator.name == "cuda":
        env["cuda"] = torch.version.cuda
        env.update(_nvidia_smi())
    elif accelerator.name == "npu":
        import torch_npu

        env["torch_npu"] = torch_npu.__version__
        env.update(_npu_smi(_physical_board(getattr(torch, accelerator.name).current_device())))
    return env


def _nvidia_smi() -> Dict[str, str]:
    # the clock and power limits bound the achievable throughput; a lowered limit explains a slow run
    query = {"driver_version": "driver", "clocks.max.sm": "max_sm_clock", "power.limit": "power_limit"}
    try:
        # by UUID: the process's device 0 is any physical GPU under CUDA_VISIBLE_DEVICES, nvidia-smi counts physical ones
        uuid = f"GPU-{torch.cuda.get_device_properties(torch.cuda.current_device()).uuid}"
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(query)}", "--format=csv,noheader", f"--id={uuid}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return {}
    return dict(zip(query.values(), (value.strip() for value in out.split(","))))


# What npu-smi calls these, against what this records them as. Only fields that do not move: environment() runs
# after the timed steps, with the board already back at idle, so npu-smi's current clock and drawn power would be
# idle readings. A 910B2 is capped at 400 W and clocks down from 1800 MHz under load -- the very thing those two
# fields look like they document -- and an idle 800 MHz logged beside a throughput number invites exactly the
# wrong reading, so they are left out rather than recorded at a moment that cannot show it. The nominal clock is
# the honest analogue of nvidia-smi's clocks.max.sm; what the board gave up against it is already carried by the
# measured peak in metrics/compute.py. The core count is not decoration either: a 910B2 and a 910B3 share that
# 1800 MHz nominal clock and differ in cube cores (24 against 20), so it is the evidence for which peak applies.
NPU_SMI_FIELDS = {
    "Software Version": "driver",
    "Aicore Freq(MHZ)": "max_sm_clock",
    "Aicore Count": "aicore_count",
}


def _physical_board(index: int) -> int:
    """The board npu-smi numbers, for this process's device ``index``.

    ACL resolves both the process's visibility and a container's restricted device mapping. The environment fallback
    supports older ACL versions; a short visibility list falls back to the index as before."""
    try:
        import acl

        logical, status = acl.rt.get_logic_dev_id_by_user_dev_id(index)
        if status == 0:
            physical, status = acl.rt.get_phy_dev_id_by_logic_dev_id(logical)
            if status == 0:
                return int(physical)
    except (ImportError, AttributeError):
        pass
    boards = [part.strip() for part in os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",") if part.strip()]
    if index < len(boards) and boards[index].isdigit():
        return int(boards[index])
    return index


def parse_npu_smi(text: str) -> Dict[str, str]:
    """The ``name : value`` lines npu-smi prints, keeping NPU_SMI_FIELDS.

    First occurrence wins: ``-t common`` prints a block per chip, the accelerator first and the board's management
    controller after it, and the two share field names."""
    found: Dict[str, str] = {}
    for line in text.splitlines():
        name, separator, value = line.partition(":")
        recorded = NPU_SMI_FIELDS.get(name.strip())
        if separator and recorded and recorded not in found:
            found[recorded] = value.strip()
    return found


def _npu_smi(board: int) -> Dict[str, str]:
    # Two queries because the software version sits on the board and the clocks on the chip. Each is allowed to
    # fail on its own: a machine without npu-smi, or a board this process cannot address, loses these fields but
    # still gets a report rather than an exception.
    found: Dict[str, str] = {}
    for query in ("board", "common"):
        try:
            out = subprocess.run(
                ["npu-smi", "info", "-t", query, "-i", str(board)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            continue
        found.update({name: value for name, value in parse_npu_smi(out).items() if name not in found})
    return found
