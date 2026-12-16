"""Capture one Qwen3 dense training step for the N1 baseline.

Run on each corresponding host with the same checkout and package versions, for example:

    python -m tests.kit.numerics.qwen3_dense_baseline truth results/truth.safetensors

The three roles are CPU FP64 (truth), CUDA BF16 (ref) and single-NPU ZeRO-2 BF16 (test).
The outputs include model logits and causal-LM loss, the numerics toolkit's backward
objective, parameter gradients and weights after the optimizer step.
"""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from colossalai.accelerator import get_accelerator, set_accelerator
from colossalai.booster.plugin import LowLevelZeroPlugin
from colossalai.testing import free_port

from .capture.recipes import FLOAT64, recipe_for
from .capture.training import prepare, run_boosted, run_reference
from .scenarios._distributed import worker_process_group
from .trace import repository_state

ENTRY = "transformers_tiny_qwen3_for_causal_lm"
DEVICES = {"truth": "cpu", "ref": "cuda", "test": "npu"}


def _fingerprint(tensors):
    """Identify the initial weights or batch independently of which host runs it."""
    digest = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}\n".encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def capture(role, seed):
    device = DEVICES[role]
    set_accelerator(device)
    if device != "cpu" and not get_accelerator().is_available():
        raise RuntimeError(f"{role} requires an available {device} device")

    def record(plugin=None):
        setup = prepare(ENTRY, steps=1, seed=seed)
        meta = dict(
            role=role,
            device=device,
            initial_weights_sha256=_fingerprint(setup.model.state_dict()),
            input_sha256=_fingerprint(setup.batches[0]),
            repository=repository_state(),
        )
        if role == "test":
            return run_boosted(setup, plugin, **meta)
        return run_reference(setup, FLOAT64 if role == "truth" else recipe_for(plugin), **meta)

    if role == "truth":
        return record()
    with worker_process_group(0, 1, free_port()):
        return record(LowLevelZeroPlugin(stage=2, precision="bf16"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=DEVICES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    trace = capture(args.role, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as file:
        pending = Path(file.name)
    try:
        trace.save(pending)
        pending.replace(args.output)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Saved {len(trace)} tensors to {args.output}")


if __name__ == "__main__":
    main()
