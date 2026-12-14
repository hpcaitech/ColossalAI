"""Compare a fresh HF reload with the pre-export validation prefix, in a separate process."""

import argparse
import json
from pathlib import Path

import torch
from transformers import Gemma4ForConditionalGeneration


@torch.no_grad()
def check(directory):
    probe = torch.load(directory / "probe.pt", map_location="cpu", weights_only=True)
    backend = json.loads((directory / "run.json").read_text())["args"]["backend"]
    model = Gemma4ForConditionalGeneration.from_pretrained(
        directory / "model", local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
    ).eval()
    # FSDP2 casts parameters for computation but retains FP32 buffers, including RoPE.
    if backend == "fsdp2":
        for param in model.parameters():
            param.data = param.data.bfloat16()
    elif backend == "zero2":
        model.bfloat16()
    else:
        raise ValueError(backend)
    model.cuda()
    actual = model(input_ids=probe["ids"].cuda(), use_cache=False).logits.float().cpu()
    expected = probe["logits"].float()
    if actual.shape != expected.shape or not (torch.isfinite(expected).all() and torch.isfinite(actual).all()):
        raise ValueError("Invalid logits")
    delta = (actual - expected).abs()
    report = dict(
        backend=backend,
        shape=list(actual.shape),
        max_abs=delta.max().item(),
        mean_abs=delta.mean().item(),
        mismatches=torch.count_nonzero(delta).item(),
        top1_changes=(actual.argmax(-1) != expected.argmax(-1)).sum().item(),
    )
    print(json.dumps(report))
    (directory / "reload.json").write_text(json.dumps(report))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
