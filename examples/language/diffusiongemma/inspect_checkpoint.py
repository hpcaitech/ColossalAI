"""Inspect a local DiffusionGemma checkpoint without loading weights or GPUs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import transformers
from transformers import DiffusionGemmaConfig, DiffusionGemmaForBlockDiffusion

from .training import freeze_non_text, parameter_aliases


def inspect_checkpoint(snapshot: Path):
    if torch.cuda.device_count() != 0:
        raise RuntimeError("Run this CPU preparation probe with no visible GPUs")
    config_path = snapshot / "config.json"
    config = DiffusionGemmaConfig.from_pretrained(snapshot, local_files_only=True)
    with torch.device("meta"):
        model = DiffusionGemmaForBlockDiffusion(config)
    freeze_non_text(model)
    assert all(p.device.type == "meta" for p in model.parameters())
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    missing = [name for name in shards if not (snapshot / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing local checkpoint shards: {missing}")
    text = config.text_config
    return dict(
        scope="config/meta-parameter counting and shard stat; no weight loading or training",
        snapshot=str(snapshot.resolve()),
        revision=snapshot.name,
        config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu_count=0,
        unique_parameters=total,
        trainable_text_parameters=trainable,
        frozen_non_text_parameters=total - trainable,
        alias_groups=parameter_aliases(model),
        num_layers=text.num_hidden_layers,
        num_experts=text.num_experts,
        top_k_experts=text.top_k_experts,
        canvas_length=config.canvas_length,
        shard_count=len(shards),
        shard_bytes=sum((snapshot / name).stat().st_size for name in shards),
        full_weight_hash_checked=False,
        static_16_bytes_per_trainable_param_gib=trainable * 16 / 2**30,
        eight_way_static_gib_per_gpu=trainable * 16 / 8 / 2**30,
        budget_excludes=[
            "frozen non-text parameter storage",
            "buffers",
            "activation",
            "logits",
            "all-gather",
            "chunk padding",
            "loading/optimizer temporaries",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = inspect_checkpoint(args.snapshot)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "alias_groups"}, indent=2))


if __name__ == "__main__":
    main()
