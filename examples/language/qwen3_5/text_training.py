"""Shared setup for text-only training of the two dense Qwen checkpoints."""

import subprocess
from pathlib import Path

from colossalai.shardformer import ShardConfig, ShardFormer
from colossalai.shardformer.layer import FusedGatedDeltaNet


def repository_state():
    root = Path(__file__).resolve().parents[3]

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True, stderr=subprocess.PIPE).strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "tracked_diff": git("status", "--porcelain", "-uno")}
    except (OSError, subprocess.CalledProcessError):
        # A source archive may have no Git metadata.
        return {"commit": None, "tracked_diff": None}


def prepare_model(model, *, expected_layers, reference=False):
    if reference:
        # Reuse the numerical reference so installing FLA cannot change the HF baseline.
        from tests.kit.model_zoo.transformers.qwen3_5_fused import prepare_text
        from tests.kit.model_zoo.transformers.qwen3_5_reference import native_reference

        model = native_reference(prepare_text(model))
    else:
        config = ShardConfig(enable_tensor_parallelism=False, extra_kwargs={"fused_gdn": True})
        model, _ = ShardFormer(config).optimize(model)

    linear_layers = model.config.text_config.layer_types.count("linear_attention")
    n_fused = sum(isinstance(module, FusedGatedDeltaNet) for module in model.modules())
    if linear_layers != expected_layers or n_fused != (0 if reference else expected_layers):
        raise RuntimeError(f"Unexpected GDN replacement count: {n_fused}/{linear_layers} for {expected_layers} layers")
    if not all(param.requires_grad for param in model.model.language_model.parameters()):
        raise RuntimeError("Text backbone parameters must all be trainable")
    if any(param.requires_grad for param in model.model.visual.parameters()):
        raise RuntimeError("Vision tower must be frozen")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model, n_fused
