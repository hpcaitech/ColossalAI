"""Offline tiny Qwen3.5 dense entries for text-only L1/L2 (not full-size checkpoints)."""

import os
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec

import torch
import torch.nn.functional as F
import transformers

from tests.kit.numerics.spec import NumericsSpec, TokenLoss

from ..registry import ModelAttribute, model_zoo

__all__ = []


def _fused_entries_enabled():
    # Generic registry sweeps also run in processes without the CUDA precision
    # contract. A worker inherits its parent's environment, even before CUDA init.
    if torch.version.cuda is None or os.environ.get("TRITON_F32_DEFAULT") != "ieee" or find_spec("fla") is None:
        return False
    try:
        return all(version(name) == "0.6.0" for name in ("fla-core", "flash-linear-attention"))
    except PackageNotFoundError:
        return False


FUSED_ENTRIES_ENABLED = _fused_entries_enabled()


def text_config(value_heads=2, hidden_size=64, tie=True):
    return transformers.Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=value_heads,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        max_position_embeddings=256,
        use_cache=False,
        pad_token_id=0,
        tie_word_embeddings=tie,
        attn_implementation="eager",
        attention_dropout=0.0,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [6, 5, 5],
        },
    )


def prepare_text(model):
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    if hasattr(model.model, "visual"):
        model.model.visual.requires_grad_(False)
    return model


def fuse_gdn(model):
    from colossalai.shardformer import ShardConfig, ShardFormer
    from colossalai.shardformer.layer import FusedGatedDeltaNet

    config = ShardConfig(enable_tensor_parallelism=False, extra_kwargs={"fused_gdn": True})
    model, _ = ShardFormer(config).optimize(model)
    expected = getattr(model.config, "text_config", model.config).layer_types.count("linear_attention")
    actual = sum(isinstance(m, FusedGatedDeltaNet) for m in model.modules())
    if not expected or actual != expected:
        raise RuntimeError(f"Expected {expected} Gated DeltaNet replacements, found {actual}")
    return model


def build_model(value_heads=2, conditional=False, fused=False, hidden_size=64, tie=True):
    from .qwen3_5_reference import native_reference

    config = text_config(value_heads, hidden_size, tie)
    if conditional:
        config = transformers.Qwen3_5Config(
            text_config=config.to_dict(),
            vision_config={
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 2,
                "out_hidden_size": hidden_size,
                "num_position_embeddings": 16,
            },
            image_token_id=253,
            video_token_id=254,
            vision_start_token_id=252,
            vision_end_token_id=255,
            tie_word_embeddings=tie,
        )
        model = transformers.Qwen3_5ForConditionalGeneration(config)
    else:
        model = transformers.Qwen3_5ForCausalLM(config)
    model = prepare_text(native_reference(model))
    return fuse_gdn(model) if fused else model


def causal_labels(input_ids, attention_mask):
    """Ignore causal targets when either token in the prediction pair is padding."""
    labels = input_ids.masked_fill(attention_mask == 0, -100)
    # HF shifts labels left inside the causal loss. A left-padding boundary must
    # not train the last padding position to predict the first real token.
    labels[:, 1:].masked_fill_(attention_mask[:, :-1] == 0, -100)
    return labels


def data_gen():
    ids = torch.randint(1, 250, (2, 65))
    mask = torch.ones_like(ids)
    # Variable valid lengths exercise token weighting across micro-batches.
    left, right = torch.randint(1, 9, (2,)).tolist()
    mask[0, :left] = 0
    mask[1, -right:] = 0
    ids = ids.masked_fill(mask == 0, 0)
    labels = causal_labels(ids, mask)
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def outputs(output):
    return {"logits": output.logits, "loss": output.loss}


def loss_fn(output):
    return output["loss"]


def token_loss(output, batch):
    logits = output.logits[:, :-1].flatten(0, 1)
    return F.cross_entropy(logits.float(), batch["labels"][:, 1:].flatten(), ignore_index=-100, reduction="sum")


def token_count(batch):
    return (batch["labels"][:, 1:] != -100).sum()


def tied_embeddings(conditional):
    prefix = "model.language_model" if conditional else "model"
    return ((f"{prefix}.embed_tokens.weight", "lm_head.weight"),)


def _register_tiny(label, width, conditional, value_heads=2, tie=True):
    name = f"transformers_qwen3_5_{label}_tiny" + ("_conditional" if conditional else "")
    reference = partial(build_model, hidden_size=width, conditional=conditional, value_heads=value_heads, tie=tie)
    for fused in (False, True):
        if fused and not FUSED_ENTRIES_ENABLED:
            continue
        spec = NumericsSpec(
            reference_fn=reference if fused else None,
            blank_control_fn=reference if fused else None,
            prepare_fn=prepare_text,
            token_loss=TokenLoss(token_loss, token_count),
            tied_params=tied_embeddings(conditional) if tie else (),
            # Native FP16 also overflows at 65536. Use one scale for both runs, keeping the shared judge.
            fp16_loss_scale=1024.0,
        )
        model_zoo.register(
            name=name + ("_fused" if fused else ""),
            model_fn=partial(reference, fused=fused),
            data_gen_fn=data_gen,
            output_transform_fn=outputs,
            loss_fn=loss_fn,
            model_attribute=ModelAttribute(has_control_flow=True, numerics=spec),
        )


if hasattr(transformers, "Qwen3_5ForCausalLM"):
    from .qwen3_5_benchmark import QWEN3_5_9B_BENCHMARK

    # Keep the two historical widths, and exercise the 27B ratio of three value heads per key head.
    for _label, _width in (("0_8b", 64), ("2b", 128)):
        _register_tiny(_label, _width, conditional=False)
        _register_tiny(_label, _width, conditional=True)
    _register_tiny("27b", 128, conditional=True, value_heads=6, tie=False)

    model_zoo.register(
        name="transformers_qwen3_5_9b_text",
        model_fn=partial(build_model, conditional=True, value_heads=4, tie=False),
        data_gen_fn=data_gen,
        output_transform_fn=outputs,
        loss_fn=loss_fn,
        model_attribute=ModelAttribute(has_control_flow=True, benchmark=QWEN3_5_9B_BENCHMARK),
    )
