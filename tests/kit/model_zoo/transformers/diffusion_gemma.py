"""DiffusionGemma structural tiny: shared Gemma experts versus native HF eager."""

import torch

from colossalai.nn.diffusion_categorical import categorical_diffusion_loss, sample_categorical_tokens
from colossalai.shardformer.modeling.diffusion_gemma import (
    DiffusionGemmaTrainingModel,
    freeze_non_text,
    parameter_aliases,
    replace_diffusion_gemma_experts,
)
from tests.kit.numerics import NumericsSpec, Routers
from tests.test_diffusiongemma.reference import official_per_example_loss, tiny_diffusiongemma, training_batch

from ..registry import ModelAttribute, model_zoo

try:
    from transformers import DiffusionGemmaForBlockDiffusion
except ImportError:
    DiffusionGemmaForBlockDiffusion = None


def diffusiongemma_reference():
    backbone = tiny_diffusiongemma()
    freeze_non_text(backbone)
    return DiffusionGemmaTrainingModel(backbone, official_per_example_loss)


def diffusiongemma_candidate():
    backbone = tiny_diffusiongemma()
    freeze_non_text(backbone)
    return replace_diffusion_gemma_experts(DiffusionGemmaTrainingModel(backbone, categorical_diffusion_loss))


def diffusiongemma_data():
    batch = training_batch()
    # Unequal target lengths retain the official per-example objective.
    batch["canvas_mask"][1, 2:] = False
    sample = sample_categorical_tokens(batch["canvas_labels"], vocab_size=64, target_mask=batch["canvas_mask"])
    batch["noisy_canvas_ids"] = sample["noisy_input_ids"]
    batch["self_conditioning"] = torch.rand(2) < 0.5
    return batch


def diffusiongemma_output(output):
    # Padding logits have no training target. A random projection through those
    # rows trains the all-zero PAD embedding through repeated FP32 RMSNorms,
    # producing an overflowing gradient even for the native FP64 reference.
    # Compare every valid logit and both real loss components instead.
    return dict(
        logits=torch.where(output["canvas_valid_mask"][..., None], output["logits"], 0),
        encoder_logits=torch.where(output["encoder_valid_mask"][..., None], output["encoder_logits"], 0),
        decoder_loss=output["decoder_loss"],
        encoder_loss=output["encoder_loss"],
        loss=output["loss"],
    )


def diffusiongemma_loss(output):
    return output["loss"]


def diffusiongemma_training_output(output):
    # The DP tool applies a fixed scalar upstream gradient to this scalar.
    # Equal-size microbatches therefore test the actual per-example objective,
    # without mixing a logits projection into its gradient or using TokenLoss.
    return {"loss": output["loss"]}


def diffusiongemma_prepare(model):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def diffusiongemma_router(name, module):
    return name.endswith(".router")


if DiffusionGemmaForBlockDiffusion is not None:
    # Derive the complete native contract once, without perturbing caller RNG.
    # This includes every encoder/decoder tie and the tied embedding/LM head.
    with torch.random.fork_rng(devices=[]):
        _ties = parameter_aliases(diffusiongemma_reference())
    model_zoo.register(
        "transformers_diffusiongemma_for_block_diffusion",
        diffusiongemma_candidate,
        diffusiongemma_data,
        diffusiongemma_output,
        diffusiongemma_loss,
        ModelAttribute(
            has_control_flow=True,
            numerics=NumericsSpec(
                reference_fn=diffusiongemma_reference,
                blank_control_fn=diffusiongemma_reference,
                prepare_fn=diffusiongemma_prepare,
                tied_params=_ties,
                routers=Routers(select=diffusiongemma_router, top_k=2),
                # Native/plugin FP16 overflowed at 65536; both independent
                # DDP and Gemini three-step probes passed at 1024.
                fp16_loss_scale=1024.0,
                # No TokenLoss: this model's objective is per-example, not
                # globally normalized by tokens. DP is also checked directly.
            ),
        ),
    )
    base_entry = model_zoo["transformers_diffusiongemma_for_block_diffusion"]
    model_zoo.register(
        "transformers_diffusiongemma_training_loss",
        diffusiongemma_candidate,
        diffusiongemma_data,
        diffusiongemma_training_output,
        diffusiongemma_loss,
        base_entry[4],
    )
