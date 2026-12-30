"""Tiny Qwen3.5-MoE models: the dense family's hybrid attention stack, with every layer a sparse block."""

from functools import partial

import torch
import torch.nn.functional as F

from ..registry import ModelAttribute, model_zoo

try:
    from transformers import (
        Qwen3_5MoeConfig,
        Qwen3_5MoeForCausalLM,
        Qwen3_5MoeForConditionalGeneration,
        Qwen3_5MoeTextConfig,
    )
except ImportError:
    Qwen3_5MoeForCausalLM = None
    Qwen3_5MoeForConditionalGeneration = None

VOCAB_SIZE = 256
# two whole gated-delta-rule chunks (chunk_size 64), so the cross-chunk recurrence runs
SEQ_LEN = 128
PAD_LEN = 8


def tiny_qwen3_5_moe_config(ratio: int = 2, experts: int = 8, top_k: int = 2):
    config = Qwen3_5MoeTextConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        # has to stay 256: partial_rotary_factor 0.25 and mrope_section [11, 11, 10] sum to rotary_dim / 2
        head_dim=256,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_num_key_heads=2,
        # the tiers differ here and nowhere else in the token mixer: only a ratio above 1 reaches
        # repeat_interleave. 35B-A3B is 16/32, 122B-A10B and 397B-A17B are 16/64, 2.4T-A95B is 16/128.
        linear_num_value_heads=2 * ratio,
        # no dense intermediate_size in this family, and transformers removes the inherited
        # decoder_sparse_step, so every layer is sparse and these two are the only MLP widths
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=experts,
        num_experts_per_tok=top_k,
        # the router logits reach the aux loss only through the OutputRecorder on Qwen3_5MoeTopKRouter;
        # asking for them is what makes a wrapper that breaks the recorder fail instead of zeroing it
        output_router_logits=True,
        max_position_embeddings=2 * SEQ_LEN,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        attention_dropout=0.0,
        use_cache=False,
        tie_word_embeddings=False,
        # eager is what the float64 reference leg needs; sdpa and the grouped_mm kernel have no float64
        attn_implementation="eager",
        experts_implementation="eager",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        # legacy kwarg, not a declared field; with 4 layers it gives [linear, full, linear, full]
        full_attention_interval=2,
    )
    assert config.layer_types == ["linear_attention", "full_attention"] * 2, config.layer_types
    assert config.num_experts_per_tok < config.num_experts, "top-k must select a strict subset or routing is a no-op"
    return config


def tiny_qwen3_5_moe(ratio: int = 2, experts: int = 8, top_k: int = 2):
    return Qwen3_5MoeForCausalLM(tiny_qwen3_5_moe_config(ratio, experts, top_k))


# the head ratio and the router shape are independent in the shipped tiers, so both are axes; no
# tiling axis, unlike the dense family, because no MoE tier ties its embeddings
SHAPES = {
    "r2_e8_top2": {"ratio": 2, "experts": 8, "top_k": 2},  # 35B-A3B, 256 over top-8
    "r4_e8_top2": {"ratio": 4, "experts": 8, "top_k": 2},  # 122B-A10B, 256 over top-8
    "r4_e12_top3": {"ratio": 4, "experts": 12, "top_k": 3},  # 397B-A17B, 512 over top-10
    "r8_e12_top3": {"ratio": 8, "experts": 12, "top_k": 3},  # 2.4T-A95B, 512 over top-10
}


def tiny_qwen3_5_moe_shape(shape: str):
    return tiny_qwen3_5_moe(**SHAPES[shape])


def qwen3_5_moe_data():
    # from the global rng: a spawned test must pass colossalai.launch(seed=...) or ranks disagree
    ids = torch.randint(1, VOCAB_SIZE, (2, SEQ_LEN))
    mask = torch.ones_like(ids)
    # right-pad one row so the mask reaches create_causal_mask, apply_mask_to_padding_states and
    # load_balancing_loss_func, which weights the aux loss by it
    ids[1, -PAD_LEN:] = 0
    mask[1, -PAD_LEN:] = 0
    return {"input_ids": ids, "attention_mask": mask, "labels": ids.masked_fill(mask == 0, -100)}


def is_router(name, module):
    """The modules that route tokens. Shared with the numerics spec so the two cannot disagree."""
    return name.endswith("mlp.gate")


def qwen3_5_moe_summed_token_loss(output, batch):
    # the model's own causal-LM loss, summed: each token is predicted from the preceding position
    logits = output.logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100, reduction="sum")


def qwen3_5_moe_valid_tokens(batch):
    return batch["labels"][:, 1:].ne(-100).sum()


output_transform_fn = lambda x: x
loss_fn_for_causal_lm = lambda output: output["loss"]


# The published tiers are all ``Qwen3_5MoeForConditionalGeneration``, which nests the trunk under
# ``model.language_model.*`` natively, so no key remap is needed. The entries above use the text
# pair, which deletes the tower; the device arms take the shipped class below and freeze it, since a
# tower a text-only batch never reaches is what DDP's bucket would wait for. The tower description
# and the freeze helper come from the dense zoo: ``Qwen3_5MoeVisionConfig`` is field-for-field its own.
def tiny_qwen3_5_moe_for_conditional_generation(ratio: int = 2, experts: int = 8, top_k: int = 2):
    from .qwen3_5 import TINY_VISION

    config = Qwen3_5MoeConfig(text_config=tiny_qwen3_5_moe_config(ratio, experts, top_k), vision_config=TINY_VISION)
    return Qwen3_5MoeForConditionalGeneration(config)


def tiny_qwen3_5_moe_condgen_shape(shape: str):
    """The shipped class at one of the tier shapes, tower included. The caller freezes it."""
    return tiny_qwen3_5_moe_for_conditional_generation(**SHAPES[shape])


if Qwen3_5MoeForCausalLM is not None:
    for _name, _shape in (
        ("transformers_qwen3_5_moe_for_causal_lm", "r2_e8_top2"),
        ("transformers_qwen3_5_moe_ratio4_for_causal_lm", "r4_e8_top2"),
        ("transformers_qwen3_5_moe_ratio4_top3_for_causal_lm", "r4_e12_top3"),
        ("transformers_qwen3_5_moe_ratio8_top3_for_causal_lm", "r8_e12_top3"),
    ):
        _attributes = ModelAttribute(has_control_flow=True)
        if hasattr(_attributes, "numerics"):
            from tests.kit.numerics.spec import NumericsSpec, Routers, TokenLoss

            # the default scores_fn takes the router's logits; the model takes its top-k of
            # softmax(logits) and softmax is monotonic, so the selected experts are the same
            _attributes.numerics = NumericsSpec(
                routers=Routers(select=is_router, top_k=SHAPES[_shape]["top_k"]),
                token_loss=TokenLoss(loss=qwen3_5_moe_summed_token_loss, count=qwen3_5_moe_valid_tokens),
                # Observed on Ascend 910B2: at the default 65536 the FP16 Gemini recipe produces no gradient at
                # all for data_parallel. Applied equally to reference and plugin; skipped updates remain failures.
                fp16_loss_scale=1024.0,
            )
        model_zoo.register(
            name=_name,
            model_fn=partial(tiny_qwen3_5_moe_shape, _shape),
            data_gen_fn=qwen3_5_moe_data,
            output_transform_fn=output_transform_fn,
            loss_fn=loss_fn_for_causal_lm,
            model_attribute=_attributes,
        )

if Qwen3_5MoeForConditionalGeneration is not None:
    # the shipped class, text-only with the tower frozen; the 35B-A3B shape, as both A3B tiers are
    _cg_attributes = ModelAttribute(has_control_flow=True)
    if hasattr(_cg_attributes, "numerics"):
        from tests.kit.numerics.spec import NumericsSpec, Routers

        from .qwen3_5 import freeze_vision_tower

        # prepare_fn freezes the tower so its absence from the backward is not read as a missing
        # gradient; Routers records the choices, so a routing flip is diagnosed and not counted as noise
        _cg_attributes.numerics = NumericsSpec(
            prepare_fn=freeze_vision_tower,
            routers=Routers(select=is_router, top_k=SHAPES["r2_e8_top2"]["top_k"]),
        )
    model_zoo.register(
        name="transformers_qwen3_5_moe_for_conditional_generation",
        model_fn=tiny_qwen3_5_moe_for_conditional_generation,
        data_gen_fn=qwen3_5_moe_data,
        output_transform_fn=output_transform_fn,
        loss_fn=loss_fn_for_causal_lm,
        model_attribute=_cg_attributes,
    )
