"""Tiny Qwen4-MoE models: Qwen3.5-MoE's hybrid sparse stack, plus hyper-connections, PLE and the QSA indexer."""

from functools import partial

import torch

from ..registry import ModelAttribute, model_zoo

try:
    from transformers import Qwen4MoeConfig, Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration, Qwen4MoeTextConfig
except ImportError:
    Qwen4MoeForCausalLM = None
    Qwen4MoeForConditionalGeneration = None

VOCAB_SIZE = 256
# two whole gated-delta-rule chunks (chunk_size 64), so the cross-chunk recurrence runs
SEQ_LEN = 128
PAD_LEN = 8


def tiny_qwen4_moe_config(ratio: int = 2, experts: int = 8, top_k: int = 2, hc_count: int = 2, ple: bool = True):
    config = Qwen4MoeTextConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        # pinned together by validate_architecture: rotary_dim is head_dim times the partial factor
        # (1.0 with no rope_parameters) and must not exceed indexer_head_dim
        head_dim=64,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_num_key_heads=2,
        # only a ratio above 1 reaches repeat_interleave; the published 35B-A3B is 16/32
        linear_num_value_heads=2 * ratio,
        # no dense intermediate_size in this family: every layer is sparse and these are the only MLP widths
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=experts,
        num_experts_per_tok=top_k,
        # the router logits reach the aux loss only through the recorder keyed on the router class
        output_router_logits=True,
        max_position_embeddings=2 * SEQ_LEN,
        rms_norm_eps=1e-6,
        attention_dropout=0.0,
        use_cache=False,
        tie_word_embeddings=False,
        # eager is what a float64 reference leg needs; sdpa and grouped_mm have no float64
        attn_implementation="eager",
        experts_implementation="eager",
        pad_token_id=0,
        bos_token_id=1,
        # not decoration: validate_architecture refuses PLE without an eos id
        eos_token_id=2,
        # legacy kwarg, not a declared field. (i + 1) % 2 over 4 layers gives
        # [linear, indexed, linear, indexed] -- note "indexed", since Qwen4 has no full_attention
        full_attention_interval=2,
        # --- the three mechanisms Qwen4 adds ---
        # hc_count <= 1 is refused by the config, so hyper-connections are not optional
        hc_count=hc_count,
        hc_lowrank=32,
        # ONE-indexed, and only a linear_attention layer may carry it, so 1 and not 0
        ple_layer_ids=[1] if ple else [],
        ple_embed_dim=128,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        # the table is the largest object in the published model; these three keep the tiny one tiny
        ngram_vocab_size_base=512,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=64,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
    )
    assert config.layer_types == ["linear_attention", "indexed_attention"] * 2, config.layer_types
    assert config.num_experts_per_tok < config.num_experts, "top-k must select a strict subset or routing is a no-op"
    # 3 with PLE (gated-delta-rule, PLE and n-gram), 1 without: the axis reaches the cache layout too
    assert config.number_of_conv_states == (3 if ple else 1), config.number_of_conv_states
    return config


def tiny_qwen4_moe(ratio: int = 2, experts: int = 8, top_k: int = 2, hc_count: int = 2, ple: bool = True):
    return Qwen4MoeForCausalLM(tiny_qwen4_moe_config(ratio, experts, top_k, hc_count, ple))


# Only r2_e8_top2_hc4 maps to a published tier (35B-A3B), and it is the only Qwen4-MoE tier there is, so the
# other three move one Qwen4 axis each off it rather than pinning tiers nothing ships
SHAPES = {
    "r2_e8_top2_hc4": {"ratio": 2, "experts": 8, "top_k": 2, "hc_count": 4, "ple": True},
    "r2_e8_top2_hc2": {"ratio": 2, "experts": 8, "top_k": 2, "hc_count": 2, "ple": True},
    "r4_e12_top3_hc2": {"ratio": 4, "experts": 12, "top_k": 3, "hc_count": 2, "ple": True},
    # PLE off: the inventory must report it absent rather than a test believing it was covered
    "r2_e8_top2_hc2_nople": {"ratio": 2, "experts": 8, "top_k": 2, "hc_count": 2, "ple": False},
}


def tiny_qwen4_moe_shape(shape: str):
    return tiny_qwen4_moe(**SHAPES[shape])


def qwen4_moe_data():
    # from the global rng: a spawned test must pass colossalai.launch(seed=...) or ranks disagree
    ids = torch.randint(1, VOCAB_SIZE, (2, SEQ_LEN))
    mask = torch.ones_like(ids)
    # right-pad one row so the mask reaches the causal mask, the padding-state reset and the aux loss
    ids[1, -PAD_LEN:] = 0
    mask[1, -PAD_LEN:] = 0
    return {"input_ids": ids, "attention_mask": mask, "labels": ids.masked_fill(mask == 0, -100)}


def is_router(name, module):
    """The modules that route tokens. Shared with the numerics spec so the two cannot disagree."""
    return name.endswith("mlp.gate")


def is_qsa_indexer_param(name):
    """Unreachable from the loss: the indexer returns integer top-k indices, which carry no gradient."""
    return "self_attn.indexer." in name


output_transform_fn = lambda x: x
loss_fn_for_causal_lm = lambda output: output["loss"]


# The published tier is ``Qwen4MoeForConditionalGeneration``, which nests the trunk natively, so no key remap
# is needed. The device arms take it and freeze the tower: a text-only batch never reaches it, and DDP's
# bucket would wait for a hook that never fires.
def tiny_qwen4_moe_for_conditional_generation(
    ratio: int = 2, experts: int = 8, top_k: int = 2, hc_count: int = 2, ple: bool = True
):
    from .qwen3_5 import TINY_VISION

    config = Qwen4MoeConfig(
        text_config=tiny_qwen4_moe_config(ratio, experts, top_k, hc_count, ple), vision_config=TINY_VISION
    )
    return Qwen4MoeForConditionalGeneration(config)


def tiny_qwen4_moe_condgen_shape(shape: str):
    """The shipped class at one of the shapes, tower included. The caller freezes it."""
    return tiny_qwen4_moe_for_conditional_generation(**SHAPES[shape])


if Qwen4MoeForCausalLM is not None:
    for _name, _shape in (
        ("transformers_qwen4_moe_for_causal_lm", "r2_e8_top2_hc4"),
        ("transformers_qwen4_moe_hc2_for_causal_lm", "r2_e8_top2_hc2"),
        ("transformers_qwen4_moe_ratio4_top3_for_causal_lm", "r4_e12_top3_hc2"),
        ("transformers_qwen4_moe_no_ple_for_causal_lm", "r2_e8_top2_hc2_nople"),
    ):
        _attributes = ModelAttribute(has_control_flow=True)
        if hasattr(_attributes, "numerics"):
            from tests.kit.numerics.spec import NumericsSpec, Routers

            # softmax is monotonic, so top-k of the logits selects the experts the model selects
            _attributes.numerics = NumericsSpec(routers=Routers(select=is_router, top_k=SHAPES[_shape]["top_k"]))
        model_zoo.register(
            name=_name,
            model_fn=partial(tiny_qwen4_moe_shape, _shape),
            data_gen_fn=qwen4_moe_data,
            output_transform_fn=output_transform_fn,
            loss_fn=loss_fn_for_causal_lm,
            model_attribute=_attributes,
        )

if Qwen4MoeForConditionalGeneration is not None:
    # the shipped class at the published shape, text-only with the tower frozen
    _cg_attributes = ModelAttribute(has_control_flow=True)
    if hasattr(_cg_attributes, "numerics"):
        from tests.kit.numerics.spec import NumericsSpec, Routers

        from .qwen3_5 import freeze_vision_tower

        # the freeze keeps the tower's absence from the backward from reading as a missing gradient
        _cg_attributes.numerics = NumericsSpec(
            prepare_fn=freeze_vision_tower,
            routers=Routers(select=is_router, top_k=SHAPES["r2_e8_top2_hc4"]["top_k"]),
        )
    model_zoo.register(
        name="transformers_qwen4_moe_for_conditional_generation",
        model_fn=partial(tiny_qwen4_moe_condgen_shape, "r2_e8_top2_hc4"),
        data_gen_fn=qwen4_moe_data,
        output_transform_fn=output_transform_fn,
        loss_fn=loss_fn_for_causal_lm,
        model_attribute=_cg_attributes,
    )
