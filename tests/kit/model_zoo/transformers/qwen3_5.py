"""Tiny Qwen3.5 dense models keeping the hybrid linear/full attention stack of the real tiers."""

from functools import partial

import torch
import torch.nn.functional as F

from ..registry import ModelAttribute, model_zoo

try:
    from transformers import Qwen3_5Config, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig
except ImportError:
    Qwen3_5ForCausalLM = None
    Qwen3_5ForConditionalGeneration = None

VOCAB_SIZE = 256
# two whole gated-delta-rule chunks (chunk_size 64), so the cross-chunk recurrence runs
SEQ_LEN = 128
PAD_LEN = 8


def tiny_qwen3_5_config(ratio: int = 1, tie: bool = True):
    config = Qwen3_5TextConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=128,
        intermediate_size=256,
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
        # repeat_interleave. 0.8B/2B are 16/16, 4B/9B are 16/32, 27B is 16/48.
        linear_num_value_heads=2 * ratio,
        max_position_embeddings=2 * SEQ_LEN,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        attention_dropout=0.0,
        use_cache=False,
        tie_word_embeddings=tie,
        # eager is what the float64 reference leg needs; sdpa and flash have no float64
        attn_implementation="eager",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        # legacy kwarg, not a declared field; with 4 layers it gives [linear, full, linear, full]
        full_attention_interval=2,
    )
    assert config.layer_types == ["linear_attention", "full_attention"] * 2, config.layer_types
    return config


def tiny_qwen3_5(ratio: int = 1, tie: bool = True):
    return Qwen3_5ForCausalLM(tiny_qwen3_5_config(ratio, tie))


# the head ratio and the embedding tying are independent in the shipped tiers; deriving one from
# the other would leave (ratio 2, tied), the 4B tier, unreachable
SHAPES = {
    "r1_tied": {"ratio": 1, "tie": True},  # 0.8B, 2B
    "r2_tied": {"ratio": 2, "tie": True},  # 4B
    "r2_untied": {"ratio": 2, "tie": False},  # 9B
    "r3_untied": {"ratio": 3, "tie": False},  # 27B
}


def tiny_qwen3_5_shape(shape: str):
    return tiny_qwen3_5(**SHAPES[shape])


def qwen3_5_data():
    # from the global rng: a spawned test must pass colossalai.launch(seed=...) or ranks disagree
    ids = torch.randint(1, VOCAB_SIZE, (2, SEQ_LEN))
    mask = torch.ones_like(ids)
    # right-pad one row so the mask reaches both create_causal_mask and apply_mask_to_padding_states
    ids[1, -PAD_LEN:] = 0
    mask[1, -PAD_LEN:] = 0
    return {"input_ids": ids, "attention_mask": mask, "labels": ids.masked_fill(mask == 0, -100)}


def qwen3_5_summed_token_loss(output, batch):
    # the model's own causal-LM loss, summed: each token is predicted from the preceding position
    logits = output.logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100, reduction="sum")


def qwen3_5_valid_tokens(batch):
    return batch["labels"][:, 1:].ne(-100).sum()


output_transform_fn = lambda x: x
loss_fn_for_causal_lm = lambda output: output["loss"]


# The published tiers are all ``Qwen3_5ForConditionalGeneration``, which nests the trunk under
# ``model.language_model.*`` natively, so no key remap is needed. The entries above use the text
# pair, which deletes the tower; the device tests take the shipped class below and freeze it,
# since a tower a text-only batch never reaches is what DDP's bucket would wait for.
TINY_VISION = dict(
    depth=2,
    hidden_size=64,
    intermediate_size=128,
    num_heads=2,
    # the projector maps the tower onto the text trunk, so this tracks hidden_size above
    out_hidden_size=128,
    patch_size=16,
    in_channels=3,
    temporal_patch_size=1,
    spatial_merge_size=2,
    num_position_embeddings=64,
    deepstack_visual_indexes=[0],
)


def tiny_qwen3_5_for_conditional_generation(ratio: int = 2, tie: bool = False):
    config = Qwen3_5Config(text_config=tiny_qwen3_5_config(ratio, tie), vision_config=TINY_VISION)
    return Qwen3_5ForConditionalGeneration(config)


def tiny_qwen3_5_condgen_shape(shape: str):
    """The shipped class at one of the tier shapes, tower included. The caller freezes it."""
    return tiny_qwen3_5_for_conditional_generation(**SHAPES[shape])


def is_vision_param(name):
    """The tower's parameters by name. Callers share this with the freeze so the two cannot disagree."""
    return ".visual." in name or name.startswith("model.visual")


def freeze_vision_tower(model):
    """Freeze the tower in place. Returns None, which ``NumericsSpec.prepare_fn`` reads as "keep this one"."""
    frozen = 0
    for name, param in model.named_parameters():
        if is_vision_param(name):
            param.requires_grad_(False)
            frozen += 1
    assert frozen, "no vision parameter matched, so nothing was frozen; the module naming must have changed"
    return None


if Qwen3_5ForCausalLM is not None:
    for _name, _shape in (
        ("transformers_qwen3_5_for_causal_lm", "r1_tied"),
        ("transformers_qwen3_5_ratio2_for_causal_lm", "r2_tied"),
        ("transformers_qwen3_5_ratio2_untied_for_causal_lm", "r2_untied"),
        ("transformers_qwen3_5_ratio3_untied_for_causal_lm", "r3_untied"),
    ):
        _tied = (("model.embed_tokens.weight", "lm_head.weight"),) if SHAPES[_shape]["tie"] else ()
        _attributes = ModelAttribute(has_control_flow=True)
        if hasattr(_attributes, "numerics"):
            from tests.kit.numerics.spec import NumericsSpec, TokenLoss

            _attributes.numerics = NumericsSpec(
                tied_params=_tied,
                token_loss=TokenLoss(loss=qwen3_5_summed_token_loss, count=qwen3_5_valid_tokens),
                # Observed on Ascend 910B2: at the default 65536 the FP16 Gemini recipe produces no gradient at
                # all for data_parallel, and resume reports a changed loss scale. Applied equally to both sides.
                fp16_loss_scale=1024.0,
            )
        model_zoo.register(
            name=_name,
            model_fn=partial(tiny_qwen3_5_shape, _shape),
            data_gen_fn=qwen3_5_data,
            output_transform_fn=output_transform_fn,
            loss_fn=loss_fn_for_causal_lm,
            model_attribute=_attributes,
        )

if Qwen3_5ForConditionalGeneration is not None:
    # the shipped class, text-only with the tower frozen; ratio 2 untied, as the 9B tier is
    _cg_attributes = ModelAttribute(has_control_flow=True)
    if hasattr(_cg_attributes, "numerics"):
        from tests.kit.numerics.spec import NumericsSpec

        _cg_attributes.numerics = NumericsSpec(prepare_fn=freeze_vision_tower)
    model_zoo.register(
        name="transformers_qwen3_5_for_conditional_generation",
        model_fn=tiny_qwen3_5_for_conditional_generation,
        data_gen_fn=qwen3_5_data,
        output_transform_fn=output_transform_fn,
        loss_fn=loss_fn_for_causal_lm,
        model_attribute=_cg_attributes,
    )
