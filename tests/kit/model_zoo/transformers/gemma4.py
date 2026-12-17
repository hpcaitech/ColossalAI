"""Gemma 4 tiny structural models and the full-size E4B text training benchmark."""

from functools import partial

import torch
import torch.nn.functional as F

from tests.kit.benchmark import BenchmarkSpec, HFModel
from tests.kit.numerics import NumericsSpec, TokenLoss
from tests.kit.numerics.spec import Routers

from ..registry import ModelAttribute, model_zoo

try:
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
except ImportError:
    Gemma4ForCausalLM = None


def tiny_gemma4_config(variant="e2b"):
    if variant == "26b_a4b":
        return Gemma4TextConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=32,
            num_experts=8,
            top_k_experts=2,
            enable_moe_block=True,
            hidden_activation="gelu_pytorch_tanh",
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_global_key_value_heads=1,
            head_dim=16,
            global_head_dim=32,
            attention_k_eq_v=True,
            hidden_size_per_layer_input=0,
            num_kv_shared_layers=0,
            use_double_wide_mlp=False,
            layer_types=["sliding_attention"] * 5 + ["full_attention"],
            sliding_window=4,
            max_position_embeddings=64,
            attention_dropout=0.0,
            final_logit_softcapping=30.0,
            tie_word_embeddings=True,
            use_cache=False,
            attn_implementation="eager",
            experts_implementation="eager",
            pad_token_id=0,
        )
    if variant not in ("e2b", "e4b"):
        raise ValueError(f"Unknown dense variant: {variant}")
    cycle = 5 if variant == "e2b" else 6
    return Gemma4TextConfig(
        vocab_size=128,
        vocab_size_per_layer_input=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2 * cycle,
        num_attention_heads=2 if variant == "e2b" else 4,
        num_key_value_heads=1 if variant == "e2b" else 2,
        head_dim=16,
        global_head_dim=32,
        hidden_size_per_layer_input=8,
        num_kv_shared_layers=cycle,
        use_double_wide_mlp=variant == "e2b",
        layer_types=(["sliding_attention"] * (cycle - 1) + ["full_attention"]) * 2,
        sliding_window=4,
        max_position_embeddings=64,
        attention_dropout=0.0,
        final_logit_softcapping=30.0,
        use_cache=False,
        attn_implementation="eager",
        pad_token_id=0,
    )


def tiny_gemma4(variant="e2b"):
    return Gemma4ForCausalLM(tiny_gemma4_config(variant))


def tiny_gemma4_moe():
    from colossalai.shardformer.modeling.gemma4 import replace_gemma4_experts

    return replace_gemma4_experts(tiny_gemma4("26b_a4b"))


def gemma4_router(name, module):
    return name.endswith(".router")


def gemma4_data():
    ids = torch.tensor([[2, 5, 9, 12, 21, 34, 55, 3], [2, 7, 11, 23, 31, 47, 0, 0]])
    mask = ids.ne(0).long()
    return {
        "input_ids": ids,
        "attention_mask": mask,
        "labels": ids.masked_fill(mask == 0, -100),
    }


def gemma4_numerics_data():
    # Different micro-batches must have different valid-token counts to distinguish global token normalization
    # from an average of per-micro-batch means. All randomness belongs here, before any reference or plugin runs.
    batch = gemma4_data()
    # Keep one visible key in the last sliding window, even for padded queries. HF eager attention upcasts
    # softmax to FP32: a completely masked FP64 row becomes all -inf and yields NaNs instead of a valid truth.
    length = int(torch.randint(5, 7, ()).item())
    batch["input_ids"][1, length:] = 0
    batch["attention_mask"][1, length:] = 0
    batch["labels"][1, length:] = -100
    return batch


def gemma4_numerics_prepare(model):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def gemma4_summed_token_loss(output, batch):
    # Native HF causal LM loss upcasts logits to float32 and predicts each token from the preceding position.
    logits = output.logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )


def gemma4_valid_tokens(batch):
    return batch["labels"][:, 1:].ne(-100).sum()


def gemma4_output(output):
    return {"logits": output.logits, "loss": output.loss}


def gemma4_loss(output):
    return output["loss"]


def prepare_e4b(model):
    from examples.language.gemma4.train import freeze_non_text

    freeze_non_text(model)
    model.config.text_config.use_cache = False


def e4b_text_batch(model, micro_batch, seq_len, generator):
    # Stay below the first multimodal marker in the pinned checkpoint and exclude padding (0).
    config = model.config
    high = min(config.text_config.vocab_size, config.boi_token_id)
    ids = torch.randint(1, high, (micro_batch, seq_len), generator=generator)
    return {"input_ids": ids, "labels": ids.clone()}


def e4b_flops_per_token(model, seq_len):
    """Training matmuls for the dense text path, excluding checkpoint recomputation."""
    text = model.model.language_model
    # Each linear is applied once per token. This includes PLE projections but not lookup tables;
    # KV-sharing layers omit their K/V linears. The tied output projection is applied once.
    weights = sum(m.weight.numel() for m in text.modules() if isinstance(m, torch.nn.Linear))
    weights += model.lm_head.weight.numel()
    # QK and AV, forward and backward. Average causal keys per query follow the benchmark's
    # triangular approximation, capped by each local layer's sliding window.
    attention = 0
    for layer in text.layers:
        attn = layer.self_attn
        window = min(seq_len, attn.sliding_window or seq_len)
        keys = window * (1 - window / (2 * seq_len))
        attention += 12 * attn.q_proj.out_features * keys
    return 6 * weights + attention


# Real E4B architecture from google/gemma-4-E4B (revision 411aa17b749aa952df1359d2dcea73917a544d9a) config.json,
# so meta/random builds and FLOPs cross-checks work offline without contacting Hugging Face Hub.
E4B_TEXT_CONFIG = dict(
    vocab_size=262144,
    vocab_size_per_layer_input=262144,
    hidden_size=2560,
    hidden_size_per_layer_input=256,
    intermediate_size=10240,
    num_hidden_layers=42,
    num_attention_heads=8,
    num_key_value_heads=2,
    head_dim=256,
    global_head_dim=512,
    num_kv_shared_layers=18,
    layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 7,
    sliding_window=512,
    max_position_embeddings=131072,
    hidden_activation="gelu_pytorch_tanh",
    rms_norm_eps=1e-6,
    attention_bias=False,
    attention_dropout=0.0,
    attention_k_eq_v=False,
    enable_moe_block=False,
    use_double_wide_mlp=False,
    final_logit_softcapping=30.0,
    rope_parameters={
        "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
    },
    tie_word_embeddings=True,
    pad_token_id=0,
    eos_token_id=1,
    bos_token_id=2,
    use_cache=False,
)
E4B_VISION_CONFIG = dict(
    hidden_size=768,
    intermediate_size=3072,
    num_hidden_layers=16,
    num_attention_heads=12,
    num_key_value_heads=12,
    head_dim=64,
    global_head_dim=64,
    hidden_activation="gelu_pytorch_tanh",
    rms_norm_eps=1e-6,
    max_position_embeddings=131072,
    attention_bias=False,
    attention_dropout=0.0,
    rope_parameters={"rope_theta": 100.0, "rope_type": "default"},
    pooling_kernel_size=3,
    patch_size=16,
    position_embedding_size=10240,
    default_output_length=280,
    use_clipped_linears=True,
    standardize=False,
)
E4B_AUDIO_CONFIG = dict(
    hidden_size=1024,
    num_hidden_layers=12,
    num_attention_heads=8,
    hidden_act="silu",
    subsampling_conv_channels=[128, 32],
    conv_kernel_size=5,
    residual_weight=0.5,
    attention_chunk_size=12,
    attention_context_left=13,
    attention_context_right=0,
    attention_logit_cap=50.0,
    attention_invalid_logits_value=-1e9,
    use_clipped_linears=True,
    rms_norm_eps=1e-6,
    gradient_clipping=1e10,
    output_proj_dims=1536,
)
E4B_CONFIG = dict(
    text_config=E4B_TEXT_CONFIG,
    vision_config=E4B_VISION_CONFIG,
    audio_config=E4B_AUDIO_CONFIG,
    boi_token_id=255999,
    boa_token_id=256000,
    image_token_id=258880,
    audio_token_id=258881,
    eoi_token_id=258882,
    eoa_token_id=258883,
    eoa_token_index=258883,
    video_token_id=258884,
    vision_soft_tokens_per_image=280,
    tie_word_embeddings=True,
)


E4B_BENCHMARK = BenchmarkSpec(
    models={
        "e4b": HFModel(
            repo="google/gemma-4-E4B",
            revision="411aa17b749aa952df1359d2dcea73917a544d9a",
            model_class="transformers.Gemma4ForConditionalGeneration",
            config=E4B_CONFIG,
            config_overrides={"attn_implementation": "sdpa"},
        )
    },
    seq_len=512,
    prepare_fn=prepare_e4b,
    batch_fn=e4b_text_batch,
    flops_fn=e4b_flops_per_token,
)


if Gemma4ForCausalLM is not None:
    model_zoo.register(
        "transformers_gemma4_26b_a4b_for_causal_lm",
        tiny_gemma4_moe,
        gemma4_numerics_data,
        gemma4_output,
        gemma4_loss,
        ModelAttribute(
            has_control_flow=True,
            numerics=NumericsSpec(
                reference_fn=partial(tiny_gemma4, "26b_a4b"),
                blank_control_fn=partial(tiny_gemma4, "26b_a4b"),
                prepare_fn=gemma4_numerics_prepare,
                token_loss=TokenLoss(loss=gemma4_summed_token_loss, count=gemma4_valid_tokens),
                tied_params=(("model.embed_tokens.weight", "lm_head.weight"),),
                routers=Routers(select=gemma4_router, top_k=2),
                # Independently observed overflow at 65536 in native/reference FP16. Applied equally to both sides.
                fp16_loss_scale=1024.0,
            ),
        ),
    )
    for variant in ("e2b", "e4b"):
        model_zoo.register(
            f"transformers_gemma4_{variant}_for_causal_lm",
            partial(tiny_gemma4, variant),
            gemma4_numerics_data,
            gemma4_output,
            gemma4_loss,
            ModelAttribute(
                has_control_flow=True,
                benchmark=E4B_BENCHMARK if variant == "e4b" else None,
                numerics=NumericsSpec(
                    prepare_fn=gemma4_numerics_prepare,
                    token_loss=TokenLoss(loss=gemma4_summed_token_loss, count=gemma4_valid_tokens),
                    tied_params=(("model.embed_tokens.weight", "lm_head.weight"),),
                    # Native FP16 backward overflows near the first RMSNorm with scale 65536. Both runs use
                    # this declared scale; skipped optimizer updates remain failures.
                    fp16_loss_scale=1024.0,
                ),
            ),
        )
