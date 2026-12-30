"""The Qwen3.5-9B text-only benchmark, with a frozen vision tower."""

from types import MethodType

import torch

from tests.kit.benchmark import BenchmarkSpec, HFModel


def prepare_benchmark_model(model):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    from .qwen3_5_reference import _native_gdn

    model.config.use_cache = False
    model.config.text_config.use_cache = False
    model.model.visual.requires_grad_(False)
    for layer in model.model.language_model.layers:
        if isinstance(getattr(layer, "linear_attn", None), Qwen3_5GatedDeltaNet):
            layer.linear_attn.forward = MethodType(_native_gdn, layer.linear_attn)


def fused_benchmark_model(model):
    from .qwen3_5_fused import fuse_gdn

    return fuse_gdn(model)


def text_batch(model, micro_batch, seq_len, generator):
    config = model.config
    # Synthetic text must not trigger the conditional model's image/video paths.
    text_vocab = min(
        config.text_config.vocab_size,
        config.vision_start_token_id,
        config.vision_end_token_id,
        config.image_token_id,
        config.video_token_id,
    )
    ids = torch.randint(text_vocab, (micro_batch, seq_len), generator=generator)
    return {"input_ids": ids, "labels": ids.clone()}


def qwen3_5_flops_per_token(model, seq_len):
    """Training matrix multiplies per token, with causal SDPA and chunked GDN.

    The dense LM head runs at every position. Input embeddings are lookups.
    The GDN core counts QK and KK, local attention times values and three
    state products per chunk. Padding is included, while triangular solves,
    depthwise convolution and elementwise work are outside the matmul metric.
    """
    config = model.config.text_config
    hidden = config.hidden_size
    full_layers = config.layer_types.count("full_attention")
    linear_layers = config.layer_types.count("linear_attention")
    q_width = config.num_attention_heads * config.head_dim
    kv_width = config.num_key_value_heads * config.head_dim
    query_projections = 1 + int(config.attn_output_gate)
    full_weights = hidden * ((query_projections + 1) * q_width + 2 * kv_width)

    value_heads = config.linear_num_value_heads
    key_dim = config.linear_key_head_dim
    value_dim = config.linear_value_head_dim
    linear_weights = hidden * (
        2 * config.linear_num_key_heads * key_dim + 3 * value_heads * value_dim + 2 * value_heads
    )
    mlp_weights = 3 * hidden * config.intermediate_size
    projection_weights = (
        hidden * config.vocab_size
        + len(config.layer_types) * mlp_weights
        + full_layers * full_weights
        + linear_layers * linear_weights
    )
    causal_attention = full_layers * seq_len * q_width

    chunk = 64  # transformers Qwen3.5 torch_chunk_gated_delta_rule default
    padded_tokens = ((seq_len + chunk - 1) // chunk) * chunk
    chunk_products = 2 * chunk * key_dim + chunk * value_dim + 3 * key_dim * value_dim
    linear_attention = linear_layers * value_heads * chunk_products * padded_tokens / seq_len
    return 6 * (projection_weights + causal_attention + linear_attention)


def exclude_convolution(*args, **kwargs):
    # Text-only forward executes only the GDN depthwise convolution.
    # The benchmark's FLOPs convention counts matrix multiplications.
    return 0


QWEN3_5_9B_BENCHMARK = BenchmarkSpec(
    models={
        "9b": HFModel(
            "Qwen/Qwen3.5-9B",
            "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
            "transformers.Qwen3_5ForConditionalGeneration",
            # Real shape from the pinned config.json, available offline for CI's meta count.
            config={
                "image_token_id": 248056,
                "video_token_id": 248057,
                "vision_start_token_id": 248053,
                "vision_end_token_id": 248054,
                "tie_word_embeddings": False,
                "text_config": {
                    "attention_bias": False,
                    "attention_dropout": 0.0,
                    "attn_output_gate": True,
                    "head_dim": 256,
                    "hidden_act": "silu",
                    "hidden_size": 4096,
                    "intermediate_size": 12288,
                    "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 8,
                    "linear_conv_kernel_dim": 4,
                    "linear_key_head_dim": 128,
                    "linear_num_key_heads": 16,
                    "linear_num_value_heads": 32,
                    "linear_value_head_dim": 128,
                    "max_position_embeddings": 262144,
                    "num_attention_heads": 16,
                    "num_hidden_layers": 32,
                    "num_key_value_heads": 4,
                    "rms_norm_eps": 1e-6,
                    "rope_parameters": {
                        "mrope_interleaved": True,
                        "mrope_section": [11, 11, 10],
                        "rope_type": "default",
                        "rope_theta": 10000000.0,
                        "partial_rotary_factor": 0.25,
                    },
                    "eos_token_id": 248044,
                    "vocab_size": 248320,
                },
                "vision_config": {
                    "depth": 27,
                    "hidden_act": "gelu_pytorch_tanh",
                    "hidden_size": 1152,
                    "intermediate_size": 4304,
                    "num_heads": 16,
                    "num_position_embeddings": 2304,
                    "out_hidden_size": 4096,
                    "patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                },
            },
            config_overrides={"attn_implementation": "sdpa"},
        ),
    },
    seq_len=512,
    micro_batch=1,
    batch_fn=text_batch,
    prepare_fn=prepare_benchmark_model,
    flops_fn=qwen3_5_flops_per_token,
    flop_formulas={
        torch.ops.aten.convolution: exclude_convolution,
        torch.ops.aten.convolution_backward: exclude_convolution,
    },
    implementations={"fused": fused_benchmark_model},
)
