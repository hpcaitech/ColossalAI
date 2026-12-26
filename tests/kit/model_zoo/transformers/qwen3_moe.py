import torch
import torch.nn.functional as F
import transformers

from ..registry import ModelAttribute, model_zoo

try:
    from transformers import Qwen3MoeConfig

    HAS_QWEN3_MOE = True
except ImportError:
    HAS_QWEN3_MOE = False


if HAS_QWEN3_MOE:

    def data_gen():
        input_ids = torch.tensor([[1, 22, 55, 77, 53, 34, 43, 22]], dtype=torch.long)
        return dict(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))

    def data_gen_for_causal_lm():
        data = data_gen()
        data["labels"] = data["input_ids"].clone()
        return data

    output_transform_fn = lambda x: x
    loss_fn = lambda output: output["last_hidden_state"].mean()
    loss_fn_for_causal_lm = lambda output: output["loss"]

    config = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        mlp_only_layers=[1],
        max_position_embeddings=64,
        use_cache=False,
        attention_dropout=0.0,
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        experts_implementation="eager",
        attn_implementation="eager",
        output_router_logits=True,
    )
    config.pad_token_id = 0

    def is_router(name, module):
        return name.endswith("mlp.gate")

    def summed_token_loss(output, batch):
        # the model's own causal-LM loss, summed: each token is predicted from the preceding position
        logits = output.logits[:, :-1].float()
        labels = batch["labels"][:, 1:]
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100, reduction="sum"
        )

    def valid_tokens(batch):
        return batch["labels"][:, 1:].ne(-100).sum()

    attributes = ModelAttribute(has_control_flow=True)
    # the bare model has neither labels nor logits, so only the causal-LM entry can weight by token
    causal_lm_attributes = ModelAttribute(has_control_flow=True)
    if hasattr(attributes, "numerics"):
        from tests.kit.numerics.spec import NumericsSpec, Routers, TokenLoss

        # Observed on Ascend 910B2: at the default 65536 the FP16 Gemini recipe produces no gradient at all
        # for data_parallel. Applied equally to reference and plugin; skipped updates remain failures.
        routers = Routers(select=is_router, top_k=config.num_experts_per_tok)
        attributes.numerics = NumericsSpec(routers=routers, fp16_loss_scale=1024.0)
        causal_lm_attributes.numerics = NumericsSpec(
            routers=routers,
            token_loss=TokenLoss(loss=summed_token_loss, count=valid_tokens),
            fp16_loss_scale=1024.0,
        )

    model_zoo.register(
        name="transformers_qwen3_moe",
        model_fn=lambda: transformers.Qwen3MoeModel(config),
        data_gen_fn=data_gen,
        output_transform_fn=output_transform_fn,
        loss_fn=loss_fn,
        model_attribute=attributes,
    )
    model_zoo.register(
        name="transformers_qwen3_moe_for_causal_lm",
        model_fn=lambda: transformers.Qwen3MoeForCausalLM(config),
        data_gen_fn=data_gen_for_causal_lm,
        output_transform_fn=output_transform_fn,
        loss_fn=loss_fn_for_causal_lm,
        model_attribute=causal_lm_attributes,
    )
