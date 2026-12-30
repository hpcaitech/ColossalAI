from ..layer import ColoAttention
from .base_policy import Policy


class H3AttentionProcessor:
    """Use ColoAttention for H3's joint, bidirectional self-attention."""

    def __init__(self, backend):
        self.backend = backend

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

        if attn.fused_projections:
            q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            q, k, v = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
        q = attn.norm_q(q.unflatten(-1, (-1, attn.head_dim)))
        k = attn.norm_k(k.unflatten(-1, (-1, attn.head_dim)))
        v = v.unflatten(-1, (-1, attn.head_dim))
        if rotary_emb is not None:
            q = _apply_rotary_emb(q, *rotary_emb)
            k = _apply_rotary_emb(k, *rotary_emb)
        # Under autocast RMSNorm returns FP32 queries and keys, while the values keep the autocast dtype.
        output = ColoAttention.attention(
            q.transpose(1, 2).to(v.dtype),
            k.transpose(1, 2).to(v.dtype),
            v.transpose(1, 2),
            attention_mask=attention_mask,
            backend=self.backend,
        )
        return attn.to_out[1](attn.to_out[0](output.transpose(1, 2).flatten(2).type_as(q)))


def set_attention_backend(model, backend):
    for block in model.transformer_blocks:
        block.attn.set_processor(H3AttentionProcessor(backend))
    return model


class MiniMaxH3Policy(Policy):
    """DP-only H3. An explicit backend selects ColoAttention only in the Omni-Transformer blocks."""

    def __init__(self, attention_backend=None):
        super().__init__()
        self.attention_backend = attention_backend

    def config_sanity_check(self):
        if (
            self.shard_config.tensor_parallel_size > 1
            or self.shard_config.enable_sequence_parallelism
            or self.pipeline_stage_manager
        ):
            raise NotImplementedError("MiniMax-H3 supports data parallelism with TP=PP=1")

    def preprocess(self):
        backend = self.attention_backend
        if backend is None and self.shard_config.enable_flash_attention:
            backend = "auto"
        if backend is not None:
            set_attention_backend(self.model, backend)
        return self.model

    def module_policy(self):
        return {}

    def postprocess(self):
        return self.model
