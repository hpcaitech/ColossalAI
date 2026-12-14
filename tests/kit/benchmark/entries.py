"""Benchmark-only entries: models measured before they have a model_zoo entry. ``config.model.spec_of``
looks a name up in model_zoo first, then here. When a model_zoo entry is added for the model, its ``BenchmarkSpec`` moves
there and the entry here is removed.

They are kept out of model_zoo because other tests select model_zoo entries by substring (``"diffusers"``,
``"transformers_qwen3"``) and would pick these up.
"""

from typing import Dict

import torch

from .config.data import LatentTokens, LatentVideo, PackedText, flow_matching_loss
from .config.model import BenchmarkSpec, HFModel
from .metrics.compute import moe_decoder_flops_per_token

QWEN3_MOE = "Qwen/Qwen3-30B-A3B-Base"
QWEN3_MOE_REVISION = "1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9"
WAN22_TI2V = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
WAN22_TI2V_REVISION = "b8fff7315c768468a5333511427288870b2e9635"

# English web text, for the router of a MoE layer to see the tokens it is trained on
FINEWEB_EDU = dict(
    dataset="HuggingFaceFW/fineweb-edu",
    dataset_revision="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
    file="sample/10BT/000_00000.parquet",
)

# Wan2.2-TI2V-5B at 480×832, 81 frames: its VAE compresses 4× in time and 16× in space to 48 channels, the
# transformer cuts 1×2×2 patches; the umT5 text encoder gives 512 tokens of 4096
WAN22_TI2V_480P = LatentVideo(channels=48, frames=21, height=30, width=52, patch=(1, 2, 2), text_len=512, text_dim=4096)


class _AutoExperts:
    """Use ``GroupedMMExperts`` on accelerators and ``ReferenceExperts`` on CPU."""

    def __init__(self, grouped, reference):
        self._grouped = grouped
        self._reference = reference

    def __call__(self, dispatched, gate_up_proj, down_proj, act_fn):
        if dispatched.tokens.device.type == "cpu":
            return self._reference(dispatched, gate_up_proj, down_proj, act_fn)
        if self._grouped is None:
            raise RuntimeError("GroupedMMExperts requires torch >= 2.8 with torch._grouped_mm on non-CPU devices")
        return self._grouped(dispatched, gate_up_proj, down_proj, act_fn)


def use_colossalai_moe(model):
    """Replace HuggingFace ``Qwen3MoeExperts`` modules in place with ColossalAI's shared :class:`EPMoELayer`
    (``ep_size=1``, zero-copy parameter binding) for data-parallel / ZeRO-3 benchmarking.

    All experts stay local to every rank so data-parallel and Gemini ZeRO-3 plugins shard them without expert-parallel
    all-to-all collectives. Original ``gate_up_proj`` and ``down_proj`` Parameter objects are bound directly without
    cloning so 30B FP32 construction does not duplicate expert weights on the host.
    """
    import torch.distributed as dist
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

    from colossalai.moe import EPMoELayer, GroupedMMExperts, ReferenceExperts
    from colossalai.tensor.moe_tensor.api import set_expert_grad_scale, set_moe_tensor_ep_fused, set_moe_tensor_ep_group

    targets = [
        (parent, name, child)
        for parent in model.modules()
        for name, child in parent.named_children()
        if isinstance(child, Qwen3MoeExperts)
    ]
    if not targets:
        raise ValueError(f"{type(model).__name__} has no Qwen3MoeExperts modules to replace")

    ep_group = None
    if dist.is_initialized():
        if dist.get_world_size() == 1:
            ep_group = dist.group.WORLD
        else:
            rank = dist.get_rank()
            for r in range(dist.get_world_size()):
                group = dist.new_group([r])
                if r == rank:
                    ep_group = group

    try:
        grouped = GroupedMMExperts()
    except RuntimeError:
        grouped = None
    backend = _AutoExperts(grouped, ReferenceExperts())

    for parent, name, experts in targets:
        layer = EPMoELayer(
            experts.num_experts,
            experts.hidden_dim,
            experts.intermediate_dim,
            ep_group=ep_group,
            act_fn=experts.act_fn,
            experts=backend,
            device="meta",
        )
        # Zero-copy binding: reuse the loaded Parameter objects directly instead of cloning 3D expert tensors.
        layer.gate_up_proj = experts.gate_up_proj
        layer.down_proj = experts.down_proj
        for param in (layer.gate_up_proj, layer.down_proj):
            set_moe_tensor_ep_group(param, ep_group)
            set_expert_grad_scale(param, layer.expert_grad_scale)
            set_moe_tensor_ep_fused(param)
        layer.train(experts.training)
        setattr(parent, name, layer)
    return model


def tiny_qwen3_moe():
    """Offline wiring fixture, with two KV heads so the same model supports TP1 and TP2."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    config = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        max_position_embeddings=128,
        use_cache=False,
        attention_dropout=0.0,
        tie_word_embeddings=False,
        experts_implementation="eager",
        attn_implementation="sdpa",
    )
    return Qwen3MoeForCausalLM(config)


ENTRIES: Dict[str, BenchmarkSpec] = {
    "qwen3_moe_tiny": BenchmarkSpec(
        models={"tiny": tiny_qwen3_moe}, seq_len=16, flops_fn=moe_decoder_flops_per_token, count_on_device=True
    ),
    # Qwen3-MoE with its published weights and real text, so that the router balances the experts as in
    # training; FLOPs are counted on the devices, where the routing runs
    "qwen3_moe": BenchmarkSpec(
        models={
            "30b-a3b": HFModel(
                QWEN3_MOE,
                QWEN3_MOE_REVISION,
                "transformers.Qwen3MoeForCausalLM",
                config_overrides={
                    "attn_implementation": "sdpa",
                    **({"experts_implementation": "grouped_mm"} if hasattr(torch, "_grouped_mm") else {}),
                    "use_cache": False,
                },
            )
        },
        seq_len=4096,
        batch_fn=PackedText(tokenizer=QWEN3_MOE, tokenizer_revision=QWEN3_MOE_REVISION, **FINEWEB_EDU),
        flops_fn=moe_decoder_flops_per_token,
        implementations={"colossalai_moe": use_colossalai_moe},
        count_on_device=True,
    ),
    # the Wan2.2-TI2V-5B diffusion transformer on latents; no FLOPs formula yet
    "wan2_2_ti2v": BenchmarkSpec(
        models={
            "5b": HFModel(WAN22_TI2V, WAN22_TI2V_REVISION, "diffusers.WanTransformer3DModel", subfolder="transformer")
        },
        seq_len=WAN22_TI2V_480P.tokens,
        batch_fn=WAN22_TI2V_480P,
        tokens_fn=LatentTokens(WAN22_TI2V_480P.patch),
        loss_fn=flow_matching_loss,
        searchable=("micro_batch",),
    ),
}
