r"""Qwen3.5-MoE policy for data parallel training (TP=1).

The trunk is kept as transformers builds it: the dense family's hybrid stack, a sparse top-k block per layer
whose router logits reach the auxiliary loss through a recorder keyed on the router class, and the
linear-attention kernel selected inside transformers. No tensor or sequence parallelism, no pipeline
parallelism, and no expert parallelism, which is refused rather than accepted and ignored.

Nothing is replaced by default: the model stays as transformers built it, which is what the numerics tests
compare against. ``extra_kwargs={"fused_experts": True}`` opts in to one replacement: each sparse block's
``Qwen3_5MoeExperts`` becomes the shared grouped-matmul layer at ``ep_size == 1`` (see
``..modeling.qwen3_5_moe``). Set ``moe_backend="npu"`` with ``fused_experts=True`` to use the shared NPU backend.
The parameter names and Parameter objects stay the native ones.
"""

from colossalai.moe._npu_combine import NPU_HF_EAGER_MAX_TOP_K

from .base_policy import Policy, SubModuleReplacementDescription


def _ep_group_size(group):
    """Ranks in ``group``, or ``None`` when ``torch.distributed`` is not initialised and cannot be asked."""
    import torch.distributed as dist

    if not dist.is_initialized():
        return None
    try:
        return dist.get_world_size(group)
    except Exception:
        return None


class Qwen3_5MoePolicy(Policy):
    def __init__(self) -> None:
        super().__init__()
        import transformers
        from packaging.version import Version

        assert Version(transformers.__version__) >= Version(
            "5.17.0"
        ), "The Qwen3.5-MoE model should run on a transformers version of 5.17.0 or higher."

    def config_sanity_check(self):
        config = self.shard_config
        if config.tensor_parallel_size != 1 or config.enable_sequence_parallelism or self.pipeline_stage_manager:
            raise NotImplementedError("Qwen3.5-MoE currently supports data parallelism with TP=1 and no pipeline only")
        # a wider group would be accepted and ignored: every rank would keep every expert and the step would
        # complete with the gradients reduced over the wrong group
        if config.ep_group is not None and _ep_group_size(config.ep_group) != 1:
            raise NotImplementedError(
                "Qwen3.5-MoE has no expert-parallel replacement, so an ep_group of more than one rank would be "
                "accepted and ignored. Use ep_size=1, or a data-parallel plugin"
            )
        extra_kwargs = config.extra_kwargs
        unknown = sorted(set(extra_kwargs) - {"fused_experts", "moe_backend"})
        if unknown:
            raise NotImplementedError(f"Qwen3.5-MoE supports only fused_experts and moe_backend, got {unknown}")
        backend = extra_kwargs.get("moe_backend", "torch")
        if backend not in ("torch", "npu"):
            raise ValueError(f"Unsupported MoE backend {backend!r}; expected 'torch' or 'npu'")
        if backend == "npu" and not extra_kwargs.get("fused_experts", False):
            raise ValueError("Qwen3.5-MoE requires fused_experts=True to use moe_backend='npu'")
        inert = ("enable_flash_attention", "enable_fused_normalization", "enable_jit_fused", "fp8_communication")
        requested = [name for name in inert if getattr(config, name)]
        if config.gradient_checkpoint_config is not None:
            requested.append("gradient_checkpoint_config")
        if requested:
            raise NotImplementedError(
                f"Qwen3.5-MoE has no replacement for {', '.join(requested)}; use the native kernels with HF "
                "non-reentrant gradient checkpointing. Qwen3.5 RMSNorm is unit-offset, so a fused normalization "
                "would be wrong here rather than merely inert"
            )

    def preprocess(self):
        # the nested text config for the conditional-generation class: num_experts is not on the outer config
        config = getattr(self.model.config, "text_config", self.model.config)
        if config.num_experts_per_tok > config.num_experts:
            raise ValueError(
                f"num_experts_per_tok ({config.num_experts_per_tok}) must not exceed num_experts "
                f"({config.num_experts}); the router's topk would fail inside the model"
            )
        if self.shard_config.extra_kwargs.get("moe_backend") == "npu":
            if not 1 <= config.num_experts_per_tok <= NPU_HF_EAGER_MAX_TOP_K:
                raise ValueError(f"Qwen3.5-MoE NPU hf_eager combine supports top-k in [1, {NPU_HF_EAGER_MAX_TOP_K}]")
        # an unknown layer type builds neither mixer, so the layer silently skips it instead of failing
        unknown = sorted(set(config.layer_types or ()) - {"linear_attention", "full_attention"})
        if unknown:
            raise NotImplementedError(f"Qwen3.5-MoE layer types {unknown} have no decoder block in transformers")
        return self.model

    def module_policy(self):
        policy = {}
        if self.shard_config.extra_kwargs.get("fused_experts", False):
            from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDecoderLayer

            from ..modeling.qwen3_5_moe import Qwen3_5MoeFusedExperts

            # the experts only: replacing the router would break the OutputRecorder that carries its logits to
            # the auxiliary loss, and the shared expert is a dense MLP with nothing to group
            self.append_or_create_submodule_replacement(
                description=SubModuleReplacementDescription(
                    suffix="mlp.experts",
                    target_module=Qwen3_5MoeFusedExperts,
                    kwargs={
                        "ep_group": self.shard_config.ep_group,
                        "backend": self.shard_config.extra_kwargs.get("moe_backend", "torch"),
                    },
                ),
                policy=policy,
                target_key=Qwen3_5MoeDecoderLayer,
            )
        return policy

    def postprocess(self):
        return self.model


class Qwen3_5MoeTextModelPolicy(Qwen3_5MoePolicy):
    pass


class Qwen3_5MoeForCausalLMPolicy(Qwen3_5MoePolicy):
    pass


class Qwen3_5MoeForConditionalGenerationPolicy(Qwen3_5MoePolicy):
    pass
