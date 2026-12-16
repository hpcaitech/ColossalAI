r"""Qwen3.5 dense policy for data parallel training (TP=1).

By default every native module is kept: a decoder layer alternates a gated delta net (``linear_attn``) with gated full
attention (``self_attn``), RMSNorm is unit-offset, and the linear-attention kernel is selected inside
transformers. No tensor/sequence parallelism or pipeline parallelism.

``extra_kwargs={"fused_gdn": True}`` opts into full-sequence CUDA text training with FLA 0.6.0.
This replaces only the linear attention modules, disables the KV cache and freezes the vision tower.
Build the optimizer after applying the policy.
"""

import inspect
from functools import wraps

from .base_policy import ModulePolicyDescription, Policy, SubModuleReplacementDescription


def _text_training_forward(native_forward):
    signature = inspect.signature(native_forward)

    @wraps(native_forward)
    def forward(self, *args, **kwargs):
        # Check positional input as well as forwarded Transformer keyword arguments.
        arguments = signature.bind(self, *args, **kwargs).arguments
        arguments.update(kwargs)
        if arguments.get("use_cache") or arguments.get("past_key_values") is not None:
            raise NotImplementedError("Fused Qwen3.5 supports full-sequence training only. Set use_cache=False")
        for key in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw", "mm_token_type_ids"):
            if arguments.get(key) is not None:
                raise NotImplementedError("Fused Qwen3.5 supports text-only inputs")
        for key in ("cu_seq_lens_q", "cu_seq_lens_k", "cu_seqlens"):
            if arguments.get(key) is not None:
                raise NotImplementedError("Fused Qwen3.5 does not support packed sequences")
        return native_forward(self, *args, **kwargs)

    return forward


class Qwen3_5Policy(Policy):
    def __init__(self) -> None:
        super().__init__()
        import transformers
        from packaging.version import Version

        assert Version(transformers.__version__) >= Version(
            "5.17.0"
        ), "The Qwen3.5 model should run on a transformers version of 5.17.0 or higher."

    def config_sanity_check(self):
        config = self.shard_config
        self.fused_gdn = config.extra_kwargs.get("fused_gdn", False)
        if not isinstance(self.fused_gdn, bool):
            raise TypeError("fused_gdn must be a boolean")
        if self.fused_gdn and config.expert_parallel_size != 1:
            raise NotImplementedError("Fused Qwen3.5 supports data parallelism only")
        if config.tensor_parallel_size != 1 or config.enable_sequence_parallelism or self.pipeline_stage_manager:
            raise NotImplementedError("Qwen3.5 currently supports data parallelism with TP=1 and no pipeline only")
        if (
            any(
                getattr(config, name)
                for name in (
                    "enable_flash_attention",
                    "enable_fused_normalization",
                    "enable_jit_fused",
                    "fp8_communication",
                )
            )
            or config.gradient_checkpoint_config is not None
        ):
            raise NotImplementedError("Use native Qwen3.5 kernels and HF non-reentrant gradient checkpointing")

    def preprocess(self):
        self.tie_weight = self.tie_weight_check()
        self.origin_attn_implement = self.model.config._attn_implementation
        # an unknown layer type builds neither mixer, so the layer silently skips it instead of failing
        text_config = getattr(self.model.config, "text_config", self.model.config)
        unknown = sorted(set(text_config.layer_types or ()) - {"linear_attention", "full_attention"})
        if unknown:
            raise NotImplementedError(f"Qwen3.5 layer types {unknown} have no decoder block in transformers")
        if self.fused_gdn:
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

            from ..layer.gated_delta_net import _load_fla_kernel

            # Fail before mutating the caller's model if the optional dependency is missing.
            _load_fla_kernel()
            self.model.config.use_cache = False
            text_config.use_cache = False
            for module in self.model.modules():
                if isinstance(module, Qwen3_5VisionModel):
                    module.requires_grad_(False)
        return self.model

    def module_policy(self):
        if not self.fused_gdn:
            return {}

        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5DecoderLayer,
            Qwen3_5ForCausalLM,
            Qwen3_5ForConditionalGeneration,
            Qwen3_5Model,
            Qwen3_5TextModel,
        )

        from ..layer import FusedGatedDeltaNet

        policy = {}
        # A booster may apply the policy again. Reuse an already converted stack only
        # when all its linear layers have the same Qwen precision settings.
        layers = [
            m.linear_attn
            for m in self.model.modules()
            if isinstance(m, Qwen3_5DecoderLayer) and getattr(m, "linear_attn", None) is not None
        ]
        if any(isinstance(layer, FusedGatedDeltaNet) for layer in layers):
            if not all(isinstance(layer, FusedGatedDeltaNet) and layer.force_fp32_core for layer in layers):
                raise ValueError("Qwen3.5 has a partially fused or incompatible Gated DeltaNet stack")
        else:
            policy[Qwen3_5DecoderLayer] = ModulePolicyDescription(
                sub_module_replacement=[
                    SubModuleReplacementDescription(
                        "linear_attn", FusedGatedDeltaNet, kwargs={"force_fp32_core": True}, ignore_if_not_exist=True
                    )
                ]
            )
        for cls in (Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration, Qwen3_5Model, Qwen3_5TextModel):
            policy[cls] = ModulePolicyDescription(method_replacement={"forward": _text_training_forward(cls.forward)})
        return policy

    def postprocess(self):
        return self.model


class Qwen3_5TextModelPolicy(Qwen3_5Policy):
    pass


class Qwen3_5ForCausalLMPolicy(Qwen3_5Policy):
    pass


class Qwen3_5ForConditionalGenerationPolicy(Qwen3_5Policy):
    pass
