r"""Native Qwen3.5 dense policy for data parallel training (TP=1).

Every native module is kept: a decoder layer alternates a gated delta net (``linear_attn``) with gated full
attention (``self_attn``), RMSNorm is unit-offset, and the linear-attention kernel is selected inside
transformers. No fused kernels, tensor/sequence parallelism or pipeline parallelism.
"""

from .base_policy import Policy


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
        return self.model

    def module_policy(self):
        return {}

    def postprocess(self):
        return self.model


class Qwen3_5TextModelPolicy(Qwen3_5Policy):
    pass


class Qwen3_5ForCausalLMPolicy(Qwen3_5Policy):
    pass


class Qwen3_5ForConditionalGenerationPolicy(Qwen3_5Policy):
    pass
