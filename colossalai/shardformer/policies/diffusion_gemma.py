"""DP-only DiffusionGemma: native attention/cache and merged shared Gemma experts."""

from .gemma4 import Gemma4Policy


class DiffusionGemmaPolicy(Gemma4Policy):
    def preprocess(self):
        if self.shard_config.ep_group is not None:
            raise NotImplementedError("DiffusionGemma preparation supports data parallelism with EP=1 only")
        from ..modeling.diffusion_gemma import replace_diffusion_gemma_experts

        replace_diffusion_gemma_experts(self.model)
        return self.model
