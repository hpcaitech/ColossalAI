"""Native DiffusionGemma DP preparation; shared expert replacement is pending 2C3.

Reuse Gemma's TP=1/native-kernel guards. Keep HF attention, cache, shared
Parameters and experts intact; this policy makes no grouped-GEMM claim.
"""

from .gemma4 import Gemma4Policy


class DiffusionGemmaPolicy(Gemma4Policy):
    def preprocess(self):
        if self.shard_config.ep_group is not None:
            raise NotImplementedError("DiffusionGemma preparation supports data parallelism with EP=1 only")
        return self.model
