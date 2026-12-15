"""Split the 1.2 coverage sampler into per-rank accumulation microbatches."""

from itertools import islice


def gradient_order_from_template(params, template):
    """Apply the 1.2 release's shape-aware order, including new heads."""
    names = template["parameters"]
    if template.get("version") != "cloudrobo_wm.gradient_order.v1" or len(set(names)) != len(names):
        raise ValueError("Invalid official gradient-order template")
    shared = [name for name in names if name in params and template["shapes"][name] == list(params[name].shape)]
    shared_set = set(shared)
    return [name for name in reversed(params) if name not in shared_set] + shared


class AccumulatingRankBatchSampler:
    def __init__(self, sampler, rank, world, microbatch, accumulation):
        if not (0 <= rank < world and microbatch > 0 and accumulation > 0):
            raise ValueError("Invalid rank or batch configuration")
        if sampler.quantum != world * microbatch * accumulation:
            raise ValueError("Sampler quantum does not match the optimizer batch")
        self.sampler, self.rank, self.world = sampler, rank, world
        self.microbatch, self.accumulation = microbatch, accumulation

    def __iter__(self):
        source = iter(self.sampler)
        width = self.world * self.microbatch
        while True:
            # Every rank advances the same global sampling stream, selecting its
            # own slice. Committing is deferred until the optimizer update.
            rows = list(islice(source, width))
            if not rows:
                return
            if len(rows) != width:
                raise ValueError("Epoch ended inside a distributed microbatch")
            start = self.rank * self.microbatch
            yield rows[start : start + self.microbatch]

    def __len__(self):
        end = (self.sampler.epoch + 1) * self.sampler.samples_per_epoch
        return max(0, (end - self.sampler.committed["position"]) // (self.world * self.microbatch))
