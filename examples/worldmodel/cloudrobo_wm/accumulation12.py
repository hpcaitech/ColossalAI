"""Experimental exact valid-count normalization for bounded accumulation.

The official reducer emits one independently normalized loss per part. Probe
the same microbatches first, then substitute update-wide counts per part during
the differentiable replay. Official diagnostics retain microbatch semantics.
"""

import random

import numpy as np
import torch
import torch.distributed as dist


def snapshot_rng():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.npu.get_rng_state())


def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    torch.npu.set_rng_state(state[3])


def same_rng(a, b):
    return (
        a[0] == b[0]
        and a[1][0] == b[1][0]
        and np.array_equal(a[1][1], b[1][1])
        and a[1][2:] == b[1][2:]
        and torch.equal(a[2], b[2])
        and torch.equal(a[3], b[3])
    )


class GlobalCountReplay:
    def __init__(self, module, accumulation):
        self.module, self.accumulation = module, accumulation
        self.original = module.reduce_loss_statistics
        self.mode = "inactive"
        self.records = []
        self.index = 0
        self.slot = 0
        self.totals = None

    def __enter__(self):
        self.module.reduce_loss_statistics = self.reduce
        return self

    def __exit__(self, *args):
        self.module.reduce_loss_statistics = self.original

    def start_probe(self):
        self.records = []
        self.mode = "probe"

    def next_probe(self):
        self.records.append([])

    def finish_probe(self):
        if len(self.records) != self.accumulation or not self.records[0]:
            raise RuntimeError("Incomplete valid-count probe")
        shape = [tuple(x.shape) for x in self.records[0]]
        if any([tuple(x.shape) for x in record] != shape for record in self.records):
            raise RuntimeError("Loss reducer invocation layout differs across microbatches")
        self.totals = [torch.stack([r[i] for r in self.records]).sum(0) for i in range(len(shape))]
        self.mode = "replay"

    def next_replay(self, index):
        self.index, self.slot = index, 0

    def finish_replay(self):
        if self.slot != len(self.records[self.index]):
            raise RuntimeError("Replay skipped a valid-count reducer invocation")

    def reduce(self, parts, diagnostics=None):
        if self.mode not in ("probe", "replay"):
            return self.original(parts, diagnostics)
        parts = tuple(parts)
        counts = torch.stack([count for _, count in parts])
        packed = counts if diagnostics is None else torch.cat((counts, diagnostics.detach().flatten()))
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        if world > 1:
            dist.all_reduce(packed)
        counts = packed[: len(parts)]
        if self.mode == "probe":
            self.records[-1].append(counts.detach().clone())
            denominators = counts
            scale = world
        else:
            if self.slot >= len(self.records[self.index]) or not torch.equal(
                counts, self.records[self.index][self.slot]
            ):
                raise RuntimeError("Replay valid counts differ from the probe; refusing optimizer update")
            denominators = self.totals[self.slot]
            self.slot += 1
            # The trainer divides loss by accumulation before backward.
            scale = world * self.accumulation
        losses = tuple(total * scale / count.clamp_min(1) for (total, _), count in zip(parts, denominators))
        return losses, packed[len(parts) :]
