"""Shared configuration and accounting helpers for Cosmos 3 example entry points."""

from __future__ import annotations

import contextlib
import multiprocessing
import random
import socket

import torch
import torch.distributed as dist


def visit_seed(base_seed: int, epoch: int, index: int) -> int:
    """A stable seed for one visit to one sample, independent of which worker drew it.

    splitmix64 over the three inputs.  The point is that the augmentation becomes a property of
    ``(seed, epoch, index)`` rather than of worker scheduling: a resumed run draws the same samples
    in the same order, so it must also draw the same augmentation for each of them.
    """
    mask = (1 << 64) - 1
    value = (int(base_seed) * 0x9E3779B97F4A7C15 + int(epoch) * 0xBF58476D1CE4E5B9 + int(index)) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    value ^= value >> 31
    return value % (1 << 63)


def split_visit_index(idx: int | tuple[int, int]) -> tuple[int, int | None]:
    """Split a sampler index that may carry its own epoch into ``(index, epoch)``.

    A sampler that reads the epoch as it emits the index pins the visit to the epoch that index
    belongs to.  One that emits a bare index leaves the epoch to the shared value, which is the
    previous behaviour and what any sampler outside this example still gets.
    """
    if isinstance(idx, tuple):
        if len(idx) != 2 or any(type(value) is not int or value < 0 for value in idx):
            raise ValueError("a visit must be a (nonnegative index, nonnegative epoch) pair")
        return idx
    return int(idx), None


class VisitRandomness:
    """Per-visit seeding that survives ``DataLoader`` workers.

    A worker's RNG cannot be read or restored, so a dataset that lets the transforms draw from it
    replays different augmentations after a resume.  This object instead derives a seed from
    ``(seed, epoch, index)`` and pins the CPU streams to it for the duration of one visit.  The shared
    value below is the fallback epoch, for a sampler that emits a bare index.  It cannot be the only
    source: workers outlive an epoch under ``persistent_workers`` and prefetch across the boundary, so a
    worker reading it in ``__getitem__`` reads whatever epoch happens to be current when it runs rather
    than the one its index belongs to.  A sampler that emits ``(index, epoch)`` pins the visit instead.
    """

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self._epoch = multiprocessing.Value("q", 0, lock=False)

    def set_epoch(self, epoch: int) -> None:
        self._epoch.value = int(epoch)

    @property
    def epoch(self) -> int:
        return int(self._epoch.value)

    def seed_for(self, index: int) -> int:
        return visit_seed(self.seed, self.epoch, int(index))

    @staticmethod
    @contextlib.contextmanager
    def seeded(seed: int):
        """Pin the CPU torch and Python streams to ``seed``, then put them back."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            state = random.getstate()
            random.seed(int(seed))
            try:
                yield
            finally:
                random.setstate(state)


def resolve_attention_backend(requested: str, device_type: str) -> str:
    """Resolve attention independently of the accelerator and communication backend.

    ``auto`` keeps the ``ColoAttention`` dispatch on CUDA and NPU, where it selects FA3, FA2 or SDPA in registry
    order, or the NPU fusion backend. On CPU it resolves to the ``naive`` reference because no fused adapter is
    available there. Explicit ``fa2``/``fa3``/``cuda`` require CUDA; ``npu`` requires an Ascend device. An
    unavailable adapter must raise instead of changing the training kernel.
    """
    allowed = ("auto", "naive", "npu", "cuda", "fa2", "fa3", "sdpa")
    if requested not in allowed:
        raise ValueError(f"Unknown attention backend {requested!r}; expected one of {allowed}")
    if requested == "auto":
        return "auto" if device_type in ("npu", "cuda") else "naive"
    if requested in ("cuda", "fa2", "fa3") and device_type != "cuda":
        raise ValueError(f"Attention backend {requested!r} requires a CUDA device, got {device_type!r}")
    if requested == "npu" and device_type != "npu":
        raise ValueError(f"Attention backend 'npu' requires an Ascend device, got {device_type!r}")
    return requested


def resolve_compile_backend(requested: str, device_type: str) -> str:
    if requested == "auto":
        return "npugraph_ex" if device_type == "npu" else "inductor"
    if requested == "npugraph_ex" and device_type != "npu":
        raise ValueError("The npugraph_ex compiler requires an NPU")
    if requested not in ("npugraph_ex", "inductor"):
        raise ValueError(f"Unknown compiler backend {requested!r}")
    return requested


def parallel_topology(plugin, extra=None) -> list[dict]:
    """Record logical groups and their actual hosts once, at startup.

    HSDP groups follow rank order. A shard group fits on one host only when the launcher
    assigned ranks that way; recording hosts makes that assumption observable.

    ``extra`` lets the caller add per-rank facts (local rank, device index, pid) without a second all-gather.
    """
    groups = {}
    for name in ("dp_group", "sp_group", "mixed_dp_group", "shard_group", "replica_group"):
        group = getattr(plugin, name, None)
        groups[name] = None if group is None else dist.get_process_group_ranks(group)
    local = {"rank": dist.get_rank(), "hostname": socket.gethostname(), "groups": groups}
    if extra:
        local.update(extra)
    rows = [None] * dist.get_world_size()
    dist.all_gather_object(rows, local)
    return rows


class AccumulationWindow:
    """Average modality metrics by sample and retain the optimizer's mean objective over microsteps."""

    def __init__(self, count_samples: bool = True):
        self.count_samples = count_samples
        self.samples = self.ar_tokens = self.dm_tokens = self.microsteps = 0
        self.group_samples = self.group_ar_tokens = self.group_dm_tokens = 0
        self.metric_samples = 0
        self.wait_ms = 0.0
        self.loss_sum = None
        self.component_names = ()

    def add(self, samples: int, meta, loss, components: dict, wait_ms: float = 0.0):
        self.microsteps += 1
        self.group_samples += samples
        self.group_ar_tokens += meta.total_ar_tokens
        self.group_dm_tokens += meta.total_dm_tokens
        if self.count_samples:
            self.samples += samples
            self.ar_tokens += meta.total_ar_tokens
            self.dm_tokens += meta.total_dm_tokens
        self.wait_ms += wait_ms
        names = tuple(components)
        if self.microsteps > 1 and names != self.component_names:
            raise ValueError("Loss components changed inside an accumulation window")
        self.component_names = names
        self.metric_samples += samples
        values = torch.stack([loss.detach(), *(components[name].detach() * samples for name in names)])
        self.loss_sum = values if self.loss_sum is None else self.loss_sum + values

    def loss_values(self) -> dict[str, float]:
        if self.microsteps == 0:
            raise ValueError("Cannot report an empty accumulation window")
        values = self.loss_sum.tolist()
        components = dict(zip(self.component_names, (value / self.metric_samples for value in values[1:])))
        objective = values[0] / self.microsteps
        return {"total": objective, **components, "objective": objective}


def shutdown_dataloader(iterator) -> None:
    shutdown = getattr(iterator, "_shutdown_workers", None)
    if shutdown is not None:
        shutdown()
