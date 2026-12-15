"""Samplers that can resume partway through an epoch.

Resuming at an optimizer step must not re-decode the samples that step already consumed.
``DistributedSampler`` yields a deterministic list of indices, so slicing that list by whole
batches skips the consumed work without touching ``Dataset.__getitem__``.  The slice is taken
from this rank's own stream, so the per-rank assignment -- and therefore the global batch --
is unchanged.
"""

from __future__ import annotations

import torch


class ResumeDistributedSampler(torch.utils.data.DistributedSampler):
    """``DistributedSampler`` that drops the first ``start_batch`` batches of the epoch.

    A dataset that exposes ``set_visit_epoch`` receives ``(index, epoch)`` pairs instead of bare
    indices, so that the epoch a sample belongs to cannot be read after a prefetching worker has
    already moved on.  Such a dataset must accept the pair; the ones in this example do, through
    ``runtime.split_visit_index``.
    """

    def __init__(self, *args, start_batch: int = 0, batch_size: int = 1, start_epoch: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.start_batch = int(start_batch)
        self.batch_size = int(batch_size)
        if int(start_epoch) != self.epoch:
            self.epoch = int(start_epoch)
        # Only a dataset that seeds per visit has any use for the epoch, and exposing ``set_visit_epoch``
        # is how it says so -- the same probe ``_sync_dataset_epoch`` makes.  Everything else, a plain
        # sequence included, keeps receiving bare indices, so the sampler stays usable as the general
        # ``DistributedSampler`` it subclasses.
        self._carries_visit_epoch = callable(getattr(self.dataset, "set_visit_epoch", None))
        self._sync_dataset_epoch()

    def _sync_dataset_epoch(self) -> None:
        """The dataset seeds each visit's augmentation from the epoch; workers read it from a shared value."""
        setter = getattr(self.dataset, "set_visit_epoch", None)
        if callable(setter):
            setter(self.epoch)

    def set_epoch(self, epoch: int) -> None:
        if epoch != self.epoch:
            # A new epoch starts at its first batch, whatever the resumed epoch did. Setting the
            # same epoch again (the resume path) must keep the offset.
            self.start_batch = 0
        super().set_epoch(epoch)
        self._sync_dataset_epoch()

    def __iter__(self):
        indices = list(super().__iter__())
        tail = indices[self.start_batch * self.batch_size :]
        if not self._carries_visit_epoch:
            return iter(tail)
        # The epoch is read here, where the index is emitted, and travels with it.  Reading it inside
        # ``Dataset.__getitem__`` instead gives the epoch that is current when the worker runs: under
        # ``persistent_workers`` a worker outlives the epoch and prefetches across the boundary, so the
        # first batches of a new epoch are built with the previous epoch's seeds and the tail of the old
        # one with the new epoch's.  Datasets in this example unwrap the pair with ``split_visit_index``;
        # the shared value is still kept in step, for anything that reads it directly.
        epoch = int(self.epoch)
        return iter((index, epoch) for index in tail)
