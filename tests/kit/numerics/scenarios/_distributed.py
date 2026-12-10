"""The default process group owned by a spawned numerical worker: create it, and release it on the way out."""

import functools
from contextlib import contextmanager
from typing import Callable, Iterator

import torch.distributed as dist

import colossalai
from colossalai.utils.distributed import destroy_worker_process_group


@contextmanager
def worker_process_group(rank: int, world_size: int, port: int) -> Iterator[None]:
    """Launch ColossalAI on ``localhost:port`` for a spawned worker and release its group when the block exits.

    A worker that finished passes a barrier first, so no rank tears down the shared transport while a peer still uses
    it. A worker that failed skips it: a failing peer may never reach a collective. Either way the group is released by
    :func:`destroy_worker_process_group`, and an error propagates unchanged.
    """
    try:
        colossalai.launch(rank=rank, world_size=world_size, host="localhost", port=port)
        yield
        dist.barrier()
    finally:
        destroy_worker_process_group()


def worker(fn: Callable) -> Callable:
    """Run a ``spawn`` target ``fn(rank, world_size, port, **kwargs)`` inside :func:`worker_process_group`.

    The wrapper keeps ``fn``'s name, so a module-level worker stays picklable for ``spawn``.
    """

    @functools.wraps(fn)
    def run(rank: int, world_size: int, port: int, **kwargs):
        with worker_process_group(rank, world_size, port):
            return fn(rank, world_size, port, **kwargs)

    return run
