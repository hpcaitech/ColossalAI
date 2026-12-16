"""Distributed worker cleanup usable from installed examples and tests."""

import gc

import torch
import torch.distributed as dist


def _collect_gloo_backends(group):
    """Retain Gloo backends without retaining their generic process groups."""
    backends = []
    seen = set()

    def add_backend(backend):
        if backend is not None and id(backend) not in seen:
            seen.add(id(backend))
            backends.append(backend)

    if dist.get_backend(group) == "gloo":
        add_backend((dist.group.WORLD if group is None else group)._get_backend(torch.device("cpu")))
    if group is None or group is dist.group.WORLD:
        world = getattr(getattr(dist, "distributed_c10d", None), "_world", None)
        pg_map = getattr(world, "pg_map", None)
        if pg_map:
            for backend in [
                pg._get_backend(torch.device("cpu"))
                for pg, (backend_name, _) in pg_map.items()
                if backend_name == "gloo"
            ]:
                add_backend(backend)
    return backends


def destroy_worker_process_group(group=None):
    """Destroy the default process group, or only the supplied subgroup.

    Keep Gloo's Python owner alive during generic process-group cleanup. On
    PyTorch 2.5 its destructor releases the GIL, allowing pending Python
    callbacks to finish instead of deadlocking with the generic destructor.

    Uninitialized workers and non-member ranks are no-ops. No barrier is added:
    a worker exiting after an error must not wait for a failed peer. Explicit
    subgroups retain PyTorch's lifetime semantics; callers must finish their
    asynchronous work before destroying a subgroup they still reference.
    """
    if not dist.is_initialized() or group == dist.GroupMember.NON_GROUP_MEMBER:
        return
    backends = _collect_gloo_backends(group)
    try:
        dist.destroy_process_group(group)
    finally:
        if backends:
            # Collect cyclic generic holders while their Gloo backends remain alive.
            gc.collect()
        del backends
