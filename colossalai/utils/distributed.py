"""Distributed worker cleanup usable from installed examples and tests."""

import torch
import torch.distributed as dist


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
    backend = None
    if dist.get_backend(group) == "gloo":
        # Do not retain WORLD itself: the generic holder must be released before
        # the Gloo Python holder below, or the pending-callback deadlock returns.
        backend = (dist.group.WORLD if group is None else group)._get_backend(torch.device("cpu"))
    try:
        dist.destroy_process_group(group)
    finally:
        del backend
