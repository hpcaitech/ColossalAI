from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from colossalai.shardformer.layer.ulysses import head_to_sequence, sequence_to_head


def _check_ulysses(rank, store):
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=25))
    try:
        for batched in (False, True):
            full = torch.arange(96, dtype=torch.float32).reshape(2, 6, 4, 2)
            if not batched:
                full = full[0]
            local = full.chunk(2, dim=-3)[rank].contiguous().requires_grad_()
            head_shard = sequence_to_head(local, dist.group.WORLD, 2)
            torch.testing.assert_close(head_shard, full.chunk(2, dim=-2)[rank])
            restored = head_to_sequence(head_shard, dist.group.WORLD, 2)
            torch.testing.assert_close(restored, local)
            restored.square().sum().backward()
            torch.testing.assert_close(local.grad, 2 * local)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required for the Ulysses exchange test")
def test_sequence_head_exchange_keeps_samples_and_gradients_aligned(tmp_path):
    mp.spawn(_check_ulysses, args=((tmp_path / "store").as_uri(),), nprocs=2)
