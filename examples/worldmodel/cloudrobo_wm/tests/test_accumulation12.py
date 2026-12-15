from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from colossalai.utils.distributed import destroy_worker_process_group
from examples.worldmodel.cloudrobo_wm.accumulation12 import GlobalCountReplay


def _parts(parameter, batch):
    (a, mask_a), (b, mask_b) = batch
    return tuple(((parameter * values * mask).sum(), mask.sum().float()) for values, mask in ((a, mask_a), (b, mask_b)))


def test_distinct_global_denominators_match_full_batch_loss_and_gradient():
    batches = [
        ((torch.tensor([1.0, 2.0]), torch.tensor([1.0, 0.0])), (torch.tensor([3.0, 4.0]), torch.tensor([1.0, 1.0]))),
        ((torch.tensor([5.0, 7.0]), torch.tensor([1.0, 1.0])), (torch.tensor([8.0, 9.0]), torch.tensor([0.0, 0.0]))),
    ]
    parameter = torch.tensor(2.0, requires_grad=True)
    module = SimpleNamespace(reduce_loss_statistics=lambda *a: None)
    with GlobalCountReplay(module, 2) as replay:
        replay.start_probe()
        for batch in batches:
            replay.next_probe()
            module.reduce_loss_statistics(_parts(parameter.detach(), batch))
        replay.finish_probe()
        observed = 0.0
        for index, batch in enumerate(batches):
            replay.next_replay(index)
            losses, _ = module.reduce_loss_statistics(_parts(parameter, batch))
            replay.finish_replay()
            loss = (losses[0] + losses[1]) / 2
            observed += float(loss.detach())
            loss.backward()
    reference = torch.tensor(2.0, requires_grad=True)
    expected = reference * ((1 + 5 + 7) / 3 + (3 + 4) / 2)
    expected.backward()
    torch.testing.assert_close(torch.tensor(observed), expected.detach())
    torch.testing.assert_close(parameter.grad, reference.grad)
    naive = 2 * (((1 + (5 + 7) / 2) / 2) + ((3 + 4) / 2) / 2)
    assert observed != naive


def test_replay_matches_official_reducer_on_concatenated_batch(monkeypatch):
    from pathlib import Path

    cloudrobo_wm = pytest.importorskip("cloudrobo_wm")

    monkeypatch.setenv(
        "CLOUDROBO_WM_ROBOTWIN_PROTOCOLS",
        str(Path(cloudrobo_wm.__file__).resolve().parents[2] / "configs/original_protocols.json"),
    )
    from cloudrobo_wm.posttrain.models.multisource_loss import reduce_loss_statistics as official

    batches = [
        ((torch.tensor([1.0, 2.0]), torch.tensor([1.0, 0.0])), (torch.tensor([3.0, 4.0]), torch.tensor([1.0, 1.0]))),
        ((torch.tensor([5.0, 7.0]), torch.tensor([1.0, 1.0])), (torch.tensor([8.0, 9.0]), torch.tensor([0.0, 0.0]))),
    ]
    module = SimpleNamespace(reduce_loss_statistics=official)
    parameter = torch.tensor(2.0, requires_grad=True)
    with GlobalCountReplay(module, 2) as replay:
        replay.start_probe()
        for batch in batches:
            replay.next_probe()
            module.reduce_loss_statistics(_parts(parameter.detach(), batch))
        replay.finish_probe()
        actual = 0
        for index, batch in enumerate(batches):
            replay.next_replay(index)
            losses, _ = module.reduce_loss_statistics(_parts(parameter, batch))
            replay.finish_replay()
            actual = actual + sum(losses) / 2
    reference = torch.tensor(2.0, requires_grad=True)
    combined = tuple(
        (
            sum(parts[i][0] for parts in [_parts(reference, b) for b in batches]),
            sum(parts[i][1] for parts in [_parts(reference, b) for b in batches]),
        )
        for i in range(2)
    )
    expected = sum(official(combined)[0])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, parameter)[0], torch.autograd.grad(expected, reference)[0])


def test_replay_count_mismatch_fails_closed():
    module = SimpleNamespace(reduce_loss_statistics=lambda *a: None)
    with GlobalCountReplay(module, 2) as replay:
        replay.start_probe()
        for _ in range(2):
            replay.next_probe()
            module.reduce_loss_statistics([(torch.tensor(0.0), torch.tensor(1.0))])
        replay.finish_probe()
        replay.next_replay(0)
        with pytest.raises(RuntimeError, match="counts differ"):
            module.reduce_loss_statistics([(torch.tensor(0.0), torch.tensor(0.0))])


def _distributed_worker(rank, init):
    try:
        dist.init_process_group("gloo", init_method=init, rank=rank, world_size=2)
        _distributed_worker_body(rank)
        dist.barrier()
    finally:
        destroy_worker_process_group()


def _distributed_worker_body(rank):
    # Counts per microbatch are 2 and 1 globally, not equal.
    xs = [float(rank + 1), float(rank + 3)]
    masks = [1.0, float(rank == 0)]
    module = SimpleNamespace(reduce_loss_statistics=lambda *a: None)
    parameter = torch.tensor(2.0, requires_grad=True)
    with GlobalCountReplay(module, 2) as replay:
        replay.start_probe()
        for x, mask in zip(xs, masks):
            replay.next_probe()
            module.reduce_loss_statistics([(torch.tensor(x * mask), torch.tensor(mask))])
        replay.finish_probe()
        for index, (x, mask) in enumerate(zip(xs, masks)):
            replay.next_replay(index)
            values, _ = module.reduce_loss_statistics([(parameter * x * mask, torch.tensor(mask))])
            replay.finish_replay()
            (values[0] / 2).backward()
    dist.all_reduce(parameter.grad)
    parameter.grad /= 2
    torch.testing.assert_close(parameter.grad, torch.tensor(2.0))  # (1 + 2 + 3) / 3


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo required")
def test_global_counts_cover_ranks_and_microbatches(tmp_path):
    mp.spawn(_distributed_worker, args=((tmp_path / "counts").as_uri(),), nprocs=2)
