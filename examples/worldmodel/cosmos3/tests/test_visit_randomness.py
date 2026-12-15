"""Per-visit seeding: ``(seed, epoch, index)`` decides the draw, not which worker fetched the sample."""

from __future__ import annotations

import random

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from examples.worldmodel.cosmos3.resume_sampler import ResumeDistributedSampler
from examples.worldmodel.cosmos3.runtime import VisitRandomness, split_visit_index, visit_seed


def test_visit_seed_is_stable_and_spread():
    assert visit_seed(1, 0, 7) == visit_seed(1, 0, 7)
    assert len({visit_seed(1, 0, index) for index in range(1000)}) == 1000
    assert visit_seed(1, 1, 7) != visit_seed(1, 0, 7)
    assert visit_seed(2, 0, 7) != visit_seed(1, 0, 7)
    assert 0 <= visit_seed(1, 0, 7) < 2**63


def test_seeded_pins_both_streams_and_puts_them_back():
    torch.manual_seed(1234)
    random.seed(1234)
    torch.rand(3)
    random.random()  # the enclosing stream advances
    with VisitRandomness.seeded(99):
        inside = (torch.rand(3), random.random())
    after = (torch.rand(3), random.random())

    # The enclosing stream continues as if the visit had not consumed anything.
    torch.manual_seed(1234)
    random.seed(1234)
    torch.rand(3)
    random.random()
    reference = (torch.rand(3), random.random())
    torch.testing.assert_close(after[0], reference[0], rtol=0, atol=0)
    assert after[1] == reference[1]

    # And the visit itself is repeatable.
    with VisitRandomness.seeded(99):
        again = (torch.rand(3), random.random())
    torch.testing.assert_close(inside[0], again[0], rtol=0, atol=0)
    assert inside[1] == again[1]


class _Toy(Dataset):
    """Stands in for the real readers: each visit is two draws from the process streams."""

    def __init__(self, seed: int) -> None:
        self.visit = VisitRandomness(seed)

    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int | tuple[int, int]):
        index, epoch = split_visit_index(index)
        seed = self.visit.seed_for(index) if epoch is None else visit_seed(self.visit.seed, epoch, index)
        with VisitRandomness.seeded(seed):
            return torch.rand(4), random.random()

    def set_visit_epoch(self, epoch: int) -> None:
        self.visit.set_epoch(epoch)


def _expected_rows(base_seed: int, epoch: int):
    rows = []
    for index in range(8):
        with VisitRandomness.seeded(visit_seed(base_seed, epoch, index)):
            rows.append((torch.rand(4), random.random()))
    return rows


@pytest.mark.parametrize("workers", [0, 2])
def test_every_worker_draws_the_same_visit(workers):
    dataset = DataLoader(_Toy(seed=17), batch_size=1, shuffle=False, num_workers=workers, persistent_workers=False)
    got = [(tensor[0], value.item()) for tensor, value in dataset]
    expected_rows = _expected_rows(17, 0)
    for index, (tensor, value) in enumerate(got):
        expected_tensor, expected_value = expected_rows[index]
        torch.testing.assert_close(tensor, expected_tensor, rtol=0, atol=0)
        assert value == expected_value


def test_the_epoch_reaches_the_workers_through_the_sampler():
    dataset = _Toy(seed=17)
    sampler = ResumeDistributedSampler(dataset, num_replicas=1, rank=0, shuffle=False, batch_size=1, start_epoch=2)
    loader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=2)
    first = [tensor[0] for tensor, _ in loader]
    sampler.set_epoch(3)
    second = [tensor[0] for tensor, _ in loader]
    for index in range(8):
        torch.testing.assert_close(first[index], _expected_rows(17, 2)[index][0], rtol=0, atol=0)
        torch.testing.assert_close(second[index], _expected_rows(17, 3)[index][0], rtol=0, atol=0)


def test_split_visit_index_accepts_an_index_or_a_pair():
    assert split_visit_index(5) == (5, None)
    assert split_visit_index((5, 2)) == (5, 2)
    assert split_visit_index((0, 0)) == (0, 0)
    for bad in [(5,), (5, 2, 1), (5, -1), (-1, 2), (5, 2.0), ("5", 2), (True, 2)]:
        with pytest.raises(ValueError):
            split_visit_index(bad)


def test_the_index_carries_its_own_epoch_past_a_shared_value_change():
    """The failure this fixes: a prefetched index decoded after the shared epoch has moved on.

    Under ``persistent_workers`` a worker outlives the epoch and prefetches across the boundary, so a
    dataset that reads the shared value inside ``__getitem__`` seeds the first batches of a new epoch
    with the previous epoch's number and the tail of the old one with the new epoch's.  Taking the
    indices first and advancing the shared value before decoding reproduces that deterministically.
    """
    dataset = _Toy(seed=17)
    sampler = ResumeDistributedSampler(dataset, num_replicas=1, rank=0, shuffle=False, batch_size=1, start_epoch=2)
    indices = list(sampler)
    dataset.set_visit_epoch(3)
    for index, (tensor, _) in enumerate(dataset[item] for item in indices):
        torch.testing.assert_close(tensor, _expected_rows(17, 2)[index][0], rtol=0, atol=0)
    # A bare index still follows the shared value, which is now 3.
    for index in range(8):
        tensor, _ = dataset[index]
        torch.testing.assert_close(tensor, _expected_rows(17, 3)[index][0], rtol=0, atol=0)


class _EpochSink(Dataset):
    def __init__(self) -> None:
        self.epochs: list[int] = []

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int | tuple[int, int]) -> int:
        return split_visit_index(index)[0]

    def set_visit_epoch(self, epoch: int) -> None:
        self.epochs.append(epoch)


def test_the_sampler_pushes_its_epoch_into_the_dataset():
    dataset = _EpochSink()
    sampler = ResumeDistributedSampler(dataset, num_replicas=1, rank=0, shuffle=False, batch_size=1, start_epoch=3)
    assert dataset.epochs[-1] == 3
    sampler.set_epoch(4)
    assert dataset.epochs[-1] == 4
    sampler.set_epoch(4)
    assert dataset.epochs[-1] == 4
    assert sampler.start_batch == 0


def test_a_resumed_sampler_keeps_its_offset_and_still_syncs():
    dataset = _EpochSink()
    sampler = ResumeDistributedSampler(
        dataset, num_replicas=1, rank=0, shuffle=False, batch_size=2, start_epoch=2, start_batch=3
    )
    assert dataset.epochs[-1] == 2
    sampler.set_epoch(2)
    assert sampler.start_batch == 3
    assert dataset.epochs[-1] == 2
    sampler.set_epoch(5)
    assert sampler.start_batch == 0
    assert dataset.epochs[-1] == 5


def test_missing_droid_optional_dependencies_fail_at_use(monkeypatch, tmp_path):
    from examples.worldmodel.cosmos3 import droid_dataset

    dataset = object.__new__(droid_dataset.DroidActionPolicyDataset)
    missing_av = ImportError("av unavailable")
    monkeypatch.setattr(droid_dataset, "av", None)
    monkeypatch.setattr(droid_dataset, "AV_IMPORT_ERROR", missing_av)
    with pytest.raises(RuntimeError, match="requires av") as exc:
        dataset._read_frames("unused", None)
    assert exc.value.__cause__ is missing_av

    missing_arrow = ImportError("pyarrow unavailable")
    monkeypatch.setattr(droid_dataset, "pq", None)
    monkeypatch.setattr(droid_dataset, "PYARROW_IMPORT_ERROR", missing_arrow)
    with pytest.raises(RuntimeError, match="metadata requires pyarrow") as exc:
        dataset._read_episodes(tmp_path, "unused")
    assert exc.value.__cause__ is missing_arrow
    dataset._action_tables = {}
    with pytest.raises(RuntimeError, match="actions requires pyarrow") as exc:
        dataset._action_table(tmp_path / "actions.parquet")
    assert exc.value.__cause__ is missing_arrow
