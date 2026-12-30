"""TP input identity is checked outside timing, before any optimizer update."""

import pytest
import torch

from tests.kit.benchmark.runner import moe


def _gather(monkeypatch, different=False):
    monkeypatch.setattr(moe.dist, "get_world_size", lambda: 4)

    def gather(output, local):
        for rank in range(4):
            output[rank] = dict(local, tp_rank=rank % 2, dp_rank=rank // 2)
        if different:
            output[1]["sha256"] = "different"

    monkeypatch.setattr(moe.dist, "all_gather_object", gather)


def test_shared_batch_identity_and_data_are_recorded(monkeypatch):
    _gather(monkeypatch)
    batch = {"input_ids": torch.arange(8).reshape(1, 8), "labels": torch.arange(8).reshape(1, 8)}
    first = moe.batch_identity(batch, tp_rank=0, dp_rank=0)
    assert len(first) == 64
    assert moe.batch_identity(dict(reversed(list(batch.items()))), tp_rank=1, dp_rank=0) == first
    assert moe.batch_identity({**batch, "labels": batch["labels"] + 1}, tp_rank=0, dp_rank=0) != first
    assert moe.batch_identity({key: value.to(torch.int32) for key, value in batch.items()}, 0, 0) != first


def test_tp_batch_mismatch_fails_before_training(monkeypatch):
    _gather(monkeypatch, different=True)
    with pytest.raises(RuntimeError, match="TP|batch"):
        moe.batch_identity({"input_ids": torch.arange(8).reshape(1, 8)}, tp_rank=0, dp_rank=0)
