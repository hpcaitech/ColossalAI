import pytest
import torch.nn as nn
from torch.optim import SGD, Adam

from colossalai.nn.lr_scheduler import CosineAnnealingWarmupLR, FlatAnnealingWarmupLR


def test_flat_annealing_warmup_explicit_epochs():
    def learning_rates(explicit):
        optimizer = SGD(nn.Linear(1, 1).parameters(), lr=1.0)
        scheduler = FlatAnnealingWarmupLR(optimizer, total_steps=10, warmup_steps=2, pct_start=0.5)
        rates = []
        for epoch in range(1, 11):
            optimizer.step()
            if explicit:
                scheduler.step(epoch)
            else:
                scheduler.step()
            rates.append(optimizer.param_groups[0]["lr"])
        return rates

    incremental = learning_rates(False)
    explicit = learning_rates(True)
    assert incremental[-1] == pytest.approx(0.0)
    assert explicit == pytest.approx(incremental)


def test_lr_scheduler_save_load():
    model = nn.Linear(10, 10)
    optimizer = Adam(model.parameters(), lr=1e-3)
    scheduler = CosineAnnealingWarmupLR(optimizer, total_steps=5, warmup_steps=2)
    new_scheduler = CosineAnnealingWarmupLR(optimizer, total_steps=5, warmup_steps=2)
    for _ in range(5):
        scheduler.step()
        state_dict = scheduler.state_dict()
        new_scheduler.load_state_dict(state_dict)
        assert state_dict == new_scheduler.state_dict()


if __name__ == "__main__":
    test_lr_scheduler_save_load()
