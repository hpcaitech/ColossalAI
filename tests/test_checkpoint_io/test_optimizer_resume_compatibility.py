import pytest
import torch
from torch.optim import Adam

from colossalai.accelerator.cpu_accelerator import CpuAccelerator
from colossalai.checkpoint_io import GeneralCheckpointIO
from colossalai.checkpoint_io import utils as checkpoint_utils
from colossalai.checkpoint_io.utils import _MASTER_PARAM_STATE_KEY, drop_master_params, restore_param_group

pytestmark = pytest.mark.cpu


def _train(model, optimizer, steps):
    for _ in range(steps):
        optimizer.zero_grad()
        model(torch.ones(2, 3)).square().mean().backward()
        optimizer.step()


class _StateWithMaster:
    """The content that ZeRO writes: the state of the optimizer plus the FP32 master of every parameter."""

    def __init__(self, optimizer):
        self.optimizer = optimizer

    def state_dict(self):
        state_dict = self.optimizer.state_dict()
        params = [param for group in self.optimizer.param_groups for param in group["params"]]
        for index, param in enumerate(params):
            state_dict["state"][index] = {
                **state_dict["state"][index],
                _MASTER_PARAM_STATE_KEY: param.detach().clone(),
            }
        return state_dict


@pytest.mark.parametrize("shard", [False, True])
def test_master_weights_are_not_kept_by_plain_optimizers(tmp_path, monkeypatch, shard):
    # Force the real CpuAccelerator regardless of host hardware (CPU-only or GPU CI).
    cpu_accelerator = CpuAccelerator()
    monkeypatch.setattr(checkpoint_utils, "get_accelerator", lambda: cpu_accelerator)
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 2)
    optimizer = Adam(model.parameters(), lr=0.1)
    _train(model, optimizer, steps=2)
    checkpoint_io = GeneralCheckpointIO()
    path = str(tmp_path / "optimizer")
    checkpoint_io.save_optimizer(_StateWithMaster(optimizer), path, shard=shard)

    resumed = Adam(model.parameters(), lr=0.1)
    checkpoint_io.load_optimizer(resumed, path)

    expected = optimizer.state_dict()["state"]
    actual = resumed.state_dict()["state"]
    assert actual.keys() == expected.keys()
    for index in expected:
        assert actual[index].keys() == expected[index].keys()
        for key, value in expected[index].items():
            assert torch.equal(actual[index][key], value)
    _train(model, resumed, steps=1)


def test_master_weights_are_passed_to_optimizers_that_restore_them(tmp_path):
    model = torch.nn.Linear(3, 2)
    optimizer = Adam(model.parameters(), lr=0.1)
    _train(model, optimizer, steps=1)
    path = str(tmp_path / "optimizer.bin")
    GeneralCheckpointIO().save_optimizer(_StateWithMaster(optimizer), path)

    class Receiver:
        restores_master_params = True
        param_groups = optimizer.param_groups

        def load_state_dict(self, state_dict):
            self.loaded = state_dict

    receiver = Receiver()
    GeneralCheckpointIO().load_optimizer(receiver, path)

    assert all(_MASTER_PARAM_STATE_KEY in state for state in receiver.loaded["state"].values())


def test_drop_master_params_accepts_states_without_masters():
    states = {0: {"step": 1}, 1: {}, 2: {_MASTER_PARAM_STATE_KEY: torch.ones(1)}}
    drop_master_params(states)
    assert states == {0: {"step": 1}, 1: {}, 2: {}}


def test_restore_param_group_keeps_options_the_checkpoint_does_not_know():
    local_param = torch.nn.Parameter(torch.ones(1))
    current = {"params": [local_param], "lr": 0.1, "betas": (0.9, 0.999), "decoupled_weight_decay": False}
    saved = {"params": [0, 1, 2], "lr": 0.5, "betas": (0.8, 0.9), "initial_lr": 1.0}

    group = restore_param_group(saved, current)

    assert group.pop("params") == [local_param]
    assert group == {"lr": 0.5, "betas": (0.8, 0.9), "decoupled_weight_decay": False, "initial_lr": 1.0}
    assert current["lr"] == 0.1
