from types import SimpleNamespace

import pytest
import torch
from torch.optim import Adam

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
    # The CPU accelerator has nothing to synchronize and raises an error instead.
    monkeypatch.setattr(checkpoint_utils, "get_accelerator", lambda: SimpleNamespace(synchronize=lambda: None))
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


def test_torch_ddp_loads_sharded_optimizer_with_nested_amp_wrapper(tmp_path, monkeypatch):
    from colossalai.booster.mixed_precision.fp16_torch import TorchAMPOptimizer
    from colossalai.booster.plugin import torch_ddp_plugin
    from colossalai.interface import OptimizerWrapper

    monkeypatch.setattr(checkpoint_utils, "get_accelerator", lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(torch_ddp_plugin, "DistCoordinator", lambda: SimpleNamespace(is_master=lambda: True))
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    raw_optimizer = Adam(model.parameters(), lr=0.01)
    # Match Booster(plugin=TorchDDPPlugin(), mixed_precision="fp16") wrapping order.
    wrapped = TorchAMPOptimizer(OptimizerWrapper(raw_optimizer), init_scale=128.0)
    assert wrapped.unwrap() is raw_optimizer

    _train(model, raw_optimizer, steps=2)
    expected_state = raw_optimizer.state_dict()["state"]
    expected_scaler = wrapped.scaler.state_dict()

    checkpoint_io = torch_ddp_plugin.TorchDDPCheckpointIO()
    path = str(tmp_path / "optimizer")
    checkpoint_io.save_optimizer(wrapped, path, shard=True)

    resumed_raw = Adam(model.parameters(), lr=0.01)
    resumed = TorchAMPOptimizer(OptimizerWrapper(resumed_raw), init_scale=16.0)
    restored_scalers = []
    orig_load = resumed.scaler.load_state_dict
    monkeypatch.setattr(resumed.scaler, "load_state_dict", lambda s: (restored_scalers.append(s), orig_load(s))[1])

    checkpoint_io.load_optimizer(resumed, path)

    assert restored_scalers == [expected_scaler]
    assert resumed.scaler.state_dict() == expected_scaler
    assert "_colossalai_grad_scaler" not in resumed_raw.param_groups[0]
    actual_state = resumed_raw.state_dict()["state"]
    assert actual_state.keys() == expected_state.keys()
    for index in expected_state:
        assert actual_state[index].keys() == expected_state[index].keys()
        for key, value in expected_state[index].items():
            assert torch.equal(actual_state[index][key], value)
    _train(model, resumed_raw, steps=1)
