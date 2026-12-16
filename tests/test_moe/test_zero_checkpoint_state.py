"""CPU checks that checkpoint-state comparisons reject even one-ULP corruption."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from tests.test_moe._zero1_features import assert_zero1_state_equal


@pytest.fixture
def restored_state():
    module = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        module.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    # One rank's FP32 master shard, with a real AdamW step and nonzero moments.
    master = torch.nn.Parameter(module.weight.detach().flatten()[:2].float().clone())
    adam = torch.optim.AdamW([master], lr=0.001, foreach=False)
    master.grad = torch.tensor([0.25, -0.5])
    adam.step()
    adam.zero_grad()
    with torch.no_grad():
        module.weight.flatten()[:2].copy_(master.to(torch.bfloat16))

    restored = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    restored.load_state_dict(module.state_dict())
    loaded_master = torch.nn.Parameter(master.detach().clone())
    loaded_adam = torch.optim.AdamW([loaded_master], lr=0.001, foreach=False)
    loaded_adam.load_state_dict(deepcopy(adam.state_dict()))

    def wrap(model, parameter, optimizer):
        return SimpleNamespace(unwrap=lambda: model), SimpleNamespace(
            optim=optimizer,
            working_to_master_param={id(model.weight): parameter},
            pid_to_grad_store={id(model.weight): SimpleNamespace(world_size=2)},
        )

    return (*wrap(module, master, adam), *wrap(restored, loaded_master, loaded_adam))


def test_checkpoint_state_accepts_independent_restore(restored_state):
    evidence = {}
    assert_zero1_state_equal(*restored_state, evidence)
    assert evidence == dict(working_tensors_checked=1, master_shards_checked=1, adam_states_checked=1)


@pytest.mark.parametrize(
    "corruption,label",
    [
        ("working", "model/weight"),
        ("master", "FP32 master/weight"),
        ("exp_avg", "AdamW/weight/exp_avg"),
        ("exp_avg_sq", "AdamW/weight/exp_avg_sq"),
        ("step", "AdamW/weight/step"),
        ("param_group", None),
    ],
)
def test_checkpoint_state_rejects_corruption(restored_state, corruption, label):
    _, _, model, optimizer = restored_state
    working = model.unwrap().weight
    master = optimizer.working_to_master_param[id(working)]
    with torch.no_grad():
        if corruption == "param_group":
            optimizer.optim.param_groups[0]["lr"] *= 2
        elif corruption == "step":
            optimizer.optim.state[master]["step"].add_(1)
        else:
            if corruption == "working":
                target = working.flatten()
            elif corruption == "master":
                target = master
            else:
                target = optimizer.optim.state[master][corruption]
            previous = target[0].clone()
            target[0] = torch.nextafter(previous, torch.full_like(previous, float("inf")))
            assert target[0] != previous
            if corruption == "master":
                assert target[0].to(torch.bfloat16) == previous.to(torch.bfloat16)
    with pytest.raises(AssertionError, match=label):
        assert_zero1_state_equal(*restored_state, {})
