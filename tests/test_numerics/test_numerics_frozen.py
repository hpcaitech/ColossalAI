"""Gradient-store diagnostics must not query parameters absent from the optimizer."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from colossalai.booster.plugin import TorchDDPPlugin
from colossalai.interface import OptimizerWrapper
from colossalai.testing import spawn
from tests.kit.numerics import NumericsSpec
from tests.kit.numerics.capture.training import prepare, run_boosted
from tests.kit.numerics.scenarios._distributed import worker_process_group


class FrozenBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = nn.Linear(4, 4).requires_grad_(False)
        self.trainable = nn.Linear(4, 2)

    def forward(self, x):
        return self.trainable(self.frozen(x))


def _data():
    return {"x": torch.randn(2, 4)}


def _identity(output):
    return output


def _worker(rank, world_size, port):
    with worker_process_group(rank, world_size, port):
        entry = (FrozenBranch, _data, _identity, None, SimpleNamespace(numerics=NumericsSpec()))
        prepared = prepare(entry)
        queried = []

        def get_gradient(_optimizer, parameter):
            # Emulate ZeRO's store membership, while keeping a real DDP
            # forward/backward runnable on the CPU gate.
            assert parameter.requires_grad, "Frozen parameter has no gradient-store entry"
            queried.append(parameter)
            return parameter.grad

        with patch.object(OptimizerWrapper, "get_param_grad", get_gradient, create=True):
            trace = run_boosted(prepared, TorchDDPPlugin())
        assert queried
        assert "grad/param/trainable.weight" in trace
        assert "grad/param/frozen.weight" not in trace
        assert "param/frozen.weight" in trace
        assert trace.meta["missing_grads"] == []


def test_boosted_frozen_parameters_are_not_queried_in_gradient_store():
    spawn(_worker, 1)


@pytest.mark.parametrize("frozen", ["none", "mixed", "all"])
def test_fsdp_default_layout_supports_mixed_requires_grad(frozen):
    from colossalai.booster.plugin import TorchFSDPPlugin

    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    if frozen == "mixed":
        model[0].requires_grad_(False)
    elif frozen == "all":
        model.requires_grad_(False)
    # This unit checks configuration without constructing a process group;
    # real DDP/FSDP forward/backward is covered separately.
    with patch("colossalai.booster.plugin.dp_plugin_base.DPPluginBase.__init__", return_value=None):
        plugin = TorchFSDPPlugin()
    with patch("colossalai.booster.plugin.torch_fsdp_plugin.TorchFSDPModel") as wrap:
        with patch.object(torch.cuda, "current_device", return_value=0):
            plugin.configure(model)
    assert wrap.call_args.kwargs.get("use_orig_params", False) is (frozen == "mixed")
    assert "use_orig_params" not in plugin.fsdp_kwargs  # configure does not mutate reusable settings


def test_model_loss_backward_uses_the_real_objective_without_auxiliary_projection():
    from tests.kit.numerics.capture.training import _loss

    x = torch.tensor([1.0, 2.0], requires_grad=True)
    objective = x.square().mean()
    auxiliary = 1000 * x
    auxiliary.retain_grad()
    selected = {"out/loss": objective, "out/logits": auxiliary}
    loss = _loss(selected, grad_seed=17, use_model_loss=True)
    assert loss is objective
    loss.backward()
    torch.testing.assert_close(x.grad, x.detach(), rtol=0, atol=0)
    assert auxiliary.grad is None


@pytest.mark.parametrize("invalid", [{}, {"out/loss": torch.ones(2)}, {"out/loss": torch.tensor(1.0)}])
def test_model_loss_requires_an_explicit_differentiable_scalar(invalid):
    from tests.kit.numerics.capture.training import _loss

    with pytest.raises(ValueError, match="use_model_loss"):
        _loss(invalid, grad_seed=0, use_model_loss=True)


def test_sharded_recipe_audits_forward_weights_and_optimizer_storage_separately():
    from tests.kit.numerics.capture.training import _RecipeAudit, _weight_names

    module = nn.Linear(4, 2)
    audit = _RecipeAudit(module, weight_names=_weight_names(module))
    try:
        assert "param/weight" not in audit.records
        module.bfloat16()  # gathered compute views
        module(torch.ones(1, 4, dtype=torch.bfloat16))
        assert "w=bfloat16@cpu,bfloat16@cpu" in audit.records["module/<root>"]
        module.float()  # original storage after reshard
        audit.record_optimizer(torch.optim.AdamW(module.parameters()))
        assert audit.records["optim/params"] == "float32@cpu"
        assert "w=bfloat16@cpu,bfloat16@cpu" in audit.records["module/<root>"]
    finally:
        audit.remove()
