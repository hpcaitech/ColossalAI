import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.testing import assert_close

import colossalai
from colossalai.accelerator import get_accelerator
from colossalai.booster import Booster
from colossalai.booster.plugin import LowLevelZeroPlugin
from colossalai.logging import disable_existing_loggers
from colossalai.nn.optimizer import CAME, Adafactor, DistributedAdaFactor, DistributedCAME
from colossalai.testing import rerun_if_address_is_in_use, spawn


def _build_step_inputs(seed: int, batch_size: int, in_dim: int, device: torch.device):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(batch_size, in_dim, generator=gen).to(device)


def _check_zero_base_factor(rank: int, world_size: int, optimizer_cls, shape, steps: int):
    in_dim, out_dim = shape
    batch_per_rank = 4
    total_batch = batch_per_rank * world_size
    device = get_accelerator().get_current_device()

    torch.manual_seed(0)
    ref_model = nn.Linear(in_dim, out_dim).to(device)
    if optimizer_cls is Adafactor:
        ref_optim = Adafactor(ref_model.parameters(), lr=1e-2)
    else:
        ref_optim = CAME(ref_model.parameters(), lr=1e-2)

    torch.manual_seed(0)
    dist_model = nn.Linear(in_dim, out_dim).to(device)
    if optimizer_cls is Adafactor:
        dist_optim = Adafactor(dist_model.parameters(), lr=1e-2)
    else:
        dist_optim = CAME(dist_model.parameters(), lr=1e-2)

    plugin = LowLevelZeroPlugin(stage=2, precision="fp32", overlap_communication=False)
    booster = Booster(plugin=plugin)
    dist_model, dist_optim, _, _, _ = booster.boost(dist_model, dist_optim)
    raw_optim = dist_optim.unwrap()
    expected_cls = DistributedAdaFactor if optimizer_cls is Adafactor else DistributedCAME
    assert isinstance(raw_optim, expected_cls)

    for step in range(steps):
        full_x = _build_step_inputs(100 + step, total_batch, in_dim, device)
        local_x = full_x[rank * batch_per_rank : (rank + 1) * batch_per_rank]

        ref_optim.zero_grad()
        ref_loss = ref_model(full_x).pow(2).mean()
        ref_loss.backward()
        ref_optim.step()

        dist_optim.zero_grad()
        dist_loss = dist_model(local_x).pow(2).mean()
        dist_optim.backward(dist_loss)
        dist_optim.step()

    ref_state = ref_optim.state[ref_model.weight]
    # Find the sharded weight param inside the wrapped distributed optimizer.
    dist_weight_param = next(
        p
        for p in raw_optim.param_groups[0]["params"]
        if raw_optim.grad_shape_dict[id(p)] == torch.Size([out_dim, in_dim])
    )
    dist_state = raw_optim.state[dist_weight_param]

    assert_close(dist_state["exp_avg_sq_col"], ref_state["exp_avg_sq_col"], rtol=1e-4, atol=1e-6)
    if out_dim % world_size != 0:
        assert_close(dist_state["exp_avg_sq_row"], ref_state["exp_avg_sq_row"], rtol=1e-4, atol=1e-6)
    else:
        rows_per_rank = out_dim // world_size
        expected_row = ref_state["exp_avg_sq_row"][rank * rows_per_rank : (rank + 1) * rows_per_rank]
        assert_close(dist_state["exp_avg_sq_row"], expected_row, rtol=1e-4, atol=1e-6)

    if optimizer_cls is CAME:
        assert_close(dist_state["exp_avg_res_col"], ref_state["exp_avg_res_col"], rtol=1e-4, atol=1e-6)
        if out_dim % world_size != 0:
            assert_close(dist_state["exp_avg_res_row"], ref_state["exp_avg_res_row"], rtol=1e-4, atol=1e-6)
        else:
            rows_per_rank = out_dim // world_size
            expected_res_row = ref_state["exp_avg_res_row"][rank * rows_per_rank : (rank + 1) * rows_per_rank]
            assert_close(dist_state["exp_avg_res_row"], expected_res_row, rtol=1e-4, atol=1e-6)

    assert_close(dist_model.unwrap().weight.data, ref_model.weight.data, rtol=1e-4, atol=1e-6)


def _run_dist_zero_base_factor(rank: int, world_size: int, port: int):
    disable_existing_loggers()
    backend = "nccl" if torch.cuda.is_available() and torch.cuda.device_count() >= 2 else "gloo"
    colossalai.launch(rank=rank, world_size=world_size, host="localhost", port=port, backend=backend)
    try:
        for shape in ((3, 4), (4, 3)):
            _check_zero_base_factor(rank, world_size, Adafactor, shape, steps=5)
            # Test CAME on step 1 to isolate column/row statistics from #6546 state aliasing.
            _check_zero_base_factor(rank, world_size, CAME, shape, steps=1)
    finally:
        dist.destroy_process_group()


@pytest.mark.dist
@rerun_if_address_is_in_use()
def test_zero_base_factor_matches_single_device():
    if torch.cuda.is_available() and torch.cuda.device_count() < 2:
        pytest.skip("needs either CPU-only environment or at least 2 GPUs")
    spawn(_run_dist_zero_base_factor, nprocs=2)


if __name__ == "__main__":
    test_zero_base_factor_matches_single_device()
