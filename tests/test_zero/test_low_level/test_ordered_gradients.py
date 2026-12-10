from contextlib import nullcontext
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from colossalai.accelerator import get_accelerator, set_accelerator
from colossalai.tensor.moe_tensor.grad_sync import GradSyncSpec
from colossalai.utils.distributed import destroy_worker_process_group
from colossalai.zero import GradientOrderConfig, LowLevelZeroOptimizer


def _check_ordered_gradients(rank, store):
    torch.set_num_threads(1)
    set_accelerator("cpu")
    try:
        dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=25))
        _check_ordered_gradients_body(rank)
        dist.barrier()
    finally:
        destroy_worker_process_group()


def _check_ordered_gradients_body(rank):
    accelerator = get_accelerator()
    with (
        patch.object(accelerator, "Stream", return_value=None),
        patch.object(accelerator, "current_stream", return_value=None),
        patch.object(accelerator, "stream", return_value=nullcontext()),
        patch.object(LowLevelZeroOptimizer, "_sanity_checks"),
    ):
        a, b = [nn.Parameter(torch.ones(4, dtype=torch.bfloat16)) for _ in range(2)]
        zero = LowLevelZeroOptimizer(
            torch.optim.SGD([a, b], lr=0.25),
            partition_grad=True,
            gradient_order=[a, b],
            reduce_bucket_size=4,
            communication_dtype=torch.float32,
        )
        seen = []
        for param in (a, b):
            param.register_hook(lambda grad, param=param: seen.append(param is a))
        # The weight on the left is reduced first by autograd. Swap it on rank one.
        lhs, rhs = (a, b) if rank == 0 else (b, a)
        zero.backward((lhs * (rank + 1)).sum() + (rhs * (rank + 3)).sum())
        order = [None, None]
        dist.all_gather_object(order, seen)
        assert order[0] == order[1][::-1]
        zero.step()
        torch.testing.assert_close(a, torch.full_like(a, 0.375))
        torch.testing.assert_close(b, torch.full_like(b, 0.375))
        zero.zero_grad()
        with pytest.raises(RuntimeError, match="did not participate"):
            zero.backward(a.sum() if rank == 0 else (a + b).sum())


def _check_multigroup_moe_and_missing_zero_policy(rank, store):
    torch.set_num_threads(1)
    set_accelerator("cpu")
    try:
        dist.init_process_group("gloo", init_method=store, rank=rank, world_size=4, timeout=timedelta(seconds=30))
        _check_multigroup_moe_and_missing_zero_policy_body(rank)
        dist.barrier()
    finally:
        destroy_worker_process_group()


def _check_multigroup_moe_and_missing_zero_policy_body(rank):
    accelerator = get_accelerator()
    # Two EP=2 / MoE-DP=2 subgroups: [0, 2] hold expert shard 0; [1, 3] hold expert shard 1.
    moe_dp_0 = dist.new_group([0, 2])
    moe_dp_1 = dist.new_group([1, 3])
    my_moe_dp = moe_dp_0 if rank in (0, 2) else moe_dp_1

    with (
        patch.object(accelerator, "Stream", return_value=None),
        patch.object(accelerator, "current_stream", return_value=None),
        patch.object(accelerator, "stream", return_value=nullcontext()),
        patch.object(LowLevelZeroOptimizer, "_sanity_checks"),
    ):
        d1 = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
        d2 = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
        c_opt = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
        e_loc = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))

        pg_to_params = {
            dist.group.WORLD: [d1, d2, c_opt],
            my_moe_dp: [e_loc],
        }
        sync_plan = {e_loc: GradSyncSpec(replica_group=my_moe_dp, sum_divisor=4)}
        cfg = GradientOrderConfig(
            mode="reverse",
            missing_grad_policy="zero",
            fp32_reduce=True,
            raise_on_nonfinite=False,
        )
        zero = LowLevelZeroOptimizer(
            torch.optim.SGD([d1, d2, c_opt, e_loc], lr=0.5),
            pg_to_param_list=pg_to_params,
            grad_norm_process_group=dist.group.WORLD,
            grad_sync_plan=sync_plan,
            partition_grad=True,
            gradient_order=cfg,
            reduce_bucket_size=4,
            communication_dtype=torch.float32,
        )

        # Reverse autograd order between even and odd ranks, AND skip c_opt completely on ranks 2 & 3!
        lhs, rhs = (d1, d2) if (rank % 2 == 0) else (d2, d1)
        loss = (lhs * 2.0).sum() + (rhs * 2.0).sum() + (e_loc * 4.0).sum()
        if rank in (0, 1):
            loss = loss + (c_opt * 2.0).sum()

        zero.backward(loss)
        assert zero.peak_pending_grad_bytes >= 0
        zero.step()
        # d1, d2: grad=2.0 on all 4 ranks -> mean=2.0 -> 1.0 - 0.5*2.0 = 0.0
        torch.testing.assert_close(d1, torch.zeros_like(d1))
        torch.testing.assert_close(d2, torch.zeros_like(d2))
        # c_opt: grad=2.0 on 2 of 4 ranks, 0.0 on 2 ranks -> mean=1.0 -> 1.0 - 0.5*1.0 = 0.5
        torch.testing.assert_close(c_opt, torch.full_like(c_opt, 0.5))
        # e_loc: grad=4.0 on 2 ranks in my_moe_dp, sum_divisor=4 -> pre_div=2 -> (2.0+2.0)/2 = 2.0 -> 1.0 - 0.5*2.0 = 0.0
        torch.testing.assert_close(e_loc, torch.zeros_like(e_loc))


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required for the ordered reduction test")
def test_zero2_handles_rank_dependent_autograd_order(tmp_path):
    mp.spawn(_check_ordered_gradients, args=((tmp_path / "store").as_uri(),), nprocs=2)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required for multi-group ordered reduction test")
def test_zero2_gradient_order_config_composes_with_moe_grad_sync_and_missing_zero(tmp_path):
    mp.spawn(_check_multigroup_moe_and_missing_zero_policy, args=((tmp_path / "store").as_uri(),), nprocs=4)
