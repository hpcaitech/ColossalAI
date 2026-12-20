from contextlib import nullcontext
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from colossalai.cluster import ProcessGroupMesh
from colossalai.accelerator import get_accelerator, set_accelerator
from colossalai.nn.optimizer import DistributedLars, Lars
from colossalai.utils.distributed import destroy_worker_process_group
from colossalai.zero import LowLevelZeroOptimizer
from colossalai.tensor.d_tensor import (
    is_distributed_tensor,
    shard_colwise,
    sharded_tensor_to_param,
)
def _check_dist_lars_tp(rank, store):
    torch.set_num_threads(1)

    try:
        dist.init_process_group(
            "gloo",
            init_method=store,
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=30),
        )

        initial = torch.arange(1, 17, dtype=torch.float32).reshape(4, 4)
        full_grad = torch.arange(1, 17, dtype=torch.float32).reshape(4, 4) / 10

        # Full-parameter reference.
        reference_param = nn.Parameter(initial.clone())
        reference_optimizer = Lars(
            [reference_param],
            lr=0.01,
            momentum=0.9,
            eeta=0.001,
            weight_decay=0.01,
            epsilon=1e-8,
        )

        # Genuine ColossalAI column-sharded DTensor parameter.
        sharded = shard_colwise(initial.clone(), dist.group.WORLD)
        distributed_param = sharded_tensor_to_param(sharded)

        assert is_distributed_tensor(distributed_param)

        distributed_optimizer = DistributedLars(
            [distributed_param],
            lr=0.01,
            momentum=0.9,
            eeta=0.001,
            weight_decay=0.01,
            epsilon=1e-8,
        )

        distributed_optimizer.setup_distributed(
            tp_group=dist.group.WORLD,
            dp_group=None,
            is_zero=False,
        )

        for step in range(3):
            grad = full_grad + step * 0.05
            grad_shard = shard_colwise(grad.clone(), dist.group.WORLD)

            distributed_param.grad = grad_shard
            reference_param.grad = grad.clone()

            reference_optimizer.step()
            distributed_optimizer.step()

            expected_local = reference_param.detach()[
                :, rank * 2 : (rank + 1) * 2
            ]

            torch.testing.assert_close(
                distributed_param.detach(),
                expected_local,
                rtol=1e-5,
                atol=1e-6,
            )

        dist.barrier()

    finally:
        destroy_worker_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_dist_lars_tp_matches_reference(tmp_path):
    mp.spawn(
        _check_dist_lars_tp,
        args=((tmp_path / "tp_store").as_uri(),),
        nprocs=2,
    )
def _check_dist_lars_zero(rank, store):
    torch.set_num_threads(1)
    set_accelerator("cpu")

    try:
        dist.init_process_group(
            "gloo",
            init_method=store,
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=30),
        )

        accelerator = get_accelerator()

        with (
            patch.object(accelerator, "Stream", return_value=None),
            patch.object(accelerator, "current_stream", return_value=None),
            patch.object(accelerator, "stream", return_value=nullcontext()),
            patch.object(LowLevelZeroOptimizer, "_sanity_checks"),
        ):
            initial = torch.tensor(
                [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0],
                dtype=torch.float32,
            )

            # Reference: ordinary LARS on the complete parameter.
            reference_param = nn.Parameter(initial.clone())
            reference_optimizer = Lars(
                [reference_param],
                lr=0.01,
                momentum=0.9,
                eeta=0.001,
                weight_decay=0.01,
                epsilon=1e-8,
            )

            # Distributed LARS wrapped by actual ZeRO-2.
            working_param = nn.Parameter(initial.clone())
            distributed_optimizer = DistributedLars(
                [working_param],
                lr=0.01,
                momentum=0.9,
                eeta=0.001,
                weight_decay=0.01,
                epsilon=1e-8,
            )

            zero = LowLevelZeroOptimizer(
                distributed_optimizer,
                partition_grad=True,
                reduce_bucket_size=16,
                communication_dtype=torch.float32,
            )

            zero.optim.setup_distributed(
                None,
                dist.group.WORLD,
                zero.master_to_working_param,
                zero._padding_map,
                is_zero=True,
            )

            for step in range(3):
                grad = torch.tensor(
                    [
                        0.5 + step,
                        -1.0,
                        1.5,
                        -2.0,
                        2.5,
                        -3.0,
                        3.5,
                    ],
                    dtype=torch.float32,
                )

                # Same full gradient on both ranks.
                zero.backward((working_param * grad).sum())

                reference_param.grad = grad.clone()
                reference_optimizer.step()

                zero.step()
                zero.zero_grad()

                torch.testing.assert_close(
                    working_param,
                    reference_param,
                    rtol=1e-5,
                    atol=1e-6,
                )

            dist.barrier()

    finally:
        destroy_worker_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_dist_lars_zero2_matches_reference(tmp_path):
    mp.spawn(
        _check_dist_lars_zero,
        args=((tmp_path / "store").as_uri(),),
        nprocs=2,
    )
def _check_dist_lars_tp_zero(rank, store):
    torch.set_num_threads(1)
    set_accelerator("cpu")

    try:
        dist.init_process_group(
            "gloo",
            init_method=store,
            rank=rank,
            world_size=4,
            timeout=timedelta(seconds=60),
        )

        # 2 x 2 mesh: TP=2, DP/ZeRO=2.
        mesh = ProcessGroupMesh(2, 2)
        tp_group = mesh.get_group_along_axis(0, backend="gloo")
        dp_group = mesh.get_group_along_axis(1, backend="gloo")

        accelerator = get_accelerator()

        with (
            patch.object(accelerator, "Stream", return_value=None),
            patch.object(accelerator, "current_stream", return_value=None),
            patch.object(accelerator, "stream", return_value=nullcontext()),
            patch.object(LowLevelZeroOptimizer, "_sanity_checks"),
        ):
            initial = torch.arange(
                1, 17, dtype=torch.float32
            ).reshape(4, 4)

            reference_param = nn.Parameter(initial.clone())
            reference_optimizer = Lars(
                [reference_param],
                lr=0.01,
                momentum=0.9,
                eeta=0.001,
                weight_decay=0.01,
                epsilon=1e-8,
            )

            # TP-sharded working parameter.
            sharded = shard_colwise(initial.clone(), tp_group)
            working_param = sharded_tensor_to_param(sharded)

            assert is_distributed_tensor(working_param)

            distributed_optimizer = DistributedLars(
                [working_param],
                lr=0.01,
                momentum=0.9,
                eeta=0.001,
                weight_decay=0.01,
                epsilon=1e-8,
            )

            zero = LowLevelZeroOptimizer(
                distributed_optimizer,
                partition_grad=True,
                reduce_bucket_size=16,
                communication_dtype=torch.float32,
                dp_process_group=dp_group,
            )

            zero.optim.setup_distributed(
                tp_group,
                dp_group,
                zero.master_to_working_param,
                zero._padding_map,
                is_zero=True,
            )

            for step in range(3):
                full_grad = (
                    torch.arange(1, 17, dtype=torch.float32)
                    .reshape(4, 4) / 10
                    + step * 0.05
                )

                grad_shard = shard_colwise(
                    full_grad.clone(), tp_group
                )

                # Generate local TP-shard gradients.
                zero.backward((working_param * grad_shard).sum())

                reference_param.grad = full_grad.clone()
                reference_optimizer.step()

                zero.step()
                zero.zero_grad()

                tp_rank = dist.get_rank(tp_group)

                expected_local = reference_param.detach()[
                    :, tp_rank * 2 : (tp_rank + 1) * 2
                ]

                torch.testing.assert_close(
                    working_param.detach(),
                    expected_local,
                    rtol=1e-5,
                    atol=1e-6,
                )

            dist.barrier()

    finally:
        destroy_worker_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_dist_lars_tp_zero_matches_reference(tmp_path):
    mp.spawn(
        _check_dist_lars_tp_zero,
        args=((tmp_path / "tp_zero_store").as_uri(),),
        nprocs=4,
    )