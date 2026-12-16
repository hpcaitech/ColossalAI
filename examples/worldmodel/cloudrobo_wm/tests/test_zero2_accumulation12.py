"""Check the ZeRO-2 accumulation semantics needed by the 1.2 entry."""

from contextlib import nullcontext
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from colossalai.accelerator import get_accelerator, set_accelerator
from colossalai.utils.distributed import destroy_worker_process_group
from colossalai.zero.low_level import GradientOrderConfig, LowLevelZeroOptimizer


def _worker(rank, store):
    torch.set_num_threads(1)
    set_accelerator("cpu")
    try:
        dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=30))
        _worker_body(rank)
        dist.barrier()
    finally:
        destroy_worker_process_group()


def _worker_body(rank):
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
            gradient_order=GradientOrderConfig(
                mode="explicit", parameters=(a, b), missing_grad_policy="zero", fp32_reduce=True
            ),
            reduce_bucket_size=4,
            communication_dtype=torch.float32,
        )
        zero.backward((a * (rank + 1)).sum() / 2)
        zero.backward((b * (rank + 3)).sum() / 2)
        assert zero.get_partitioned_gradients_by_param_id(0, id(a))[0].dtype == torch.float32
        zero.step()
        torch.testing.assert_close(a, torch.full_like(a, 0.8125))
        torch.testing.assert_close(b, torch.full_like(b, 0.5625))
        c = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
        rounded = LowLevelZeroOptimizer(
            torch.optim.SGD([c], lr=0.25),
            partition_grad=True,
            gradient_order=GradientOrderConfig(
                mode="explicit",
                parameters=(c,),
                missing_grad_policy="zero",
                fp32_reduce=True,
                round_reduced_to_grad_dtype=True,
            ),
            reduce_bucket_size=4,
            communication_dtype=torch.float32,
        )
        rounded.backward((c * (1.0 + rank / 128)).sum())
        grad = rounded.get_partitioned_gradients_by_param_id(0, id(c))[0]
        # The exact FP32 average is 1.00390625, halfway between two BF16 values.
        assert grad.dtype == torch.float32
        torch.testing.assert_close(grad, torch.ones_like(grad), rtol=0, atol=0)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_zero2_accumulates_reduced_shards_across_missing_branches(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)


def test_predivision_dtype_can_change_bfloat16_subnormals():
    # With eight ranks, BF16 predivision can underflow before FP32 reduction;
    # rounding only after an FP32 average cannot reproduce that operation.
    smallest = torch.tensor(torch.finfo(torch.bfloat16).tiny * 2**-7, dtype=torch.bfloat16)
    ds_style = (smallest / 8).float() * 8
    cai_style = (smallest.float() / 8 * 8).to(torch.bfloat16).float()
    assert ds_style.item() == 0.0
    assert cai_style.item() > 0.0
