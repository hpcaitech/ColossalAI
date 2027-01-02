"""CPU Gloo regression tests for SP collectives, ring linear ops, and packed zigzag splitting."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from colossalai.shardformer.layer._operation import (
    _gather,
    _reduce_scatter,
    _ring_as_gather,
    _ring_as_reducescatter,
    linear_gather_forward_reducescatter_backward,
    linear_reducescatter_forward_gather_backward,
    matmul_gather_forward_reducescatter_backward,
)
from colossalai.shardformer.layer.utils import split_varlen_zigzag


def _init_gloo(rank: int, world_size: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )


def _check_ring_helpers_ws1(rank, world_size, rendezvous):
    _init_gloo(rank, world_size, rendezvous)
    try:
        torch.manual_seed(0)
        x = torch.randn(1, 4, 8)
        w = torch.randn(6, 8)
        calls = [0]

        def counted_linear(input, weight):
            calls[0] += 1
            return F.linear(input, weight)

        out_g, gathered = _ring_as_gather(counted_linear, {"input": x}, {"weight": w}, dist.group.WORLD, gather_dim=1)
        assert calls[0] == 1
        torch.testing.assert_close(out_g, F.linear(x, w))
        torch.testing.assert_close(gathered["input"], x)

        calls[0] = 0
        out_rs = _ring_as_reducescatter(
            counted_linear, {"input": x}, {"weight": w}, dist.group.WORLD, reducescatter_dim=1
        )
        assert calls[0] == 1
        torch.testing.assert_close(out_rs, F.linear(x, w))
    finally:
        dist.destroy_process_group()


def test_ring_helpers_world_size_one(tmp_path):
    mp.spawn(_check_ring_helpers_ws1, args=(1, (tmp_path / "rdzv_ws1").as_uri()), nprocs=1)


def _check_sp_collectives(rank, world_size, rendezvous):
    _init_gloo(rank, world_size, rendezvous)
    try:
        pg = dist.group.WORLD
        torch.manual_seed(42)
        w_col = torch.randn(6, 8)
        torch.randn(6, 8 // world_size)
        w_mat = torch.randn(8, 6)
        torch.randn(6)

        # 1. _gather and _reduce_scatter across dim=0, dim=1, dim=2 (4D), and negative dim
        for shape, seq_dim in (
            ((2 * world_size, 8), 0),
            ((2, 2 * world_size, 8), 1),
            ((2, 2, 2 * world_size, 4), 2),
            ((2, 2 * world_size, 8), -2),
        ):
            local_shard = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).view(shape) + rank
            shard_parts = [torch.empty_like(local_shard) for _ in range(world_size)]
            dist.all_gather(shard_parts, local_shard.contiguous(), group=pg)
            expected_gathered = torch.cat(shard_parts, dim=seq_dim)
            actual_gathered = _gather(local_shard, dim=seq_dim, process_group=pg)
            torch.testing.assert_close(actual_gathered, expected_gathered, rtol=0, atol=0)

            # Reduce-scatter operates on rank-distinct partial tensors: rank r holds (base + r),
            # so the reduced sum is (world_size * base + world_size * (world_size - 1) / 2),
            # and rank r receives chunk r along seq_dim.
            base = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).view(shape)
            reduced_full = world_size * base + (world_size * (world_size - 1) / 2.0)
            expected_rs = reduced_full.chunk(world_size, dim=seq_dim)[rank]
            rs_out = _reduce_scatter(base + rank, dim=seq_dim, process_group=pg)
            torch.testing.assert_close(rs_out, expected_rs)

        # 2. linear & matmul gather-fwd / reduce-scatter-bwd with async=True and async=False
        for seq_dim in (0, 1):
            torch.manual_seed(123)
            full_x = torch.randn(world_size * 2, 2, 8) if seq_dim == 0 else torch.randn(2, world_size * 2, 8)
            local_x_data = full_x.chunk(world_size, dim=seq_dim)[rank].contiguous()
            # Use rank-distinct full-sequence upstream gradients so reduce_scatter must sum across all ranks
            torch.manual_seed(1000 + rank)
            grad_out_shape = (*full_x.shape[:-1], 6)
            grad_out = torch.randn(grad_out_shape)

            ref_y_full = F.linear(full_x, w_col)
            dx_partial = torch.matmul(grad_out, w_col)
            dist.all_reduce(dx_partial, group=pg)
            ref_dx = dx_partial.chunk(world_size, dim=seq_dim)[rank]
            ref_dw = torch.matmul(grad_out.reshape(-1, 6).t(), full_x.reshape(-1, 8))
            dist.all_reduce(ref_dw, group=pg)

            ref_y2_full = torch.matmul(full_x, w_mat)
            dx_partial2 = torch.matmul(grad_out, w_mat.t())
            dist.all_reduce(dx_partial2, group=pg)
            ref_dx2 = dx_partial2.chunk(world_size, dim=seq_dim)[rank]
            ref_dw2 = torch.matmul(full_x.reshape(-1, 8).t(), grad_out.reshape(-1, 6))
            dist.all_reduce(ref_dw2, group=pg)

            for async_rs in (True, False):
                x = local_x_data.clone().requires_grad_(True)
                w = w_col.clone().requires_grad_(True)
                y = linear_gather_forward_reducescatter_backward(x, w, None, pg, async_rs, seq_dim)
                y.backward(grad_out)
                torch.testing.assert_close(y.detach(), ref_y_full, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(x.grad, ref_dx, rtol=1e-4, atol=1e-4)
                ref_dw_actual = w.grad.clone()
                dist.all_reduce(ref_dw_actual, group=pg)
                torch.testing.assert_close(ref_dw_actual, ref_dw, rtol=1e-4, atol=1e-4)

                x2 = local_x_data.clone().requires_grad_(True)
                w2 = w_mat.clone().requires_grad_(True)
                y2 = matmul_gather_forward_reducescatter_backward(x2, w2, None, pg, async_rs, seq_dim, False, False)
                y2.backward(grad_out)
                torch.testing.assert_close(y2.detach(), ref_y2_full, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(x2.grad, ref_dx2, rtol=1e-4, atol=1e-4)
                ref_dw2_actual = w2.grad.clone()
                dist.all_reduce(ref_dw2_actual, group=pg)
                torch.testing.assert_close(ref_dw2_actual, ref_dw2, rtol=1e-4, atol=1e-4)

        # 3. linear_reducescatter_forward_gather_backward with ring=True/False, bias=None/Tensor, dim=0/1/-2
        hidden_per_rank = 4
        for seq_dim in (0, 1, -2):
            norm_dim = seq_dim % 3
            full_x_shape = [2, 2, hidden_per_rank]
            full_x_shape[norm_dim] *= world_size
            torch.manual_seed(200)
            full_x = torch.randn(full_x_shape)
            local_out_shape = list(full_x_shape)
            local_out_shape[norm_dim] //= world_size
            local_out_shape[-1] = 6
            torch.manual_seed(250 + rank)
            local_grad = torch.randn(local_out_shape)

            for ring in (True, False):
                for use_bias in (False, True):
                    torch.manual_seed(300 + rank)
                    w_local = torch.randn(6, hidden_per_rank)
                    b_local = torch.randn(6) if use_bias else None

                    x_t = full_x.clone().requires_grad_(True)
                    w_t = w_local.clone().requires_grad_(True)
                    b_t = None if b_local is None else b_local.clone().requires_grad_(True)
                    y_t = linear_reducescatter_forward_gather_backward(x_t, w_t, b_t, pg, dim=seq_dim, ring=ring)
                    y_t.backward(local_grad)

                    # Compare against explicit sum across all ranks' local contributions, then chunk by rank
                    ref_y_full = F.linear(full_x, w_t.detach())
                    dist.all_reduce(ref_y_full, group=pg)
                    if use_bias:
                        ref_y_full = ref_y_full + b_t.detach()
                    ref_y_local = ref_y_full.chunk(world_size, dim=seq_dim)[rank]
                    torch.testing.assert_close(y_t.detach(), ref_y_local, rtol=1e-4, atol=1e-4)
                    # Verify backward gradients match the exact unsharded reference summed across ranks
                    grad_parts = [torch.empty_like(local_grad) for _ in range(world_size)]
                    dist.all_gather(grad_parts, local_grad.contiguous(), group=pg)
                    gathered_grad = torch.cat(grad_parts, dim=seq_dim)
                    if use_bias:
                        torch.testing.assert_close(
                            b_t.grad, gathered_grad.sum(dim=tuple(range(gathered_grad.ndim - 1))), rtol=1e-4, atol=1e-4
                        )
                    ref_x_grad = torch.matmul(gathered_grad, w_t.detach())
                    torch.testing.assert_close(x_t.grad, ref_x_grad, rtol=1e-4, atol=1e-4)
                    g2d = gathered_grad.reshape(-1, gathered_grad.shape[-1])
                    x2d = full_x.reshape(-1, full_x.shape[-1])
                    torch.testing.assert_close(w_t.grad, g2d.t().matmul(x2d), rtol=1e-4, atol=1e-4)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_sp_collectives_and_ring_linear(world_size, tmp_path):
    mp.spawn(
        _check_sp_collectives,
        args=(world_size, (tmp_path / f"rdzv_ws{world_size}").as_uri()),
        nprocs=world_size,
    )


def _check_split_varlen_zigzag_labels(rank, world_size, rendezvous):
    _init_gloo(rank, world_size, rendezvous)
    try:
        pg = dist.group.WORLD
        # Two packed sequences of lengths 4*world_size and 2*world_size
        len0, len1 = 4 * world_size, 2 * world_size
        packed = torch.arange(len0 + len1, dtype=torch.long)
        cu_seqlens = torch.tensor([0, len0, len0 + len1], dtype=torch.int32)

        local_labels = split_varlen_zigzag(packed, cu_seqlens, pg, is_label=True)
        assert local_labels.shape == ((len0 + len1) // world_size,)

        # Build expected shifted global labels: each sequence shifts left by 1 and pads tail with -100
        shifted0 = torch.cat([packed[:len0][1:], torch.tensor([-100], dtype=torch.long)])
        shifted1 = torch.cat([packed[len0:][1:], torch.tensor([-100], dtype=torch.long)])
        c0 = shifted0.chunk(2 * world_size)
        c1 = shifted1.chunk(2 * world_size)
        expected = torch.cat([c0[rank], c0[2 * world_size - 1 - rank], c1[rank], c1[2 * world_size - 1 - rank]])
        torch.testing.assert_close(local_labels, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_split_varlen_zigzag_packed_labels(tmp_path):
    mp.spawn(_check_split_varlen_zigzag_labels, args=(2, (tmp_path / "rdzv_zigzag").as_uri()), nprocs=2)
