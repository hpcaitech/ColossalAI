import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from colossalai.nn.optimizer.came import CAME
from colossalai.nn.optimizer.distributed_came import DistributedCAME
from colossalai.shardformer.layer._operation import _gather, _split


class _ReferenceCAME(torch.optim.Optimizer):
    """Exact copy of the legacy FP32 CAME algorithm for numerical equivalence tests."""

    def __init__(
        self, params, lr=1e-3, eps=(1e-30, 1e-16), clip_threshold=1.0, betas=(0.9, 0.999, 0.9999), weight_decay=0.0
    ):
        defaults = dict(lr=lr, eps=eps, clip_threshold=clip_threshold, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def _get_options(self, param_shape):
        return len(param_shape) >= 2

    def _rms(self, tensor):
        return tensor.norm(2) / (tensor.numel() ** 0.5)

    def _approx_sq_grad(self, exp_avg_sq_row, exp_avg_sq_col):
        r_factor = (exp_avg_sq_row / exp_avg_sq_row.mean(dim=-1, keepdim=True)).rsqrt_().unsqueeze(-1)
        c_factor = exp_avg_sq_col.unsqueeze(-2).rsqrt()
        return torch.mul(r_factor, c_factor)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                factored = self._get_options(grad.shape)
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(grad)
                    if factored:
                        state["exp_avg_sq_row"] = torch.zeros(grad.shape[:-1], dtype=p.dtype, device=p.device)
                        state["exp_avg_sq_col"] = torch.zeros(
                            grad.shape[:-2] + grad.shape[-1:], dtype=p.dtype, device=p.device
                        )
                        state["exp_avg_res_row"] = torch.zeros(grad.shape[:-1], dtype=p.dtype, device=p.device)
                        state["exp_avg_res_col"] = torch.zeros(
                            grad.shape[:-2] + grad.shape[-1:], dtype=p.dtype, device=p.device
                        )
                    else:
                        state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                update = (grad**2) + group["eps"][0]
                if factored:
                    state["exp_avg_sq_row"].mul_(group["betas"][1]).add_(
                        update.mean(dim=-1), alpha=1.0 - group["betas"][1]
                    )
                    state["exp_avg_sq_col"].mul_(group["betas"][1]).add_(
                        update.mean(dim=-2), alpha=1.0 - group["betas"][1]
                    )
                    update = self._approx_sq_grad(state["exp_avg_sq_row"], state["exp_avg_sq_col"])
                    update.mul_(grad)
                else:
                    state["exp_avg_sq"].mul_(group["betas"][1]).add_(update, alpha=1.0 - group["betas"][1])
                    update = state["exp_avg_sq"].rsqrt().mul_(grad)
                update.div_((self._rms(update) / group["clip_threshold"]).clamp_(min=1.0))
                state["exp_avg"].mul_(group["betas"][0]).add_(update, alpha=1.0 - group["betas"][0])
                res = (update - state["exp_avg"]) ** 2 + group["eps"][1]
                if factored:
                    state["exp_avg_res_row"].mul_(group["betas"][2]).add_(
                        res.mean(dim=-1), alpha=1.0 - group["betas"][2]
                    )
                    state["exp_avg_res_col"].mul_(group["betas"][2]).add_(
                        res.mean(dim=-2), alpha=1.0 - group["betas"][2]
                    )
                    update = self._approx_sq_grad(state["exp_avg_res_row"], state["exp_avg_res_col"]).mul_(
                        state["exp_avg"]
                    )
                else:
                    update = state["exp_avg"].clone()
                if group["weight_decay"] != 0:
                    p.data.add_(p.data, alpha=-group["weight_decay"] * group["lr"])
                update.mul_(group["lr"])
                p.data.add_(-update)
        return loss


def _init_gloo(rank: int, world_size: int, rendezvous: str) -> None:
    dist.init_process_group(backend="gloo", init_method=rendezvous, rank=rank, world_size=world_size)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("grad_scale", [0.0, 1e-4, 1.0, 1e4])
def test_came_low_precision_stability_and_state_dtypes(dtype, grad_scale):
    torch.manual_seed(42)
    p2d = nn.Parameter(torch.randn(32, 48, dtype=dtype) * 0.5)
    p3d = nn.Parameter(torch.randn(4, 8, 6, dtype=dtype) * 0.5)
    p1d = nn.Parameter(torch.randn(32, dtype=dtype) * 0.5)
    opt = CAME([p2d, p3d, p1d], lr=1e-3, weight_decay=0.01)

    for step_idx in range(4):
        scale = grad_scale * (step_idx + 1) * 0.5
        for p in (p2d, p3d, p1d):
            if scale == 0.0:
                p.grad = torch.zeros_like(p)
            else:
                g = (torch.randn_like(p, dtype=torch.float32) * scale).clamp(
                    min=-torch.finfo(dtype).max * 0.9, max=torch.finfo(dtype).max * 0.9
                )
                p.grad = g.to(dtype)
        opt.step()
        for p in (p2d, p3d, p1d):
            assert torch.isfinite(p).all(), f"Non-finite param for dtype={dtype}, grad_scale={grad_scale}"
            for name, tensor in opt.state[p].items():
                if isinstance(tensor, torch.Tensor):
                    assert torch.isfinite(
                        tensor
                    ).all(), f"Non-finite state {name} for dtype={dtype}, scale={grad_scale}"

    # Factored and second-moment accumulators must use FP32 for fp16/bf16 while exp_avg preserves p.dtype
    for p in (p2d, p3d, p1d):
        assert opt.state[p]["exp_avg"].dtype == dtype
    expected_acc_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    for key in ("exp_avg_sq_row", "exp_avg_sq_col", "exp_avg_res_row", "exp_avg_res_col"):
        assert opt.state[p2d][key].dtype == expected_acc_dtype
        assert opt.state[p3d][key].dtype == expected_acc_dtype
    assert opt.state[p1d]["exp_avg_sq"].dtype == expected_acc_dtype


def test_came_fp32_matches_reference_multistep():
    torch.manual_seed(123)
    shapes = [(64, 48), (4, 8, 6), (2, 4, 3, 5), (48,)]
    params_new = [nn.Parameter(torch.randn(s)) for s in shapes]
    params_ref = [nn.Parameter(p.detach().clone()) for p in params_new]

    opt_new = CAME(params_new, lr=1e-3, weight_decay=0.01)
    opt_ref = _ReferenceCAME(params_ref, lr=1e-3, weight_decay=0.01)

    for _ in range(5):
        for pn, pr in zip(params_new, params_ref):
            g = torch.randn_like(pn)
            pn.grad = g.clone()
            pr.grad = g.clone()
        opt_new.step()
        opt_ref.step()

    for pn, pr in zip(params_new, params_ref):
        torch.testing.assert_close(pn, pr, rtol=1e-5, atol=1e-6)


def test_came_lr_validation_and_closure():
    p = nn.Parameter(torch.ones(8, 8))
    # Default lr=None is accepted
    opt_default = CAME([p])
    assert opt_default.param_groups[0]["lr"] == 1e-3

    # lr=0.0 is accepted and leaves parameter unchanged
    p_before = p.detach().clone()
    opt_zero = CAME([p], lr=0.0)
    p.grad = torch.ones_like(p)
    opt_zero.step()
    torch.testing.assert_close(p, p_before, rtol=0, atol=0)

    # Negative lr rejected
    with pytest.raises(AssertionError):
        CAME([p], lr=-1e-3)

    # Closure must run with grad enabled and return its loss
    opt = CAME([p], lr=1e-2)
    grad_enabled_in_closure = []

    def closure():
        grad_enabled_in_closure.append(torch.is_grad_enabled())
        loss = (p**2).sum()
        loss.backward()
        return loss

    loss = opt.step(closure=closure)
    assert grad_enabled_in_closure == [True]
    assert loss is not None and torch.isfinite(loss)
    assert not torch.allclose(p, p_before)


def _check_distributed_came_multistep_parity(
    rank: int, world_size: int, rendezvous: str, use_zero: bool, rows: int
) -> None:
    _init_gloo(rank, world_size, rendezvous)
    try:
        cols = 16
        rows_1d = rows * 2
        torch.manual_seed(7)
        w_full_init = torch.randn(rows, cols)
        b_full_init = torch.randn(rows_1d)

        # Single-device reference CAME
        w_ref = nn.Parameter(w_full_init.clone())
        b_ref = nn.Parameter(b_full_init.clone())
        opt_ref = CAME([w_ref, b_ref], lr=1e-3, weight_decay=0.01)

        # DistributedCAME with ZeRO flattening across world_size ranks
        w_local_data = (
            _split(w_full_init.view(-1).clone(), dim=0, process_group=dist.group.WORLD)
            if use_zero
            else w_full_init.clone()
        )
        b_local_data = (
            _split(b_full_init.view(-1).clone(), dim=0, process_group=dist.group.WORLD)
            if use_zero
            else b_full_init.clone()
        )
        w_local = nn.Parameter(w_local_data)
        b_local = nn.Parameter(b_local_data)
        opt_dist = DistributedCAME([w_local, b_local], lr=1e-3, weight_decay=0.01)

        # Map local shards back to full working param shapes for setup_distributed
        w_work_ref = nn.Parameter(torch.empty(rows, cols))
        b_work_ref = nn.Parameter(torch.empty(rows_1d))
        shard_map = {id(w_local): w_work_ref, id(b_local): b_work_ref}
        opt_dist.setup_distributed(
            tp_group=None,
            dp_group=dist.group.WORLD if use_zero else None,
            shard_to_working_param=shard_map if use_zero else {},
            use_zero=use_zero,
        )

        # Verify factored 2D + unfactored 1D across 4 steps (step >= 2 catches state aliasing)
        for step_idx in range(4):
            torch.manual_seed(1000 + step_idx)
            g_w = torch.randn(rows, cols)
            g_b = torch.randn(rows_1d)
            w_ref.grad = g_w.clone()
            b_ref.grad = g_b.clone()
            opt_ref.step()

            w_local.grad = (
                _split(g_w.view(-1).clone(), dim=0, process_group=dist.group.WORLD) if use_zero else g_w.clone()
            )
            b_local.grad = (
                _split(g_b.view(-1).clone(), dim=0, process_group=dist.group.WORLD) if use_zero else g_b.clone()
            )
            opt_dist.step()

            # Verify exp_avg_sq_row and exp_avg_res_row are NOT aliased on step >= 2
            if step_idx >= 1:
                assert opt_dist.state[w_local]["exp_avg_res_row"] is not opt_dist.state[w_local]["exp_avg_sq_row"]
                assert opt_dist.state[w_local]["exp_avg_res_col"] is not opt_dist.state[w_local]["exp_avg_sq_col"]

        # Gather distributed params & states back to rank 0 and compare with single-device CAME
        w_gathered = (
            _gather(w_local.detach(), dim=0, process_group=dist.group.WORLD).view(rows, cols)
            if use_zero
            else w_local.detach()
        )
        b_gathered = (
            _gather(b_local.detach(), dim=0, process_group=dist.group.WORLD).view(rows_1d)
            if use_zero
            else b_local.detach()
        )
        b_exp_avg_gathered = (
            _gather(opt_dist.state[b_local]["exp_avg"], dim=0, process_group=dist.group.WORLD).view(rows_1d)
            if use_zero
            else opt_dist.state[b_local]["exp_avg"]
        )
        sq_row_dist = opt_dist.state[w_local]["exp_avg_sq_row"]
        res_row_dist = opt_dist.state[w_local]["exp_avg_res_row"]
        if use_zero and rows % world_size == 0:
            sq_row_full = _gather(sq_row_dist, dim=0, process_group=dist.group.WORLD)
            res_row_full = _gather(res_row_dist, dim=0, process_group=dist.group.WORLD)
        else:
            sq_row_full = sq_row_dist
            res_row_full = res_row_dist
        if rank == 0:
            torch.testing.assert_close(w_gathered, w_ref.detach(), rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(b_gathered, b_ref.detach(), rtol=1e-5, atol=1e-6)
            # Confirm 1D exp_avg was NOT mutated by lr scaling
            torch.testing.assert_close(b_exp_avg_gathered, opt_ref.state[b_ref]["exp_avg"], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(sq_row_full, opt_ref.state[w_ref]["exp_avg_sq_row"], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(res_row_full, opt_ref.state[w_ref]["exp_avg_res_row"], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(
                opt_dist.state[w_local]["exp_avg_sq_col"], opt_ref.state[w_ref]["exp_avg_sq_col"], rtol=1e-5, atol=1e-6
            )
            torch.testing.assert_close(
                opt_dist.state[w_local]["exp_avg_res_col"],
                opt_ref.state[w_ref]["exp_avg_res_col"],
                rtol=1e-5,
                atol=1e-6,
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("use_zero", [True, False])
@pytest.mark.parametrize("rows", [16, 15])
def test_distributed_came_multistep_parity(tmp_path, use_zero, rows):
    rdzv = (tmp_path / f"rdzv_{use_zero}_{rows}").as_uri()
    mp.spawn(
        _check_distributed_came_multistep_parity,
        args=(2, rdzv, use_zero, rows),
        nprocs=2,
    )


def _check_distributed_came_tp_dp_parity(rank: int, world_size: int, rendezvous: str) -> None:
    from types import SimpleNamespace

    _init_gloo(rank, world_size, rendezvous)
    try:
        # 2D mesh: TP=2 (dim 0), DP=2 (dim 1)
        tp_group = [dist.new_group([0, 1]), dist.new_group([2, 3])][rank // 2]
        dp_group = [dist.new_group([0, 2]), dist.new_group([1, 3])][rank % 2]
        tp_rank = dist.get_rank(tp_group)
        dp_rank = dist.get_rank(dp_group)

        # Col-parallel: full [16, 16], TP shards dim 1 -> [16, 8], DP splits dim 0 -> [8, 8]
        # Row-parallel (indivisible DP): full [12, 16], TP shards dim 0 -> [6, 16], 6 % 2 != 0 -> DP gathers full [6, 16]
        rows_col, cols_col = 16, 16
        rows_row, cols_row = 12, 16

        torch.manual_seed(11)
        w_col_init = torch.randn(rows_col, cols_col)
        w_row_init = torch.randn(rows_row, cols_row)

        w_col_ref = nn.Parameter(w_col_init.clone())
        w_row_ref = nn.Parameter(w_row_init.clone())
        opt_ref = CAME([w_col_ref, w_row_ref], lr=1e-3)

        col_local = _split(_split(w_col_init.clone(), dim=0, process_group=dp_group), dim=1, process_group=tp_group)
        row_tp_shard = _split(w_row_init.clone(), dim=0, process_group=tp_group)
        row_local = _split(row_tp_shard.view(-1), dim=0, process_group=dp_group)

        w_col_local = nn.Parameter(col_local.reshape(-1))
        w_row_local = nn.Parameter(row_local)

        col_work = nn.Parameter(torch.empty(rows_col, cols_col // 2))
        col_work.dist_layout = SimpleNamespace(sharding_spec=SimpleNamespace(sharding_sequence=("R", "S1")))
        row_work = nn.Parameter(torch.empty(rows_row // 2, cols_row))
        row_work.dist_layout = SimpleNamespace(sharding_spec=SimpleNamespace(sharding_sequence=("S0", "R")))

        opt_dist = DistributedCAME([w_col_local, w_row_local], lr=1e-3)
        opt_dist.setup_distributed(
            tp_group=tp_group,
            dp_group=dp_group,
            shard_to_working_param={id(w_col_local): col_work, id(w_row_local): row_work},
            use_zero=True,
        )

        for step_idx in range(4):
            torch.manual_seed(2000 + step_idx)
            g_col = torch.randn(rows_col, cols_col)
            g_row = torch.randn(rows_row, cols_row)

            w_col_ref.grad = g_col.clone()
            w_row_ref.grad = g_row.clone()
            opt_ref.step()

            g_col_local = _split(_split(g_col.clone(), dim=0, process_group=dp_group), dim=1, process_group=tp_group)
            g_row_local = _split(
                _split(g_row.clone(), dim=0, process_group=tp_group).view(-1), dim=0, process_group=dp_group
            )
            w_col_local.grad = g_col_local.reshape(-1)
            w_row_local.grad = g_row_local
            opt_dist.step()

        # Gather both params along DP then TP and compare with single-device CAME
        col_gathered = _gather(
            _gather(w_col_local.detach(), dim=0, process_group=dp_group).view(rows_col, cols_col // 2),
            dim=1,
            process_group=tp_group,
        )
        row_gathered = _gather(
            _gather(w_row_local.detach(), dim=0, process_group=dp_group).view(rows_row // 2, cols_row),
            dim=0,
            process_group=tp_group,
        )
        if rank == 0:
            torch.testing.assert_close(col_gathered, w_col_ref.detach(), rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(row_gathered, w_row_ref.detach(), rtol=1e-5, atol=1e-6)
    finally:
        dist.destroy_process_group()


def test_distributed_came_tp_dp_col_and_row_parallel_parity(tmp_path):
    rdzv = (tmp_path / "rdzv_tp_dp").as_uri()
    mp.spawn(_check_distributed_came_tp_dp_parity, args=(4, rdzv), nprocs=4)


@pytest.mark.parametrize("grad_scale", [1e-4, 1e4])
def test_distributed_came_fp16_stability(tmp_path, grad_scale):
    rdzv = (tmp_path / f"rdzv_fp16_{grad_scale}").as_uri()
    mp.spawn(
        _check_distributed_came_fp16,
        args=(2, rdzv, grad_scale),
        nprocs=2,
    )


def _check_distributed_came_fp16(rank: int, world_size: int, rendezvous: str, grad_scale: float) -> None:
    _init_gloo(rank, world_size, rendezvous)
    try:
        torch.manual_seed(99)
        w_local = nn.Parameter(
            _split(torch.randn(16, 16, dtype=torch.float16).view(-1), dim=0, process_group=dist.group.WORLD)
        )
        opt_dist = DistributedCAME([w_local], lr=1e-3)
        w_work = nn.Parameter(torch.empty(16, 16, dtype=torch.float16))
        opt_dist.setup_distributed(
            tp_group=None,
            dp_group=dist.group.WORLD,
            shard_to_working_param={id(w_local): w_work},
            use_zero=True,
        )
        for _ in range(3):
            torch.manual_seed(200 + rank)
            g_fp16 = (
                (torch.randn(16, 16) * grad_scale)
                .clamp(min=-torch.finfo(torch.float16).max * 0.9, max=torch.finfo(torch.float16).max * 0.9)
                .to(torch.float16)
            )
            w_local.grad = _split(g_fp16.view(-1), dim=0, process_group=dist.group.WORLD)
            opt_dist.step()
            assert torch.isfinite(w_local).all()
            for k, v in opt_dist.state[w_local].items():
                if isinstance(v, torch.Tensor):
                    assert torch.isfinite(v).all(), f"Non-finite state {k}"
        # Verify step 2+ states are distinct tensors
        assert opt_dist.state[w_local]["exp_avg_res_row"] is not opt_dist.state[w_local]["exp_avg_sq_row"]
    finally:
        dist.destroy_process_group()


def test_came_single_step_allocation_reduction():
    p = nn.Parameter(torch.randn(512, 512))
    opt = CAME([p], lr=1e-3)
    p.grad = torch.randn_like(p)
    # Warmup state allocation
    opt.step()
    p.grad = torch.randn_like(p)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
        opt.step()
    total_alloc_bytes = sum(e.cpu_memory_usage for e in prof.key_averages() if e.cpu_memory_usage > 0)
    # 512x512 FP32 = 1 MiB; single reused scratch buffer + 1D reductions allocates ~4-6 MiB vs ~32+ MiB in baseline
    assert (
        total_alloc_bytes < 12 * 1024 * 1024
    ), f"Excessive CPU allocation traffic: {total_alloc_bytes / (1024**2):.1f} MiB"
