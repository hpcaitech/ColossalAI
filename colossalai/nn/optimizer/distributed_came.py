from typing import Dict

import torch
import torch.distributed as dist

from colossalai.interface.optimizer import DistributedOptim
from colossalai.nn.optimizer.came import _accum_squared_row_col_, _compute_dtype
from colossalai.shardformer.layer._operation import _gather, _split
from colossalai.tensor.d_tensor import get_sharding_spec, is_distributed_tensor


class DistributedCAME(DistributedOptim):
    """Implements CAME algorithm.
    This implementation is based on:
    `CAME: Confidence-guided Adaptive Memory Efficient Optimization`
    Args:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        lr (float, optional): external learning rate (default: None)
        eps (tuple[float, float]): regularization constants for square gradient
            and instability respectively (default: (1e-30, 1e-16))
        clip_threshold (float): threshold of root-mean-square of
            final gradient update (default: 1.0)
        betas (tuple[float, float, float]): coefficient used for computing running averages of
        update, square gradient and instability (default: (0.9, 0.999, 0.9999)))
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
    """

    def __init__(
        self,
        params,
        lr=None,
        eps=(1e-30, 1e-16),
        clip_threshold=1.0,
        betas=(0.9, 0.999, 0.9999),
        weight_decay=0.0,
    ):
        if lr is None:
            lr = 1e-3
        assert lr >= 0.0, f"Invalid learning rate: {lr}"
        assert all([0.0 <= beta <= 1.0 for beta in betas])

        defaults = dict(
            lr=lr,
            eps=eps,
            clip_threshold=clip_threshold,
            betas=betas,
            weight_decay=weight_decay,
        )

        self.tp_size = 1
        self.tp_group = None
        self.dp_size = 1
        self.dp_group = None
        self.shard_to_working_param = None  # Dict{id:shape}, sample {id(param): torch.tensor}
        self.use_zero = True

        self.param_is_dtensor_dict = {}  # {id(p): True/False}
        self.grad_shape_dict = {}  # {id(p): master param shape}
        self.factored_dict = {}  # {id(p): True/False}
        self.use_first_moment_dict = {}  # {id(p): True/False}
        self.shard_spec_dict = {}  # {id(p): ShardSpec}

        super(DistributedCAME, self).__init__(params, defaults)

    @property
    def supports_memory_efficient_fp16(self):
        return True

    @property
    def supports_flat_params(self):
        return False

    def setup_distributed(
        self,
        tp_group: dist.ProcessGroup = None,
        dp_group: dist.ProcessGroup = None,
        shard_to_working_param: Dict = None,
        padding_map=None,
        use_zero: bool = True,
    ) -> None:
        """
        Inject features to the Optimizer

        Args:
            tp_group: The devices group for tensor parallel;
            dp_group: The devices group for data parallel;
            shard_to_working_param (Dict): ZeRO 2 feeds the optimizer a sharded param view as grads are sharded.
                This maps from id(view) to working params used in forward & backward.
            padding_map: Interface placeholder
            use_zero: Whether or not to use zero;

        """
        self.tp_group = tp_group  # "Expected row process group"
        self.dp_group = dp_group
        if self.tp_group is not None:
            self.tp_size = dist.get_world_size(self.tp_group)
        if self.dp_group is not None:
            self.dp_size = dist.get_world_size(self.dp_group)
        self.use_zero = use_zero

        self.shard_to_working_param = shard_to_working_param if shard_to_working_param is not None else {}
        # grad is None, cause we dont setup now
        for group in self.param_groups:
            for p in group["params"]:
                # w/o ZeRO: master param = working param
                self.shard_to_working_param[id(p)] = self.shard_to_working_param.get(id(p), p)
                self.param_is_dtensor_dict[id(p)] = is_distributed_tensor(self.shard_to_working_param[id(p)])
                self.grad_shape_dict[id(p)] = self.shard_to_working_param[id(p)].shape
                # Avoid row parallel lead H=1, then factored param is determined as not factored;
                if self.param_is_dtensor_dict[id(p)]:
                    self.shard_spec_dict[id(p)] = get_sharding_spec(self.shard_to_working_param[id(p)])
                    if self.shard_spec_dict[id(p)].sharding_sequence[0] == "R":
                        self.factored_dict[id(p)] = True
                    elif self.shard_spec_dict[id(p)].sharding_sequence[-1] == "R":
                        self.factored_dict[id(p)] = True
                    else:
                        self.factored_dict[id(p)] = self._get_options(self.grad_shape_dict[id(p)])

                else:
                    self.shard_spec_dict[id(p)] = None
                    self.factored_dict[id(p)] = self._get_options(self.grad_shape_dict[id(p)])

    @staticmethod
    def _get_options(param_shape):
        factored = len(param_shape) >= 2
        return factored

    @staticmethod
    def _rms(tensor, param_is_dtensor, use_zero, tp_size, dp_size, tp_group, dp_group):
        tensor_sum = tensor.norm(2).pow_(2)
        num_of_element = tensor.numel()

        if param_is_dtensor and tp_size > 1:
            # reduce tensor_sum from tp_group
            dist.all_reduce(tensor_sum, group=tp_group)
            num_of_element = num_of_element * tp_size
        if use_zero and dp_size > 1:
            dist.all_reduce(tensor_sum, group=dp_group)
            num_of_element = num_of_element * dp_size
        rms = (tensor_sum / num_of_element).sqrt()
        return rms

    @staticmethod
    def _approx_sq_grad(exp_avg_sq_row, exp_avg_sq_col, out=None):
        tiny = torch.finfo(exp_avg_sq_row.dtype).tiny
        denom = exp_avg_sq_row.mean(dim=-1, keepdim=True).clamp_(min=tiny)
        r_factor = (exp_avg_sq_row / denom).rsqrt_().unsqueeze(-1)
        c_factor = exp_avg_sq_col.clamp(min=tiny).unsqueeze(-2).rsqrt()
        if out is not None:
            return torch.mul(r_factor, c_factor, out=out)
        return torch.mul(r_factor, c_factor)

    # approx_sq_grad for row parallel weight
    @staticmethod
    def _approx_sq_grad_row_parallel(exp_avg_sq_row, exp_avg_sq_col, sq_row_mean, out=None):
        tiny = torch.finfo(exp_avg_sq_row.dtype).tiny
        r_factor = (exp_avg_sq_row / sq_row_mean.clamp(min=tiny)).rsqrt_().unsqueeze(-1)
        c_factor = exp_avg_sq_col.clamp(min=tiny).unsqueeze(-2).rsqrt()
        if out is not None:
            return torch.mul(r_factor, c_factor, out=out)
        return torch.mul(r_factor, c_factor)

    def _reduce_col_and_row_mean_(
        self,
        state_row: torch.Tensor,
        state_col: torch.Tensor,
        reduce_col_tp: bool,
        reduce_col_dp: bool,
        reduce_row_tp: bool,
        reduce_row_dp: bool,
    ) -> torch.Tensor:
        """Reduce column moments across distributed axes and compute the exact global row mean."""
        if reduce_col_tp and self.tp_size > 1:
            dist.all_reduce(state_col, group=self.tp_group)
            state_col.div_(self.tp_size)
        if reduce_col_dp and self.dp_size > 1:
            dist.all_reduce(state_col, group=self.dp_group)
            state_col.div_(self.dp_size)

        row_sum = state_row.sum(dtype=torch.float32) if state_row.dtype != torch.float64 else state_row.sum()
        if reduce_row_tp and self.tp_size > 1:
            dist.all_reduce(row_sum, group=self.tp_group)
        if reduce_row_dp and self.dp_size > 1:
            dist.all_reduce(row_sum, group=self.dp_group)
        total_rows = state_row.numel()
        if reduce_row_dp and self.dp_size > 1:
            total_rows *= self.dp_size
        if reduce_row_tp and self.tp_size > 1:
            total_rows *= self.tp_size
        return (row_sum / total_rows).to(state_row.dtype)

    @staticmethod
    def _apply_factor_update_(
        buf: torch.Tensor,
        target: torch.Tensor,
        r_state: torch.Tensor,
        c_state: torch.Tensor,
        sq_row_mean: torch.Tensor,
    ) -> None:
        """Write ``approx_sq_grad * target`` into ``buf`` in-place."""
        tiny = torch.finfo(r_state.dtype).tiny
        r_factor = (r_state / sq_row_mean.clamp(min=tiny)).rsqrt().unsqueeze(-1)
        c_factor = c_state.clamp(min=tiny).unsqueeze(-2).rsqrt()
        torch.mul(r_factor, c_factor, out=buf)
        buf.mul_(target)

    def _col_parallel_factor(self, src, target, buf, state_row, state_col, grad_shape, beta_t, eps, c_dtype):
        one_minus_beta = 1.0 - beta_t
        if grad_shape[0] % self.dp_size != 0:
            src_full = _gather(input_=src, dim=-1, process_group=self.dp_group).view(-1, grad_shape[1])
            target_full = _gather(input_=target, dim=-1, process_group=self.dp_group).view(-1, grad_shape[1])
            buf_full = torch.empty(src_full.shape, dtype=c_dtype, device=src_full.device)
            row_sq, col_sq = _accum_squared_row_col_(buf_full, src_full, eps=eps)
            state_row.mul_(beta_t).add_(row_sq, alpha=one_minus_beta)
            state_col.mul_(beta_t).add_(col_sq, alpha=one_minus_beta)
            sq_row_mean = self._reduce_col_and_row_mean_(
                state_row, state_col, reduce_col_tp=True, reduce_col_dp=False, reduce_row_tp=False, reduce_row_dp=False
            )
            self._apply_factor_update_(buf_full, target_full, state_row, state_col, sq_row_mean)
            return buf_full.view(-1) if self.use_zero else buf_full

        src_2d = src.view(-1, grad_shape[1])
        target_2d = target.view(-1, grad_shape[1])
        row_sq, col_sq = _accum_squared_row_col_(buf, src_2d, eps=eps)
        state_row.mul_(beta_t).add_(row_sq, alpha=one_minus_beta)
        state_col.mul_(beta_t).add_(col_sq, alpha=one_minus_beta)
        if self.tp_size > 1:
            dist.all_reduce(state_row, group=self.tp_group)
            state_row.div_(self.tp_size)
        sq_row_mean = self._reduce_col_and_row_mean_(
            state_row, state_col, reduce_col_tp=False, reduce_col_dp=True, reduce_row_tp=False, reduce_row_dp=True
        )
        self._apply_factor_update_(buf, target_2d, state_row, state_col, sq_row_mean)
        return buf.view(-1) if self.use_zero else buf

    def _row_parallel_factor(self, src, target, buf, state_row, state_col, grad_shape, beta_t, eps, c_dtype):
        one_minus_beta = 1.0 - beta_t
        if grad_shape[0] % self.dp_size != 0:
            src_full = _gather(input_=src, dim=-1, process_group=self.dp_group).view(-1, grad_shape[1])
            target_full = _gather(input_=target, dim=-1, process_group=self.dp_group).view(-1, grad_shape[1])
            buf_full = torch.empty(src_full.shape, dtype=c_dtype, device=src_full.device)
            row_sq, col_sq = _accum_squared_row_col_(buf_full, src_full, eps=eps)
            state_row.mul_(beta_t).add_(row_sq, alpha=one_minus_beta)
            state_col.mul_(beta_t).add_(col_sq, alpha=one_minus_beta)
            sq_row_mean = self._reduce_col_and_row_mean_(
                state_row, state_col, reduce_col_tp=True, reduce_col_dp=False, reduce_row_tp=False, reduce_row_dp=False
            )
            self._apply_factor_update_(buf_full, target_full, state_row, state_col, sq_row_mean)
            if self.use_zero:
                return _split(input_=buf_full.view(-1), dim=-1, process_group=self.dp_group)
            return buf_full

        src_2d = src.view(-1, grad_shape[1])
        target_2d = target.view(-1, grad_shape[1])
        row_sq, col_sq = _accum_squared_row_col_(buf, src_2d, eps=eps)
        state_row.mul_(beta_t).add_(row_sq, alpha=one_minus_beta)
        state_col.mul_(beta_t).add_(col_sq, alpha=one_minus_beta)
        sq_row_mean = self._reduce_col_and_row_mean_(
            state_row, state_col, reduce_col_tp=True, reduce_col_dp=True, reduce_row_tp=True, reduce_row_dp=True
        )
        self._apply_factor_update_(buf, target_2d, state_row, state_col, sq_row_mean)
        return buf.view(-1) if self.use_zero else buf

    def _base_factor(self, src, target, buf, state_row, state_col, grad_shape, beta_t, eps, c_dtype):
        one_minus_beta = 1.0 - beta_t
        if self.use_zero:
            if grad_shape[0] % self.dp_size != 0:
                src_full = _gather(input_=src, dim=-1, process_group=self.dp_group).view(-1, grad_shape[1])
                target_full = _gather(input_=target, dim=-1, process_group=self.dp_group).view(-1, grad_shape[1])
                buf_full = torch.empty(src_full.shape, dtype=c_dtype, device=src_full.device)
                row_sq, col_sq = _accum_squared_row_col_(buf_full, src_full, eps=eps)
                state_row.mul_(beta_t).add_(row_sq, alpha=one_minus_beta)
                state_col.mul_(beta_t).add_(col_sq, alpha=one_minus_beta)
                sq_row_mean = self._reduce_col_and_row_mean_(
                    state_row,
                    state_col,
                    reduce_col_tp=True,
                    reduce_col_dp=False,
                    reduce_row_tp=False,
                    reduce_row_dp=False,
                )
                self._apply_factor_update_(buf_full, target_full, state_row, state_col, sq_row_mean)
                return _split(input_=buf_full.view(-1), dim=-1, process_group=self.dp_group)

            src_2d = src.view(-1, grad_shape[1])
            target_2d = target.view(-1, grad_shape[1])
            row_sq, col_sq = _accum_squared_row_col_(buf, src_2d, eps=eps)
            state_row.mul_(beta_t).add_(row_sq, alpha=one_minus_beta)
            state_col.mul_(beta_t).add_(col_sq, alpha=one_minus_beta)
            sq_row_mean = self._reduce_col_and_row_mean_(
                state_row, state_col, reduce_col_tp=True, reduce_col_dp=True, reduce_row_tp=False, reduce_row_dp=True
            )
            self._apply_factor_update_(buf, target_2d, state_row, state_col, sq_row_mean)
            return buf.view(-1)

        # base factor; no tp, no dp
        row_sq, col_sq = _accum_squared_row_col_(buf, src, eps=eps)
        state_row.mul_(beta_t).add_(row_sq, alpha=one_minus_beta)
        state_col.mul_(beta_t).add_(col_sq, alpha=one_minus_beta)
        sq_row_mean = state_row.mean()
        self._apply_factor_update_(buf, target, state_row, state_col, sq_row_mean)
        return buf

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step.
        Args:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2, beta3 = group["betas"]
            eps0, eps1 = group["eps"]
            clip_threshold = group["clip_threshold"]
            weight_decay = group["weight_decay"]
            one_minus_beta1 = 1.0 - beta1
            one_minus_beta2 = 1.0 - beta2

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("CAME does not support sparse gradients.")

                state = self.state[p]
                # Under zero the grad_shape is the original grad that is flattened and then cut (only one dimension)
                grad_shape = self.grad_shape_dict[id(p)]
                param_is_dtensor = self.param_is_dtensor_dict[id(p)]
                if param_is_dtensor:
                    grad_shape = self.shard_to_working_param.get(id(p)).shape  # tp shape (2 dim)
                factored = self.factored_dict[id(p)]
                shard_spec = self.shard_spec_dict[id(p)]

                c_dtype = _compute_dtype(p.dtype)
                low_precision = c_dtype != p.dtype

                # State Initialization
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    if factored:
                        if param_is_dtensor:
                            if shard_spec.sharding_sequence[0] == "R":  # Col Parallel
                                row_len = (
                                    grad_shape[0]
                                    if grad_shape[0] % self.dp_size != 0
                                    else grad_shape[0] // self.dp_size
                                )
                                state["exp_avg_sq_row"] = torch.zeros(row_len, device=p.device, dtype=c_dtype)
                                state["exp_avg_res_row"] = torch.zeros(row_len, device=p.device, dtype=c_dtype)
                                state["exp_avg_sq_col"] = torch.zeros(grad_shape[1], device=p.device, dtype=c_dtype)
                                state["exp_avg_res_col"] = torch.zeros(grad_shape[1], device=p.device, dtype=c_dtype)
                            elif shard_spec.sharding_sequence[-1] == "R":  # Row Parallel
                                row_len = (
                                    grad_shape[0]
                                    if grad_shape[0] % self.dp_size != 0
                                    else grad_shape[0] // self.dp_size
                                )
                                state["exp_avg_sq_row"] = torch.zeros(row_len, device=p.device, dtype=c_dtype)
                                state["exp_avg_res_row"] = torch.zeros(row_len, device=p.device, dtype=c_dtype)
                                state["exp_avg_sq_col"] = torch.zeros(grad_shape[1], device=p.device, dtype=c_dtype)
                                state["exp_avg_res_col"] = torch.zeros(grad_shape[1], device=p.device, dtype=c_dtype)
                        else:
                            if self.use_zero:
                                row_len = (
                                    grad_shape[0]
                                    if grad_shape[0] % self.dp_size != 0
                                    else grad_shape[0] // self.dp_size
                                )
                            else:
                                row_len = grad_shape[0]
                            state["exp_avg_sq_row"] = torch.zeros(row_len, device=grad.device, dtype=c_dtype)
                            state["exp_avg_res_row"] = torch.zeros(row_len, device=grad.device, dtype=c_dtype)
                            state["exp_avg_sq_col"] = torch.zeros(grad_shape[1], device=grad.device, dtype=c_dtype)
                            state["exp_avg_res_col"] = torch.zeros(grad_shape[1], device=grad.device, dtype=c_dtype)
                    else:
                        state["exp_avg_sq"] = torch.zeros(p.shape, dtype=c_dtype, device=p.device)
                    state["RMS"] = 0

                state["step"] += 1
                exp_avg = state["exp_avg"]

                if factored:
                    buf_rows = grad.numel() // grad_shape[1]
                    buf = torch.empty((buf_rows, grad_shape[1]), dtype=c_dtype, device=grad.device)
                    if param_is_dtensor:
                        if shard_spec.sharding_sequence[0] == "R":
                            update = self._col_parallel_factor(
                                grad,
                                grad,
                                buf,
                                state["exp_avg_sq_row"],
                                state["exp_avg_sq_col"],
                                grad_shape,
                                beta2,
                                eps0,
                                c_dtype,
                            )
                        elif shard_spec.sharding_sequence[-1] == "R":
                            update = self._row_parallel_factor(
                                grad,
                                grad,
                                buf,
                                state["exp_avg_sq_row"],
                                state["exp_avg_sq_col"],
                                grad_shape,
                                beta2,
                                eps0,
                                c_dtype,
                            )
                    else:
                        update = self._base_factor(
                            grad,
                            grad,
                            buf,
                            state["exp_avg_sq_row"],
                            state["exp_avg_sq_col"],
                            grad_shape,
                            beta2,
                            eps0,
                            c_dtype,
                        )
                else:
                    exp_avg_sq = state["exp_avg_sq"]
                    update = torch.empty(p.shape, dtype=c_dtype, device=p.device)
                    update.copy_(grad)
                    update.mul_(update).add_(eps0)
                    exp_avg_sq.mul_(beta2).add_(update, alpha=one_minus_beta2)
                    tiny = torch.finfo(c_dtype).tiny
                    update.copy_(exp_avg_sq).clamp_(min=tiny).rsqrt_().mul_(grad)

                rms = self._rms(
                    update,
                    param_is_dtensor,
                    self.use_zero,
                    self.tp_size,
                    self.dp_size,
                    self.tp_group,
                    self.dp_group,
                )
                if rms > clip_threshold:
                    update.div_(rms / clip_threshold)

                if low_precision:
                    exp_avg.mul_(beta1).add_(update.to(exp_avg.dtype), alpha=one_minus_beta1)
                else:
                    exp_avg.mul_(beta1).add_(update, alpha=one_minus_beta1)

                # Confidence-guided strategy: calculation of instability
                if factored:
                    update.sub_(exp_avg)
                    res_buf = update if (not self.use_zero or grad_shape[0] % self.dp_size == 0) else None
                    if param_is_dtensor:
                        if shard_spec.sharding_sequence[0] == "R":
                            update = self._col_parallel_factor(
                                update,
                                exp_avg,
                                res_buf,
                                state["exp_avg_res_row"],
                                state["exp_avg_res_col"],
                                grad_shape,
                                beta3,
                                eps1,
                                c_dtype,
                            )
                        elif shard_spec.sharding_sequence[-1] == "R":
                            update = self._row_parallel_factor(
                                update,
                                exp_avg,
                                res_buf,
                                state["exp_avg_res_row"],
                                state["exp_avg_res_col"],
                                grad_shape,
                                beta3,
                                eps1,
                                c_dtype,
                            )
                    else:
                        update = self._base_factor(
                            update,
                            exp_avg,
                            res_buf,
                            state["exp_avg_res_row"],
                            state["exp_avg_res_col"],
                            grad_shape,
                            beta3,
                            eps1,
                            c_dtype,
                        )
                else:
                    update = exp_avg

                if weight_decay != 0:
                    p.add_(p, alpha=-weight_decay * lr)
                if low_precision and update.dtype != p.dtype:
                    p.add_(update.to(p.dtype), alpha=-lr)
                else:
                    p.add_(update, alpha=-lr)
        return loss
