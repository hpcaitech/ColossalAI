# Copied from https://github.com/yangluo7/CAME/blob/master/came_pytorch/CAME.py
import torch
import torch.optim


def _compute_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


def _accum_squared_row_col_(buf: torch.Tensor, src: torch.Tensor, eps: float):
    """Compute (mean(src**2, dim=-1) + eps, mean(src**2, dim=-2) + eps) in-place using ``buf``."""
    if buf.untyped_storage().data_ptr() == src.untyped_storage().data_ptr():
        if buf.ndim != src.ndim:
            buf = buf.view_as(src)
        buf.mul_(buf)
    elif buf.dtype != src.dtype:
        buf.copy_(src)
        buf.mul_(buf)
    else:
        torch.mul(src, src, out=buf)
    row_mean = buf.mean(dim=-1)
    row_mean.add_(eps)
    col_mean = buf.mean(dim=-2)
    col_mean.add_(eps)
    return row_mean, col_mean


class CAME(torch.optim.Optimizer):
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
        super(CAME, self).__init__(params, defaults)

    @property
    def supports_memory_efficient_fp16(self):
        return True

    @property
    def supports_flat_params(self):
        return False

    def _get_options(self, param_shape):
        factored = len(param_shape) >= 2
        return factored

    def _rms(self, tensor):
        return tensor.norm(2) / (tensor.numel() ** 0.5)

    def _approx_sq_grad(self, exp_avg_sq_row, exp_avg_sq_col, out=None):
        tiny = torch.finfo(exp_avg_sq_row.dtype).tiny
        denom = exp_avg_sq_row.mean(dim=-1, keepdim=True).clamp_(min=tiny)
        r_factor = (exp_avg_sq_row / denom).rsqrt_().unsqueeze(-1)
        c_factor = exp_avg_sq_col.clamp(min=tiny).unsqueeze(-2).rsqrt()
        if out is not None:
            return torch.mul(r_factor, c_factor, out=out)
        return torch.mul(r_factor, c_factor)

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
            one_minus_beta3 = 1.0 - beta3

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("CAME does not support sparse gradients.")

                state = self.state[p]
                grad_shape = grad.shape
                factored = self._get_options(grad_shape)
                c_dtype = _compute_dtype(p.dtype)
                low_precision = c_dtype != p.dtype

                # State Initialization
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(grad)
                    if factored:
                        state["exp_avg_sq_row"] = torch.zeros(grad_shape[:-1], dtype=c_dtype, device=p.device)
                        state["exp_avg_sq_col"] = torch.zeros(
                            grad_shape[:-2] + grad_shape[-1:], dtype=c_dtype, device=p.device
                        )
                        state["exp_avg_res_row"] = torch.zeros(grad_shape[:-1], dtype=c_dtype, device=p.device)
                        state["exp_avg_res_col"] = torch.zeros(
                            grad_shape[:-2] + grad_shape[-1:], dtype=c_dtype, device=p.device
                        )
                    else:
                        state["exp_avg_sq"] = torch.zeros(grad_shape, dtype=c_dtype, device=p.device)

                state["step"] += 1
                exp_avg = state["exp_avg"]
                buf = torch.empty(grad_shape, dtype=c_dtype, device=grad.device)

                if factored:
                    exp_avg_sq_row = state["exp_avg_sq_row"]
                    exp_avg_sq_col = state["exp_avg_sq_col"]

                    row_sq, col_sq = _accum_squared_row_col_(buf, grad, eps=eps0)
                    exp_avg_sq_row.mul_(beta2).add_(row_sq, alpha=one_minus_beta2)
                    exp_avg_sq_col.mul_(beta2).add_(col_sq, alpha=one_minus_beta2)

                    # Approximation of exponential moving average of square of gradient
                    self._approx_sq_grad(exp_avg_sq_row, exp_avg_sq_col, out=buf)
                    buf.mul_(grad)
                    rms = self._rms(buf)
                    if rms > clip_threshold:
                        buf.div_(rms / clip_threshold)

                    if low_precision:
                        exp_avg.mul_(beta1).add_(buf.to(p.dtype), alpha=one_minus_beta1)
                    else:
                        exp_avg.mul_(beta1).add_(buf, alpha=one_minus_beta1)

                    # Confidence-guided strategy: instability in-place in buf
                    buf.sub_(exp_avg)
                    row_res, col_res = _accum_squared_row_col_(buf, buf, eps=eps1)
                    exp_avg_res_row = state["exp_avg_res_row"]
                    exp_avg_res_col = state["exp_avg_res_col"]
                    exp_avg_res_row.mul_(beta3).add_(row_res, alpha=one_minus_beta3)
                    exp_avg_res_col.mul_(beta3).add_(col_res, alpha=one_minus_beta3)

                    self._approx_sq_grad(exp_avg_res_row, exp_avg_res_col, out=buf)
                    buf.mul_(exp_avg)
                    update = buf.to(p.dtype) if low_precision else buf
                else:
                    exp_avg_sq = state["exp_avg_sq"]
                    buf.copy_(grad)
                    buf.mul_(buf).add_(eps0)
                    exp_avg_sq.mul_(beta2).add_(buf, alpha=one_minus_beta2)
                    tiny = torch.finfo(c_dtype).tiny
                    buf.copy_(exp_avg_sq).clamp_(min=tiny).rsqrt_().mul_(grad)
                    rms = self._rms(buf)
                    if rms > clip_threshold:
                        buf.div_(rms / clip_threshold)
                    if low_precision:
                        exp_avg.mul_(beta1).add_(buf.to(p.dtype), alpha=one_minus_beta1)
                    else:
                        exp_avg.mul_(beta1).add_(buf, alpha=one_minus_beta1)
                    update = exp_avg

                if weight_decay != 0:
                    p.add_(p, alpha=-weight_decay * lr)
                p.add_(update, alpha=-lr)

        return loss
