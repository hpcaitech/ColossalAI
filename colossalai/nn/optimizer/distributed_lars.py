from typing import Dict, Optional

import torch
import torch.distributed as dist
from colossalai.accelerator import get_accelerator
from colossalai.interface.optimizer import DistributedOptim
from colossalai.tensor.d_tensor import is_distributed_tensor

__all__ = ["DistributedLars"]


class DistributedLars(DistributedOptim):
    """LARS optimizer with global trust-ratio norms for TP and ZeRO."""

    def __init__(
        self,
        params,
        lr=1e-3,
        momentum=0,
        eeta=1e-3,
        weight_decay=0,
        epsilon=0.0,
    ):
        if not isinstance(lr, float) or lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if not 0 < eeta <= 1:
            raise ValueError(f"Invalid eeta: {eeta}")
        if epsilon < 0:
            raise ValueError(f"Invalid epsilon: {epsilon}")

        self.shard_to_working_param = {}
        self.padding_map = {}
        self.tp_group = None
        self.dp_group = None
        self.tp_size = 1
        self.dp_size = 1
        self.is_zero = False
        self.is_dist = {}

        defaults = dict(
            lr=lr,
            momentum=momentum,
            eeta=eeta,
            weight_decay=weight_decay,
            epsilon=epsilon,
            lars=True,
        )
        super().__init__(params, defaults)

    def setup_distributed(
        self,
        tp_group: Optional[dist.ProcessGroup] = None,
        dp_group: Optional[dist.ProcessGroup] = None,
        shard_to_working_param: Optional[Dict] = None,
        padding_map=None,
        is_zero: bool = False,
    ):
        self.tp_group = tp_group
        self.dp_group = dp_group
        self.tp_size = dist.get_world_size(tp_group) if tp_group is not None else 1
        self.dp_size = dist.get_world_size(dp_group) if dp_group is not None else 1
        self.shard_to_working_param = shard_to_working_param or {}
        self.padding_map = padding_map or {}
        self.is_zero = is_zero

        for group in self.param_groups:
            for p in group["params"]:
                working_param = self.shard_to_working_param.get(id(p), p)
                self.shard_to_working_param[id(p)] = working_param
                self.is_dist[p] = is_distributed_tensor(working_param)

    @staticmethod
    def _local_tensor(tensor):
        # ColossalAI custom DTensor stores its local shard directly.
        return tensor

    @staticmethod
    def _collective_device(group):
        if dist.get_backend(group) == dist.Backend.GLOO:
            return torch.device("cpu")
        return get_accelerator().get_current_device()

    def _get_trust_ratio(self, p, grad, eeta, weight_decay, epsilon):
        working_param = self.shard_to_working_param.get(id(p), p)

        param_local = self._local_tensor(working_param).detach()
        grad_local = self._local_tensor(grad).detach()

        # FP32 accumulation prevents FP16/BF16 norm overflow.
        param_sum = param_local.float().square().sum()
        grad_flat = grad_local.float().reshape(-1)

        if self.is_zero and self.dp_size > 1:
            padding = self.padding_map.get(id(working_param), 0)
            if padding and dist.get_rank(self.dp_group) == self.dp_size - 1:
                grad_flat = grad_flat[:-padding]

            grad_sum = grad_flat.square().sum()

            # DP collective: select a device supported by its backend.
            dp_device = self._collective_device(self.dp_group)
            grad_sum = grad_sum.to(dp_device)
            dist.all_reduce(grad_sum, group=self.dp_group)
        else:
            grad_sum = grad_flat.square().sum()

        if self.tp_size > 1 and (self.is_dist.get(p, False) or self.is_zero):
            # TP collective may use a different backend/device from DP.
            tp_device = self._collective_device(self.tp_group)
            sums = torch.stack(
                (param_sum.to(tp_device), grad_sum.to(tp_device))
            )
            dist.all_reduce(sums, group=self.tp_group)
            param_sum, grad_sum = sums.unbind()

        w_norm = param_sum.sqrt()
        g_norm = grad_sum.sqrt()

        if w_norm.item() > 0 and g_norm.item() > 0:
            trust_ratio = eeta * w_norm / (
                g_norm + weight_decay * w_norm + epsilon
            )
        else:
            trust_ratio = torch.ones_like(w_norm)

        return trust_ratio.clamp_(0.0, 50.0).item()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]
            eeta = group["eeta"]
            lr = group["lr"]
            lars = group["lars"]
            epsilon = group["epsilon"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                if p.grad.is_sparse:
                    raise RuntimeError("LARS does not support sparse gradients.")

                grad = p.grad
                scaled_lr = lr

                if lars:
                    trust_ratio = self._get_trust_ratio(
                        p, grad, eeta, weight_decay, epsilon
                    )
                    scaled_lr *= trust_ratio

                    if weight_decay != 0:
                        grad = grad.add(p, alpha=weight_decay)

                grad = torch.clamp(grad, -10.0, 10.0)

                if momentum != 0:
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = grad.clone().detach()
                    else:
                        state["momentum_buffer"].mul_(momentum).add_(grad)

                    grad = state["momentum_buffer"]

                p.add_(grad, alpha=-scaled_lr)

        return loss
