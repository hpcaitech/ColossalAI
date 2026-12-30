"""EPMoELayer: the expert-parallel part of an MoE block, shared by all models.

An MoE block is split into Router -> dispatch -> experts -> combine. Models keep their own router (top-k selection,
grouped routing, ...) and hand its result to this layer, which runs the other three steps with a pluggable
:class:`~colossalai.moe.dispatcher.Dispatcher` and :class:`~colossalai.moe.experts.Experts` backend.
"""

import math
from dataclasses import replace
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributed import ProcessGroup

from colossalai.tensor.moe_tensor.api import (
    ExpertGradScale,
    set_expert_grad_scale,
    set_moe_tensor_ep_fused,
    set_moe_tensor_ep_group,
)

from ._combine import validate_combine_mode
from ._expert_tp import shard_expert_parameter
from ._operation import EPGradScalerIn, EPGradScalerOut
from .dispatcher import Dispatcher, NCCLAllToAllDispatcher
from .experts import ActFn, Experts, GroupedMMExperts

__all__ = ["EPMoELayer"]


class EPMoELayer(nn.Module):
    """Routed experts of an MoE block with expert parallelism.

    Each rank of ``ep_group`` holds ``num_experts / ep_size`` consecutive experts as two parameters in the
    transformers v5 layout: ``gate_up_proj`` ``[E_local, 2 * intermediate_size, hidden_size]`` and ``down_proj``
    ``[E_local, hidden_size, intermediate_size]``.

    Gradient contract: the gradient of an expert weight on one rank sums the contributions of all tokens the EP group
    sent to it. Where its ``1 / ep_size`` factor is applied is recorded on both parameters
    (:class:`~colossalai.tensor.moe_tensor.api.ExpertGradScale`):

    - ``IN_FORWARD`` (default): this layer applies it in backward, like the existing EP models, so the current
      plugins average expert grads correctly.
    - ``IN_REDUCTION``: this layer does not; the gradient reduction must divide expert grads by
      ``replica_group_size * ep_size``. Only use it with a plugin that reads this tag, or expert grads are ``ep_size``
      times too large.

    Checkpoints: both parameters are marked ``ep_fused``, so ``MoECheckpointIO`` gathers the experts of all EP ranks
    into the full ``[num_experts, ...]`` tensors when saving, and loading such a tensor keeps this rank's experts only.

    Args:
        num_experts: total number of routed experts.
        hidden_size: model hidden size.
        intermediate_size: hidden size of each expert MLP.
        ep_group: expert parallel group; ``None`` means the default group unless
            the dispatcher explicitly requests local-only experts for data parallelism.
        act_fn: activation on the gate projection (SwiGLU: ``act_fn(gate) * up``).
        dispatcher: defaults to :class:`~colossalai.moe.dispatcher.NCCLAllToAllDispatcher`.
        experts: defaults to :class:`~colossalai.moe.experts.GroupedMMExperts`.
        expert_grad_scale: see the gradient contract above.
        backend: ``"torch"`` (default) or the experimental, explicit opt-in ``"npu"`` backend. Explicitly supplied
            ``dispatcher`` and ``experts`` take precedence. Selecting NPU never falls back to the eager backend.
        combine_mode: ``"fp32"`` (default) accumulates routed contributions in fp32; ``"hf_eager"`` follows the
            model-dtype contribution accumulation of HF eager experts. A custom dispatcher takes precedence, but an
            explicit ``"hf_eager"`` request requires its ``combine_mode`` attribute to match.
        tp_group: optional TP pair sharing the same routed tokens (requires EP=1). Each rank holds
            matching gate, up and down intermediate channels.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        ep_group: Optional[ProcessGroup] = None,
        act_fn: ActFn = F.silu,
        dispatcher: Optional[Dispatcher] = None,
        experts: Optional[Experts] = None,
        expert_grad_scale: ExpertGradScale = ExpertGradScale.IN_FORWARD,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        *,
        backend: str = "torch",
        combine_mode: str = "fp32",
        tp_group: Optional[ProcessGroup] = None,
    ):
        super().__init__()
        if backend not in ("torch", "npu"):
            raise ValueError(f"Unsupported MoE backend {backend!r}; expected 'torch' or 'npu'")
        combine_mode = validate_combine_mode(combine_mode)
        if (
            dispatcher is not None
            and combine_mode == "hf_eager"
            and getattr(dispatcher, "combine_mode", None) != combine_mode
        ):
            raise ValueError("An explicit hf_eager combine_mode requires a dispatcher with combine_mode='hf_eager'")
        self.backend = backend
        local_only = getattr(dispatcher, "local_only", False)
        if local_only and ep_group is not None:
            raise ValueError("local_only dispatch cannot use an expert parallel group")
        distributed = dist.is_initialized() and not local_only
        if ep_group is None and distributed:
            ep_group = dist.group.WORLD
        self.ep_group = ep_group
        self.ep_size = dist.get_world_size(ep_group) if distributed else 1
        self.ep_rank = dist.get_rank(ep_group) if distributed else 0
        self.tp_group = tp_group
        self.tp_size = dist.get_world_size(tp_group) if tp_group is not None else 1
        if self.tp_size > 1 and (self.tp_size != 2 or self.ep_size != 1):
            raise ValueError("Expert tensor parallelism requires TP=2 and EP=1")
        if intermediate_size % self.tp_size:
            raise ValueError("Expert intermediate size must be divisible by TP size")
        if num_experts % self.ep_size != 0:
            raise ValueError(f"num_experts ({num_experts}) must be divisible by the ep size ({self.ep_size})")
        self.num_experts = num_experts
        self.num_local_experts = num_experts // self.ep_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.act_fn = act_fn
        self.expert_grad_scale = ExpertGradScale(expert_grad_scale)
        if backend == "npu":
            # Optional dependencies are loaded by the NPU backends only when used.
            if dispatcher is None:
                from .npu_dispatcher import NPUAllToAllDispatcher

                dispatcher = NPUAllToAllDispatcher(num_experts, ep_group, combine_mode=combine_mode)
            if experts is None:
                from .npu_experts import NPUExperts

                experts = NPUExperts()
        self.dispatcher = (
            dispatcher
            if dispatcher is not None
            else NCCLAllToAllDispatcher(num_experts, ep_group, combine_mode=combine_mode)
        )
        self.combine_mode = getattr(self.dispatcher, "combine_mode", combine_mode)
        self.experts = experts if experts is not None else GroupedMMExperts()

        factory = dict(device=device, dtype=dtype)
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_local_experts, 2 * intermediate_size, hidden_size, **factory)
        )
        self.down_proj = nn.Parameter(torch.empty(self.num_local_experts, hidden_size, intermediate_size, **factory))
        self.reset_parameters()
        for name in ("gate_up_proj", "down_proj"):
            param = getattr(self, name)
            if self.tp_size > 1:
                shard_expert_parameter(param, self.tp_group, fused=(name == "gate_up_proj"))
            if not local_only:
                set_moe_tensor_ep_group(param, ep_group)
                set_moe_tensor_ep_fused(param)
                set_expert_grad_scale(param, self.expert_grad_scale)
        self.register_load_state_dict_pre_hook(self._slice_full_experts)

    @property
    def local_expert_range(self) -> range:
        """Global ids of the experts held by this rank."""
        start = self.ep_rank * self.num_local_experts
        return range(start, start + self.num_local_experts)

    def reset_parameters(self) -> None:
        # each expert initialised like nn.Linear
        for weight, fan_in in ((self.gate_up_proj, self.hidden_size), (self.down_proj, self.intermediate_size)):
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(weight, -bound, bound)

    @torch.no_grad()
    def load_full_weights(self, gate_up_proj: Tensor, down_proj: Tensor) -> None:
        """Copy this rank's experts out of the weights of all experts (``[E, 2I, H]`` and ``[E, H, I]``).

        Only ``.data`` is written, so the parameter objects that optimizers and ZeRO already hold stay valid.
        """
        local = slice(self.local_expert_range.start, self.local_expert_range.stop)
        for param, weight in ((self.gate_up_proj, gate_up_proj), (self.down_proj, down_proj)):
            param.copy_(param.shard_fn(weight) if self.tp_size > 1 else weight[local])

    def _slice_full_experts(
        self, module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        """Slice a full ``[num_experts, ...]`` checkpoint tensor down to this rank's experts before loading.

        A tensor that already has the local shape is loaded as is; any other shape is left for ``load_state_dict`` to
        report.
        """
        experts = self.local_expert_range
        for name in ("gate_up_proj", "down_proj"):
            key = prefix + name
            checkpoint_param = state_dict.get(key)
            local_param = getattr(self, name)
            if checkpoint_param is None or checkpoint_param.shape == local_param.shape:
                continue
            if checkpoint_param.ndim == 0:
                continue
            if self.tp_size > 1:
                full_shape = (
                    (self.num_experts, 2 * self.intermediate_size, self.hidden_size)
                    if name == "gate_up_proj"
                    else (self.num_experts, self.hidden_size, self.intermediate_size)
                )
                if checkpoint_param.shape == full_shape:
                    state_dict[key] = local_param.shard_fn(checkpoint_param)
                continue
            if checkpoint_param.shape[0] == self.num_experts and checkpoint_param.shape[1:] == local_param.shape[1:]:
                state_dict[key] = checkpoint_param[experts.start : experts.stop].contiguous()

    def forward(self, hidden_states: Tensor, topk_idx: Tensor, topk_weights: Tensor) -> Tensor:
        """Run the routed experts.

        Args:
            hidden_states: ``[..., hidden_size]`` input of the MoE block.
            topk_idx: ``[..., top_k]`` global expert ids chosen by the router for each token.
            topk_weights: ``[..., top_k]`` routing weights, combined according to ``combine_mode``. Weights that the
                router already rounded to the model dtype keep that rounding. Gradients flow back through them.

        Returns:
            Tensor of the shape and dtype of ``hidden_states``: per token, the weighted sum of its experts' outputs.
        """
        shape = hidden_states.shape
        top_k = topk_idx.size(-1)
        dispatched = self.dispatcher.dispatch(
            hidden_states.reshape(-1, self.hidden_size), topk_idx.reshape(-1, top_k), topk_weights.reshape(-1, top_k)
        )
        scale_in_forward = self.expert_grad_scale == ExpertGradScale.IN_FORWARD and self.ep_size > 1
        if scale_in_forward:
            # backward: divide the expert weight grads by ep_size, leave the input grads unchanged
            dispatched = replace(dispatched, tokens=EPGradScalerIn.apply(dispatched.tokens, self.ep_size))
        if self.tp_size > 1:
            from colossalai.shardformer.layer._operation import reduce_backward, reduce_forward

            dispatched = replace(dispatched, tokens=reduce_backward(dispatched.tokens, self.tp_group))
        output = self.experts(dispatched, self.gate_up_proj, self.down_proj, self.act_fn)
        if self.tp_size > 1:
            output = reduce_forward(output, self.tp_group)
        if scale_in_forward:
            output = EPGradScalerOut.apply(output, self.ep_size)
        return self.dispatcher.combine(output, dispatched).view(shape)

    def extra_repr(self) -> str:
        return (
            f"num_experts={self.num_experts}, num_local_experts={self.num_local_experts}, "
            f"hidden_size={self.hidden_size}, intermediate_size={self.intermediate_size}, ep_size={self.ep_size}, "
            f"expert_grad_scale={self.expert_grad_scale.value}, backend={self.backend!r}, combine_mode={self.combine_mode!r}"
        )
