"""Ascend token permutation with the shared expert-parallel dispatch contract.

This backend requires the training-capable ``torch_npu.npu_moe_token_permute`` and
``torch_npu.npu_moe_token_unpermute`` APIs. Kernel failures propagate to the caller;
there is no eager permutation fallback. ``torch_npu`` is imported only on dispatch.

The API's ``sorted_indices`` is an *inverse* permutation: it maps an original
``(token, top-k slot)`` to its permuted row. Do not treat it as argsort output.
See Ascend/op-plugin at 0d8de61cbedd4a10d2fe143a092ab7e8473f9976,
``docs/zh/custom_APIs/torch_npu/torch_npu-npu_moe_token_permute.md`` and
``test/test_custom_ops/test_npu_moe_token_permute_and_unpermute_backward.py``.
That documented version lists graph-mode constraints; availability on a particular
eager/compiled NPU stack must be validated with the hardware acceptance test.
"""

import importlib
from dataclasses import dataclass
from typing import Any, List, Optional

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed import ProcessGroup

from ._combine import validate_combine_mode
from ._npu_combine import NPU_HF_EAGER_MAX_TOP_K
from ._operation import all_to_all_uneven
from .dispatcher import DispatchOutput

__all__ = ["NPUAllToAllDispatcher"]

# The documented permutation kernel requires fewer than 2**24 - 1 routing slots
# and expert ids in [0, 2**24 - 1). A2/A3 unpermute supports top-k <= 512.
_INDEX_LIMIT = 16777215
_TOP_K_LIMIT = 512


def _load_npu_ops(device: torch.device):
    if device.type not in ("npu", "privateuseone"):
        raise ValueError(f"NPUAllToAllDispatcher requires NPU tokens, got {device}")
    try:
        ops = importlib.import_module("torch_npu")
    except ImportError as exc:
        raise RuntimeError("NPU token dispatch requires torch_npu with training-capable MoE permutation APIs") from exc
    for name in ("npu_moe_token_permute", "npu_moe_token_unpermute"):
        if not callable(getattr(ops, name, None)):
            raise RuntimeError(f"torch_npu is missing {name}; install a version with the training-capable API")
    return ops


def _hf_eager_combine(slots: Tensor, indices: Tensor, weights: Tensor) -> Tensor:
    # This mode requires its own NPU kernel; never silently use the torch
    # correctness path when compilation or the device contract is unsupported.
    from ._npu_combine import npu_hf_eager_combine

    return npu_hf_eager_combine(slots.contiguous(), indices.contiguous(), weights.contiguous())


@dataclass
class _DispatchHandle:
    owner: Any
    ops: Any
    source_inverse: Tensor
    local_inverse: Optional[Tensor]
    send_splits: List[int]
    recv_splits: List[int]
    weights: Tensor
    num_tokens: int
    hidden_size: int
    num_expert_rows: int
    dtype: torch.dtype
    device: torch.device
    topk_idx: Optional[Tensor] = None


class NPUAllToAllDispatcher:
    """NPU permutations and differentiable uneven all-to-all (HCCL on NPU).

    The process group is supplied by the caller, as for NCCLAllToAllDispatcher.
    No process group is created or replaced here. The communication helper uses
    PyTorch's backend-independent all_to_all_single, including its reverse collective
    in autograd. Tokens arrive in local-expert/source-rank/token order.

    Experts receive unweighted rows and ``probs=None``. The source rank converts
    expert outputs and routing weights to fp32 in the default ``fp32`` mode.
    ``hf_eager`` restores unweighted slots with native unpermute and uses a
    dedicated NPU combine kernel for model-dtype multiply/ordered accumulation.
    """

    def __init__(
        self,
        num_experts: int,
        ep_group: Optional[ProcessGroup] = None,
        *,
        local_only: bool = False,
        combine_mode: str = "fp32",
    ):
        self.combine_mode = validate_combine_mode(combine_mode)
        if isinstance(num_experts, bool) or not isinstance(num_experts, int):
            raise TypeError("num_experts must be an integer")
        if not 0 < num_experts <= _INDEX_LIMIT:
            raise ValueError(f"num_experts must be in [1, {_INDEX_LIMIT}]")
        if local_only and ep_group is not None:
            raise ValueError("local_only dispatch cannot use an expert parallel group")
        self.ep_group = ep_group
        self.ep_size = dist.get_world_size(ep_group) if dist.is_initialized() and not local_only else 1
        if num_experts % self.ep_size != 0:
            raise ValueError(f"num_experts ({num_experts}) must be divisible by the ep size ({self.ep_size})")
        self.num_experts = num_experts
        self.num_local_experts = num_experts // self.ep_size
        self._handle_owner = object()

    def _validate_inputs(self, hidden_states: Tensor, topk_idx: Tensor, topk_weights: Tensor) -> None:
        if hidden_states.ndim != 2 or hidden_states.shape[-1] == 0:
            raise ValueError("hidden_states must have shape [num_tokens, hidden_size] with hidden_size > 0")
        if hidden_states.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError("hidden_states dtype must be float16, bfloat16 or float32")
        if topk_idx.ndim != 2:
            raise ValueError("topk_idx must have shape [num_tokens, top-k]")
        if topk_idx.shape[0] != hidden_states.shape[0]:
            raise ValueError("topk_idx and hidden_states must have the same token count")
        if not 1 <= topk_idx.shape[1] <= _TOP_K_LIMIT:
            raise ValueError(f"top-k must be in [1, {_TOP_K_LIMIT}] for the NPU unpermute API")
        if self.combine_mode == "hf_eager" and topk_idx.shape[1] > NPU_HF_EAGER_MAX_TOP_K:
            raise ValueError(f"NPU hf_eager combine currently supports top-k in [1, {NPU_HF_EAGER_MAX_TOP_K}]")
        if topk_idx.numel() >= _INDEX_LIMIT:
            raise ValueError(f"topk_idx must contain fewer than {_INDEX_LIMIT} routing slots")
        if topk_idx.dtype not in (torch.int32, torch.int64):
            raise TypeError("topk_idx must have an int32 or int64 integer dtype")
        if topk_weights.shape != topk_idx.shape:
            raise ValueError("topk_weights must have the same shape as topk_idx")
        if not topk_weights.is_floating_point():
            raise TypeError("topk_weights must have a floating point dtype")
        if topk_idx.device != hidden_states.device or topk_weights.device != hidden_states.device:
            raise ValueError("hidden_states, topk_idx and topk_weights must be on the same device")

    def dispatch(self, hidden_states: Tensor, topk_idx: Tensor, topk_weights: Tensor) -> DispatchOutput:
        self._validate_inputs(hidden_states, topk_idx, topk_weights)
        ops = _load_npu_ops(hidden_states.device)
        flat_idx = topk_idx.reshape(-1).to(torch.int64)
        # Reject invalid ids before bincount/collectives. This eager preflight adds
        # a host synchronization; it is deliberate until graph-safe validation is
        # established on the target torch_npu version.
        if flat_idx.numel() and bool(((flat_idx < 0) | (flat_idx >= self.num_experts)).any()):
            raise ValueError(f"topk_idx expert ids must be in [0, {self.num_experts})")
        send, source_inverse = ops.npu_moe_token_permute(hidden_states, topk_idx)
        send_counts = torch.bincount(flat_idx, minlength=self.num_experts).view(self.ep_size, self.num_local_experts)
        if self.ep_size > 1:
            recv_counts = torch.empty_like(send_counts)
            dist.all_to_all_single(recv_counts, send_counts, group=self.ep_group)
        else:
            recv_counts = send_counts
        sizes = torch.cat([send_counts.sum(1), recv_counts.sum(1), recv_counts.sum(0)]).tolist()
        send_splits = sizes[: self.ep_size]
        recv_splits = sizes[self.ep_size : 2 * self.ep_size]
        tokens_per_expert_cpu = sizes[2 * self.ep_size :]
        local_inverse = None
        if self.ep_size > 1:
            received, _ = all_to_all_uneven(send, send_splits, recv_splits, self.ep_group)
            # Source-major blocks already preserve token/slot order. Stable local
            # expert permutation turns this into expert/source/token order.
            block_experts = torch.arange(self.num_local_experts, device=received.device).repeat(self.ep_size)
            row_experts = block_experts.repeat_interleave(recv_counts.reshape(-1), output_size=received.shape[0])
            tokens, local_inverse = ops.npu_moe_token_permute(received, row_experts.to(torch.int32))
        else:
            tokens = send
        handle = _DispatchHandle(
            owner=self._handle_owner,
            ops=ops,
            source_inverse=source_inverse,
            local_inverse=local_inverse,
            send_splits=send_splits,
            recv_splits=recv_splits,
            weights=topk_weights,
            num_tokens=hidden_states.shape[0],
            hidden_size=hidden_states.shape[1],
            num_expert_rows=tokens.shape[0],
            dtype=hidden_states.dtype,
            device=hidden_states.device,
            topk_idx=topk_idx if self.combine_mode == "hf_eager" else None,
        )
        return DispatchOutput(
            tokens=tokens,
            tokens_per_expert=recv_counts.sum(0).to(dtype=torch.int64),
            tokens_per_expert_cpu=tokens_per_expert_cpu,
            probs=None,
            handle=handle,
        )

    def combine(self, expert_output: Tensor, dispatched: DispatchOutput) -> Tensor:
        handle = dispatched.handle
        if not isinstance(handle, _DispatchHandle) or handle.owner is not self._handle_owner:
            raise ValueError("DispatchOutput was not produced by this dispatcher")
        if expert_output.shape != (handle.num_expert_rows, handle.hidden_size):
            raise ValueError("expert_output must have the same [expert_rows, hidden_size] shape as dispatched.tokens")
        if expert_output.device != handle.device or expert_output.dtype != handle.dtype:
            raise ValueError("expert_output must keep the device and dtype of dispatched.tokens")
        output = expert_output
        if handle.local_inverse is not None:
            output = handle.ops.npu_moe_token_unpermute(output, handle.local_inverse)
        if self.ep_size > 1:
            output, _ = all_to_all_uneven(output, handle.recv_splits, handle.send_splits, self.ep_group)
        if self.combine_mode == "hf_eager":
            slots = handle.ops.npu_moe_token_unpermute(output, handle.source_inverse)
            slots = slots.view(handle.num_tokens, handle.weights.shape[1], handle.hidden_size)
            return _hf_eager_combine(slots, handle.topk_idx, handle.weights)
        # Explicit fp32 inputs make the accumulation contract independent of the
        # mixed-dtype behavior of individual NPU kernel versions. Autograd keeps
        # both the token path and the routing-weight path connected.
        output = handle.ops.npu_moe_token_unpermute(output.float(), handle.source_inverse, probs=handle.weights.float())
        return output.to(expert_output.dtype)
