r"""Qwen4-MoE sharding helpers.

``Qwen4MoeEPExperts`` turns the fused ``Qwen4MoeTextExperts`` of a sparse block into the shared
:class:`~colossalai.moe.EPMoELayer`, sharded above one rank and replicated at one. The router and the rest of
the block stay native: transformers calls ``self.experts(hidden_states, top_k_index, top_k_weights)``, which
is the layer's signature, and the parameter names ``gate_up_proj`` / ``down_proj`` are kept.

``Qwen4MoeTextExperts`` is byte-identical to ``Qwen3_5MoeExperts`` once the class prefix is normalised, so
importing that family's adapter would work today; this file exists so the dependency is not implicit.
"""

import warnings
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed import ProcessGroup

from colossalai.lazy import LazyInitContext
from colossalai.moe import DispatchOutput, EPMoELayer, GroupedMMExperts, ReferenceExperts
from colossalai.tensor.moe_tensor.api import set_expert_grad_scale, set_moe_tensor_ep_fused, set_moe_tensor_ep_group

__all__ = ["Qwen4MoeEPExperts"]

#: Checked by name so a rename upstream fails here, saying which attribute went missing, instead of
#: surfacing as an AttributeError part-way through building the layer.
REQUIRED_ATTRIBUTES = ("num_experts", "hidden_dim", "intermediate_dim", "act_fn", "gate_up_proj", "down_proj")

_LOCAL_EP_GROUPS = {}
_EXPERT_BACKENDS = {}


def _local_ep_group() -> Optional[ProcessGroup]:
    """A group holding this rank alone, for callers that provide none.

    ``EPMoELayer`` resolves ``ep_group=None`` to ``dist.group.WORLD``, which under data parallelism is every
    rank: the experts would be split over the data-parallel group and their gradients reduced as though expert
    parallelism had been asked for. An unset group means no expert parallelism here, matching how
    ``ShardConfig`` reads it, so a single-rank group is what keeps the replacement data parallel.
    """
    if not dist.is_initialized():
        return None  # the layer reads ep_size as 1 when there is no process group
    if dist.get_world_size() == 1:
        return dist.group.WORLD  # already of size 1; a new group would spend a communicator for nothing
    key = (id(dist.group.WORLD), dist.get_rank())
    if key not in _LOCAL_EP_GROUPS:
        try:
            # new_group is collective: every rank builds every group, in the same order, including the ones it
            # is not a member of. Cached, or one communicator per sparse block would exhaust the device.
            groups = [dist.new_group([rank]) for rank in range(dist.get_world_size())]
        except Exception as exc:
            raise RuntimeError(
                f"could not build a single-rank process group for the experts ({type(exc).__name__}: {exc}); "
                "refusing to install them rather than falling back to the data-parallel world, which would "
                "silently turn this into expert parallelism"
            ) from exc
        _LOCAL_EP_GROUPS[key] = groups[dist.get_rank()]
    return _LOCAL_EP_GROUPS[key]


def _trial_dispatch(device: torch.device, dtype: torch.dtype, experts: int = 2, rows: int = 8):
    """The smallest input the grouped backend accepts: ``experts`` groups of ``rows`` rows each.

    ``rows`` is a multiple of eight because before torch 2.11 the kernel wants every group 16-byte aligned, so
    a smaller group would report the alignment rule rather than whether this device has an implementation.
    """
    hidden = inter = 8
    dispatched = DispatchOutput(
        tokens=torch.zeros(experts * rows, hidden, device=device, dtype=dtype),
        tokens_per_expert=torch.full((experts,), rows, device=device, dtype=torch.int64),
        tokens_per_expert_cpu=[rows] * experts,
    )
    gate_up_proj = torch.zeros(experts, 2 * inter, hidden, device=device, dtype=dtype)
    down_proj = torch.zeros(experts, hidden, inter, device=device, dtype=dtype)
    return dispatched, gate_up_proj, down_proj


def _backend_for(device: torch.device, dtype: torch.dtype):
    """The expert backend for this device and dtype, chosen by running the kernel once and cached per process.

    ``GroupedMMExperts`` gates itself on the torch version and ``hasattr(torch, "_grouped_mm")``, which are both
    true on any build of torch >= 2.8 whatever the device implements. On an accelerator without that kernel the
    gate answers "available", no fallback is taken, and the failure arrives in the first training step -- and
    above one rank this replacement is not optional, so there is no way to decline it.
    """
    key = (device.type, str(dtype))
    if key in _EXPERT_BACKENDS:
        return _EXPERT_BACKENDS[key]

    try:
        grouped = GroupedMMExperts()
    except RuntimeError as exc:  # torch < 2.8 has no torch._grouped_mm at all
        warnings.warn(f"{exc}; the Qwen4-MoE experts fall back to the per-expert loop")
        _EXPERT_BACKENDS[key] = ReferenceExperts()
        return _EXPERT_BACKENDS[key]

    try:
        dispatched, gate_up_proj, down_proj = _trial_dispatch(device, dtype)
        output = grouped(dispatched, gate_up_proj, down_proj, F.silu)
        float(output.sum().item())  # on an asynchronous accelerator the kernel's failure is not raised by the call
    except Exception as exc:
        warnings.warn(
            f"torch._grouped_mm is importable but failed on {device.type} in {dtype} "
            f"({type(exc).__name__}: {str(exc)[:200]}); the Qwen4-MoE experts fall back to the per-expert loop"
        )
        _EXPERT_BACKENDS[key] = ReferenceExperts()
    else:
        _EXPERT_BACKENDS[key] = grouped
    return _EXPERT_BACKENDS[key]


class _TrialSelectedExperts:
    """An :class:`~colossalai.moe.Experts` that picks its backend on the first call.

    The device cannot be read when the module is replaced: ShardFormer usually runs while the model is still on
    the host and the booster moves it afterwards. ``backend`` is left readable for tests.
    """

    def __init__(self):
        self.backend = None

    def __call__(self, dispatched: DispatchOutput, gate_up_proj, down_proj, act_fn):
        if self.backend is None:
            self.backend = _backend_for(dispatched.tokens.device, gate_up_proj.dtype)
        return self.backend(dispatched, gate_up_proj, down_proj, act_fn)

    def __repr__(self) -> str:
        chosen = type(self.backend).__name__ if self.backend is not None else "undecided"
        return f"{type(self).__name__}(backend={chosen})"


def _shard_param_in_place(param: torch.nn.Parameter, local: torch.Tensor) -> None:
    """Swap in the local shard, keeping the Parameter object: optimizers are built from the unsharded model
    and the plugins only prune, so a new object would drop the experts from training silently."""
    param.data = local


class Qwen4MoeEPExperts:
    r"""Factory used by the :class:`Sharder`: ``from_native_module`` returns an ``EPMoELayer`` holding
    the *original* Parameter objects, their storage swapped for this rank's experts in place."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError(f"Please use `from_native_module` to create an instance of {self.__class__.__name__}")

    @staticmethod
    def from_native_module(
        module: torch.nn.Module,
        process_group: ProcessGroup = None,
        ep_group: ProcessGroup = None,
        **kwargs,
    ) -> EPMoELayer:
        del process_group  # the tensor parallel group: the experts are not tensor parallel
        missing = [name for name in REQUIRED_ATTRIBUTES if not hasattr(module, name)]
        if missing:
            raise AttributeError(
                f"{type(module).__name__} is missing {missing}, which Qwen4MoeEPExperts reads to build the "
                f"expert-parallel layer. Expected the transformers v5 fused-experts layout "
                f"({', '.join(REQUIRED_ATTRIBUTES)}); a rename upstream would land here"
            )
        LazyInitContext.materialize(module)

        # a group the caller handed over wins; an unset one means no expert parallelism, not the whole world
        if ep_group is None:
            ep_group = _local_ep_group()

        # meta device: only the dispatcher, the backend and the bookkeeping are wanted, since the
        # parameters are replaced by the sharded originals below
        layer = EPMoELayer(
            module.num_experts,
            module.hidden_dim,
            module.intermediate_dim,
            ep_group=ep_group,
            act_fn=module.act_fn,
            experts=_TrialSelectedExperts(),
            device="meta",
        )

        gate_up_proj, down_proj = module.gate_up_proj, module.down_proj
        local = layer.local_expert_range
        _shard_param_in_place(gate_up_proj, gate_up_proj.data[local.start : local.stop].clone())
        _shard_param_in_place(down_proj, down_proj.data[local.start : local.stop].clone())
        # this REPLACES the Parameter objects EPMoELayer made in __init__, and the tags it set on
        # them, so anything this rank needs has to be applied after the assignment and not before
        layer.gate_up_proj = gate_up_proj
        layer.down_proj = down_proj

        if layer.ep_size > 1:
            for param in (gate_up_proj, down_proj):
                set_moe_tensor_ep_group(param, ep_group)
                # records WHERE the 1/ep_size factor is applied: a plugin that ignores this tag under
                # IN_REDUCTION leaves expert gradients ep_size times too large, which is a wrong number
                set_expert_grad_scale(param, layer.expert_grad_scale)
                # gather every EP rank's experts when saving; the layer's load hook slices a full tensor
                # back down and reads the parameters at call time, so it serves the originals above too
                set_moe_tensor_ep_fused(param)
        else:
            # untagged on purpose: is_moe_tensor is what MoeHybridParallelZeroOptimizer branches on, so
            # tagging a genuinely data-parallel parameter states something untrue where something acts on it
            if layer.num_local_experts != module.num_experts:
                raise RuntimeError(
                    f"ep_size is 1 but the layer holds {layer.num_local_experts} of {module.num_experts} "
                    "experts; a replicated layer must hold all of them, or each data-parallel rank would "
                    "hold different weights for the same expert"
                )
        return layer
