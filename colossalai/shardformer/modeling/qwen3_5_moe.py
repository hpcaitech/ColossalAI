r"""Qwen3.5-MoE sharding helpers.

``Qwen3_5MoeFusedExperts`` replaces a sparse block's native ``Qwen3_5MoeExperts`` with the shared
:class:`~colossalai.moe.EPMoELayer` at ``ep_size == 1``: tokens are sorted by expert, every expert's rows go
through one pair of grouped matmuls, and the rows are scattered back.

This is not expert parallelism and installs none. At ``ep_size == 1`` the dispatcher's all-to-alls and the
layer's ``1 / ep_size`` gradient scaling are both skipped, so the experts stay replicated on every
data-parallel rank and the parameter names do not change. The router and the shared expert keep their native
modules.
"""

import warnings
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed import ProcessGroup

from colossalai.lazy import LazyInitContext
from colossalai.moe import DispatchOutput, EPMoELayer, GroupedMMExperts, ReferenceExperts

__all__ = ["Qwen3_5MoeFusedExperts"]

_LOCAL_EP_GROUPS = {}
_EXPERT_BACKENDS = {}


def _local_ep_group() -> Optional[ProcessGroup]:
    """A group holding this rank alone, for callers that provide none.

    The layer resolves ``ep_group=None`` to ``dist.group.WORLD``, which under data parallelism is every rank:
    the experts would be split over the data-parallel group and their gradients reduced as though expert
    parallelism had been asked for. A single-rank group is what keeps the replacement data parallel.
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
                f"could not build a single-rank process group for the fused experts ({type(exc).__name__}: "
                f"{exc}); refusing to install them rather than falling back to the data-parallel world, which "
                "would silently turn this into expert parallelism"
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
    gate answers "available", no fallback is taken, and the failure arrives in the first training step.
    """
    key = (device.type, str(dtype))
    if key in _EXPERT_BACKENDS:
        return _EXPERT_BACKENDS[key]

    try:
        grouped = GroupedMMExperts()
    except RuntimeError as exc:  # torch < 2.8 has no torch._grouped_mm at all
        warnings.warn(f"{exc}; the Qwen3.5-MoE experts fall back to the per-expert loop")
        _EXPERT_BACKENDS[key] = ReferenceExperts()
        return _EXPERT_BACKENDS[key]

    try:
        dispatched, gate_up_proj, down_proj = _trial_dispatch(device, dtype)
        output = grouped(dispatched, gate_up_proj, down_proj, F.silu)
        float(output.sum().item())  # on an asynchronous accelerator the kernel's failure is not raised by the call
    except Exception as exc:
        warnings.warn(
            f"torch._grouped_mm is importable but failed on {device.type} in {dtype} "
            f"({type(exc).__name__}: {str(exc)[:200]}); the Qwen3.5-MoE experts fall back to the per-expert loop"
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


class Qwen3_5MoeFusedExperts:
    r"""Factory used by the :class:`Sharder`: ``from_native_module`` returns an ``EPMoELayer``."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError(f"Please use `from_native_module` to create an instance of {self.__class__.__name__}")

    @staticmethod
    def from_native_module(
        module,
        process_group: ProcessGroup = None,
        ep_group: Optional[ProcessGroup] = None,
        *,
        backend: str = "torch",
        **kwargs,
    ) -> EPMoELayer:
        del process_group, kwargs  # the tensor parallel group: these experts are not tensor parallel
        LazyInitContext.materialize(module)

        # a group the caller handed over wins; the policy has already refused anything wider than one rank
        if ep_group is None:
            ep_group = _local_ep_group()

        layer = EPMoELayer(
            module.num_experts,
            module.hidden_dim,
            module.intermediate_dim,
            ep_group=ep_group,
            act_fn=module.act_fn,
            experts=_TrialSelectedExperts() if backend == "torch" else None,
            backend=backend,
            combine_mode="hf_eager" if backend == "npu" else "fp32",
            device="meta",  # built for the dispatcher, the backend and the bookkeeping; its parameters are replaced
        )
        assert layer.ep_size == 1 and layer.num_local_experts == module.num_experts, (
            f"expected a replicated layer, got ep_size={layer.ep_size} holding {layer.num_local_experts} of "
            f"{module.num_experts} experts: a sharded layer would leave each data-parallel rank with different "
            "experts under the same parameter name, and the gradient reduction would average unrelated experts"
        )

        # the native Parameter objects, not copies: an optimizer built before this replacement still owns them
        layer.gate_up_proj = module.gate_up_proj
        layer.down_proj = module.down_proj
        # deliberately no moe_tensor tags: they state that a parameter is an expert-parallel shard, these are
        # not sharded, and the tag is read by the ZeRO optimizer
        return layer
