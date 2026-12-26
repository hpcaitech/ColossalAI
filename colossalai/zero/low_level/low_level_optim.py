# this code is inspired by the DeepSpeed library and implemented with our own design from scratch
import copy
import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union
from weakref import proxy

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor, inf
from torch.distributed import ProcessGroup
from torch.optim import Optimizer

from colossalai.accelerator import get_accelerator
from colossalai.amp.naive_amp.mixed_precision_mixin import (
    BF16MixedPrecisionMixin,
    FP16MixedPrecisionMixin,
    MixedPrecisionMixin,
)
from colossalai.checkpoint_io.utils import calculate_tensor_size
from colossalai.interface import OptimizerWrapper
from colossalai.logging import get_dist_logger
from colossalai.quantization.fp8 import all_gather_fp8, all_reduce_fp8, reduce_scatter_fp8
from colossalai.tensor.moe_tensor.api import is_moe_tensor
from colossalai.tensor.moe_tensor.grad_sync import GradSyncSpec

from ._utils import (
    all_gather_into_flat_tensor_nd,
    calculate_global_norm_from_list,
    get_nd_rank,
    get_nd_world_size,
    has_inf_or_nan,
    release_param_grad,
    sync_tensor,
)
from .bookkeeping import BucketStore, GradientStore, TensorBucket
from .zero_hook import set_all_gather_handle, wait_all_gather_handle

_MASTER_PARAM_STATE_KEY = "_colossalai_master_param"


@dataclass(frozen=True)
class GradientOrderConfig:
    """Opt-in ordered gradient reduction policy for multimodal, MoT and MoE training.

    Args:
        mode: ``"reverse"`` (reversed parameter registration order per process group) or ``"explicit"``.
        parameters: Explicit parameter or parameter-name sequence when ``mode == "explicit"``.
        missing_grad_policy: ``"error"`` (raise if any rank skips a parameter) or ``"zero"`` (reduce zero shard).
        fp32_reduce: Accumulate and keep reduced shards in FP32 before dividing by ``world_size``.
        round_reduced_to_grad_dtype: Round reduced shards through the original gradient dtype.
        raise_on_nonfinite: Raise ``FloatingPointError`` when ``global_norm`` is nonfinite instead of skipping step.
    """

    mode: str = "reverse"
    parameters: Optional[Sequence[Any]] = None
    missing_grad_policy: str = "error"
    fp32_reduce: bool = True
    raise_on_nonfinite: bool = False
    round_reduced_to_grad_dtype: bool = False

    def __post_init__(self) -> None:
        if self.mode not in ("reverse", "explicit"):
            raise ValueError(f"GradientOrderConfig.mode must be 'reverse' or 'explicit', got {self.mode!r}")
        if self.missing_grad_policy not in ("error", "zero"):
            raise ValueError(
                f"GradientOrderConfig.missing_grad_policy must be 'error' or 'zero', got {self.missing_grad_policy!r}"
            )
        if self.mode == "explicit" and not self.parameters:
            raise ValueError("GradientOrderConfig(mode='explicit') requires a nonempty parameters sequence")


class _OrderedPGQueue:
    """Independent ordered gradient cursor for one reduction process group."""

    def __init__(self, pg, bucket_store: BucketStore, items: Sequence[Tuple[nn.Parameter, int]]) -> None:
        self.pg = pg
        self.bucket_store = bucket_store
        self.items = tuple(items)
        self.positions = {id(p): idx for idx, (p, _) in enumerate(self.items)}
        self.ready = set()
        self.cursor = 0
        self.pending_bytes = 0


class LowLevelZeroFP16MixedPrecisionMixin(FP16MixedPrecisionMixin):
    def __init__(
        self,
        num_working_param_groups: int,
        pg_to_grad_store: Dict[ProcessGroup, GradientStore],
        initial_scale: float = 2**16,
        min_scale: float = 1,
        growth_factor: float = 2,
        backoff_factor: float = 0.5,
        growth_interval: int = 1000,
        hysteresis: int = 2,
        max_scale: float = 2**32,
    ) -> None:
        super().__init__(
            initial_scale,
            min_scale,
            growth_factor,
            backoff_factor,
            growth_interval,
            hysteresis,
            max_scale,
        )
        self.num_working_param_groups = num_working_param_groups
        self.pg_to_grad_store = pg_to_grad_store

    def check_local_overflow(self) -> bool:
        for store in self.pg_to_grad_store.values():
            for group_id in range(self.num_working_param_groups):
                for avg_grad in store.get_working_grads_by_group_id(group_id):
                    if avg_grad is not None and has_inf_or_nan(avg_grad):
                        return True
        return False


class LowLevelZeroOptimizer(OptimizerWrapper):
    """Optimizer used for ZeRO-1 and ZeRO-2.

    ``offload_writeback_cache=True`` retains working-dtype parameter shards for reuse. Set it to False to
    trade allocation/copy overhead for bounded temporary write-back storage with synchronous CPU offload.
    """

    restores_master_params = True

    def __init__(
        self,
        optimizer: Optimizer,
        pg_to_param_list: Optional[Dict[Union[ProcessGroup, Tuple[ProcessGroup, ...]], List[nn.Parameter]]] = None,
        initial_scale: int = 2**16,  # grad scaler config
        min_scale: int = 1,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
        hysteresis: int = 2,
        max_scale: int = 2**24,
        clip_grad_norm: float = 0.0,  # grad clipping
        verbose: bool = False,
        reduce_bucket_size: int = 1024 * 1024,  # communication
        communication_dtype: Optional[torch.dtype] = None,
        overlap_communication: bool = False,
        partition_grad: bool = False,  # stage 2 flag
        cpu_offload: bool = False,  # cpu offload
        dp_process_group: Optional[ProcessGroup] = None,
        extra_dp_group: Optional[ProcessGroup] = None,
        forced_dtype: Optional[torch.dtype] = None,
        master_weights: bool = True,  # master weights
        overlap_allgather: bool = False,
        fp8_communication: bool = False,
        backward_context=None,
        grad_norm_process_group: Optional[Union[ProcessGroup, Tuple[ProcessGroup, ...]]] = None,
        replica_group: Optional[ProcessGroup] = None,
        grad_sync_plan: Optional[Dict[nn.Parameter, GradSyncSpec]] = None,
        gradient_order: Optional[Union[List[nn.Parameter], GradientOrderConfig]] = None,
        allgather_bucket_size: Optional[int] = None,
        reuse_fp32_grad: bool = False,
        offload_writeback_cache: bool = True,
    ):
        self.grad_handles = []
        if not offload_writeback_cache and (not cpu_offload or overlap_allgather):
            raise ValueError("offload_writeback_cache=False requires cpu_offload=True and overlap_allgather=False")
        super(LowLevelZeroOptimizer, self).__init__(optim=optimizer)
        # Opt-in: clipping mutates stored gradients; callers must clear them after step.
        self._reuse_fp32_grad = bool(reuse_fp32_grad)
        if allgather_bucket_size is not None and allgather_bucket_size < 1:
            raise ValueError("allgather_bucket_size must be positive")
        self._allgather_bucket_size = allgather_bucket_size

        self._dtype = self.optim.param_groups[0]["params"][0].dtype
        self._logger = get_dist_logger()
        self._verbose = verbose

        if (dp_process_group is not None) and (pg_to_param_list is not None):
            raise ValueError("dp_process_group and pg_to_param_list should not be provided at the same time.")
        if replica_group is not None and dp_process_group is None:
            raise ValueError("dp_process_group should be provided when replica_group is provided.")
        if pg_to_param_list is None and extra_dp_group is not None and dp_process_group is None:
            raise ValueError("dp_process_group should be provided when extra_dp_group is provided.")
        if pg_to_param_list is None and extra_dp_group is not None and fp8_communication:
            raise ValueError(
                "fp8_communication is not supported when pg_to_param_list is None and extra_dp_group is provided."
            )

        if pg_to_param_list is None:
            unique_dp_group = dist.group.WORLD if dp_process_group is None else dp_process_group
            if extra_dp_group is not None:
                unique_dp_group = (extra_dp_group, unique_dp_group)
            pg_to_param_list = {unique_dp_group: []}
            for group in self.optim.param_groups:
                pg_to_param_list[unique_dp_group].extend(group["params"])

        self.pg_to_param_list = pg_to_param_list
        # The grad norm is reduced once over this group (see _compute_grad_norm), so it must contain every rank that
        # owns a distinct gradient shard of any store. With a single store this is the store's own group.
        if grad_norm_process_group is None:
            if len(pg_to_param_list) > 1:
                raise ValueError(
                    "grad_norm_process_group should be provided when parameters are split across several process groups."
                )
            grad_norm_process_group = next(iter(pg_to_param_list))
        self._grad_norm_process_group = grad_norm_process_group
        # Hybrid sharded data parallelism: the gradient is first reduce-scattered inside `dp_process_group` (the
        # shard group, whose members hold different shards of the same parameter) and then all-reduced inside
        # `replica_group`, whose members hold the same shards but different samples. The two averages compose into
        # one average over the union of both groups, which is what plain ZeRO would have computed, while the
        # parameter-sized collective stays inside a node.
        self._replica_group = replica_group
        self._replica_size = 1 if replica_group is None else dist.get_world_size(replica_group)
        param_to_pg = {}
        for grp, param_list in pg_to_param_list.items():
            for p in param_list:
                assert isinstance(p, nn.Parameter), f"got {type(p)}"
                param_to_pg[p] = grp
        self.param_to_pg = param_to_pg

        # stage 2
        self._partition_grads = partition_grad

        self._cpu_offload = cpu_offload
        self._offload_writeback_cache = offload_writeback_cache

        # grad accumulation
        self.require_grad_sync = True

        # working and master params for mixed precision training
        self._working_param_groups = dict()
        self._master_param_groups_of_current_rank = dict()

        # communication params
        self._overlap_communication = overlap_communication
        self._overlap_allgather = overlap_allgather
        self._reduce_bucket_size = reduce_bucket_size
        self._communication_dtype = communication_dtype
        self._fp8_communication = fp8_communication
        self._backward_context = backward_context

        # gradient clipping
        self._clip_grad_norm = clip_grad_norm

        # master weights copy
        self._master_weights = master_weights
        # Reused cast buffers, keyed by the master param that fills them: one fp32 grad buffer per master shard and
        # one working-dtype buffer for the write-back, so a step does not allocate two tensors per parameter.
        self._master_grad_buffers = {}
        self._working_cast_buffers = {}

        if forced_dtype:
            for group in self.optim.param_groups:
                group_params = group["params"]
                for param in group_params:
                    param.data = param.data.to(forced_dtype)
            self._dtype = forced_dtype

        # check argument conflict
        self._sanity_checks()

        # ParameterStore will manage the tensor buffers used for zero
        # it will not manage the tensors used by mixed precision training

        # record the padding size of each param
        self._padding_map = dict()
        # padded working param is all-gather buffer and it shares the same memory with working param
        self._working_param_to_padded_working_param = dict()

        # mapping working param and master param
        self.master_to_working_param = dict()
        self.working_to_master_param = dict()

        # NOTE need to gurantee the order of process group is the same accross all ranks
        # process_group <---> xxx_store
        # process_group <---> [param1 param2 ...]
        # each process group have its own stores
        # param belonging to one process_group will use corresponding store
        self.pg_to_grad_store = {
            pg: GradientStore(pg, partition_grad=self._partition_grads) for pg in self.pg_to_param_list
        }
        # param id to grad store, have to use id(param) as key since it is used in stores
        self.pid_to_grad_store = {id(param): self.pg_to_grad_store[param_to_pg[param]] for param in param_to_pg}
        self.pg_to_bucket_store = {pg: BucketStore(pg, reduce_bucket_size) for pg in self.pg_to_param_list}
        # param id to bucket store, have to use id(param) as key since it is used in stores
        self.pid_to_bucket_store = {id(param): self.pg_to_bucket_store[param_to_pg[param]] for param in param_to_pg}
        # Gradients are averaged over the store's group; a parameter whose sync plan divides by more (an expert that
        # leaves 1 / ep_size to the reduction) is divided by the rest when its gradient enters the bucket.
        self._grad_pre_divisor = {}
        for param, spec in (grad_sync_plan or {}).items():
            if param not in param_to_pg:
                continue
            if spec.replica_group is not param_to_pg[param]:
                raise ValueError("The replica group of the gradient sync plan differs from the ZeRO group of a param.")
            extra = spec.sum_divisor / self.pg_to_bucket_store[param_to_pg[param]].world_size
            if extra != 1:
                self._grad_pre_divisor[id(param)] = extra

        # iterate over the param group in the optimizer
        # partition these param groups for data parallel training
        # and add buffers to parameter store for future access
        for group_id, param_group in enumerate(self.optim.param_groups):
            group_params = list()
            for param in param_group["params"]:
                if param.requires_grad:
                    group_params.append(param)

            # add the working params to working_param_groups for bookkeeping
            self._working_param_groups[group_id] = group_params

        # reduction hook is only used if overlapping communication
        # or stage 2 is used
        # if it is stage 1 without overlapping, no hook will be attached
        self.grad_handles = []
        self._ordered_gradients = None
        self._ordered_config: Optional[GradientOrderConfig] = None
        self._ordered_pg_queues: Dict[Any, _OrderedPGQueue] = {}
        self._pid_to_ordered_queue: Dict[int, _OrderedPGQueue] = {}
        self.peak_pending_grad_bytes: int = 0
        if gradient_order is not None:
            is_config_obj = isinstance(gradient_order, GradientOrderConfig)
            if not is_config_obj:
                if (
                    not partition_grad
                    or not master_weights
                    or len(self.pg_to_param_list) != 1
                    or isinstance(next(iter(self.pg_to_param_list)), tuple)
                    or replica_group is not None
                    or fp8_communication
                    or grad_sync_plan
                ):
                    raise ValueError(
                        "Ordered gradient reduction requires ZeRO-2 with FP32 masters and a single DP group"
                    )
                order_cfg = GradientOrderConfig(
                    mode="explicit",
                    parameters=tuple(gradient_order),
                    missing_grad_policy="error",
                    fp32_reduce=True,
                    raise_on_nonfinite=True,
                )
            else:
                if not partition_grad or not master_weights or fp8_communication:
                    raise ValueError("GradientOrderConfig requires ZeRO-2 with FP32 masters and non-FP8 communication")
                order_cfg = gradient_order

            groups = {p: i for i, params in self._working_param_groups.items() for p in params}
            if order_cfg.mode == "explicit":
                full_order = list(order_cfg.parameters)
                if not groups or len(groups) != len(full_order) or set(groups) != set(full_order):
                    raise ValueError("Gradient order must cover all trainable optimizer parameters exactly once")
            else:
                ordered_all = [p for i in range(self.num_param_groups) for p in self._working_param_groups[i]]
                full_order = list(reversed(ordered_all))
                if not full_order:
                    raise ValueError("GradientOrderConfig found no trainable optimizer parameters")

            self._ordered_config = order_cfg
            self._ordered_gradients = tuple((p, groups[p]) for p in full_order)
            for pg, pg_params in self.pg_to_param_list.items():
                pg_set = {id(p) for p in pg_params if p in groups}
                pg_items = [(p, groups[p]) for p in full_order if id(p) in pg_set]
                if pg_items:
                    queue = _OrderedPGQueue(pg, self.pg_to_bucket_store[pg], pg_items)
                    self._ordered_pg_queues[pg] = queue
                    for p, _ in pg_items:
                        self._pid_to_ordered_queue[id(p)] = queue
        # Build masters only after the ordered policy has been validated.
        self._init_master_params()
        if self._overlap_communication or self._partition_grads:
            self._attach_reduction_hook()

        # initialize mixed precision mixin
        self.mixed_precision_mixin: Optional[MixedPrecisionMixin] = None
        if self._dtype is torch.float16:
            self.mixed_precision_mixin = LowLevelZeroFP16MixedPrecisionMixin(
                self.num_param_groups,
                self.pg_to_grad_store,
                initial_scale=initial_scale,
                min_scale=min_scale,
                growth_factor=growth_factor,
                backoff_factor=backoff_factor,
                growth_interval=growth_interval,
                hysteresis=hysteresis,
                max_scale=max_scale,
            )
        elif self._dtype is torch.bfloat16:
            self.mixed_precision_mixin = BF16MixedPrecisionMixin()
        self._current_grad_norm: Optional[float] = None

    def _init_master_params(self):
        for group_id, param_group in enumerate(self.optim.param_groups):
            masters = self._create_master_param_current_rank(self._working_param_groups[group_id])
            self._master_param_groups_of_current_rank[group_id] = masters
            param_group["params"] = masters

    def __del__(self):
        for hook in getattr(self, "grad_handles", ()):
            hook.remove()

    @property
    def dtype(self):
        return self._dtype

    @property
    def num_param_groups(self):
        return len(self._working_param_groups)

    def _sanity_checks(self):
        assert get_accelerator().name in ["cuda", "npu"], "device is required"
        for param_group in self.optim.param_groups:
            group_params = param_group["params"]
            for param in group_params:
                if not hasattr(param, "skip_zero_check") or param.skip_zero_check is False:
                    assert (
                        param.dtype == self._dtype
                    ), f"Parameters are expected to have the same dtype `{self._dtype}`, but got `{param.dtype}`"

    def _create_master_param_current_rank(self, param_list):
        # split each param evenly by world size
        params_current_rank = []
        device = "cpu" if self._cpu_offload else get_accelerator().get_current_device()

        for param in param_list:
            padding_size = (
                self.pid_to_bucket_store[id(param)].world_size
                - param.numel() % self.pid_to_bucket_store[id(param)].world_size
            ) % self.pid_to_bucket_store[id(param)].world_size
            self.record_param_padding_size(param, padding_size)

            with torch.no_grad():
                if padding_size > 0:
                    padding_param = torch.nn.functional.pad(param.data.view(-1), [0, padding_size])
                    # # reset working params' ptr when no master weights
                    # if self._master_weights == False:
                    param.data = padding_param[: param.numel()].view(param.shape)
                else:
                    padding_param = param.data.view(-1)
                self._working_param_to_padded_working_param[param] = padding_param

                splited_params = padding_param.split(
                    padding_param.numel() // self.pid_to_bucket_store[id(param)].world_size
                )
                splited_params = splited_params[self.pid_to_bucket_store[id(param)].local_rank]

                # use fp32 when master_weights is True
                if self._master_weights is True:
                    splited_param_current_rank = splited_params.detach().clone().float().to(device)
                else:
                    splited_param_current_rank = splited_params

                params_current_rank.append(splited_param_current_rank)
                self.link_master_and_working_param(splited_param_current_rank, param)

        return params_current_rank

    ###########################
    # Backward Reduction Hook #
    ###########################

    def _attach_reduction_hook(self):
        # we iterate over the working params
        # on each param, we register a hook to its AccumulateGrad object
        self_weakref = proxy(self)

        def _grad_handler(param, group_id):
            # if run with no_sync context, would not sync grad when backward
            if self_weakref.require_grad_sync:
                if self_weakref._ordered_gradients is None:
                    self_weakref._add_to_bucket(param, group_id)
                else:
                    queue = self_weakref._pid_to_ordered_queue[id(param)]
                    position = queue.positions[id(param)]
                    if position < queue.cursor or position in queue.ready:
                        raise RuntimeError("Ordered reduction requires one gradient accumulation hook per parameter")
                    queue.ready.add(position)
                    queue.pending_bytes += param.numel() * param.element_size()
                    total_pending = sum(q.pending_bytes for q in self_weakref._ordered_pg_queues.values())
                    if total_pending > self_weakref.peak_pending_grad_bytes:
                        self_weakref.peak_pending_grad_bytes = total_pending
                    self_weakref._drain_ordered_queue(queue)

        for group_id in range(self.num_param_groups):
            param_group = self._working_param_groups[group_id]
            for param in param_group:
                if param.requires_grad:
                    self.grad_handles.append(
                        param.register_post_accumulate_grad_hook(partial(_grad_handler, group_id=group_id))
                    )

    #######################
    # Reduction Functions #
    #######################

    def _add_to_single_bucket_store(self, param: nn.Parameter, group_id: int, bucket_store: BucketStore):
        param_size = param.numel()
        if (
            bucket_store.num_elements_in_bucket() + param_size > self._reduce_bucket_size
            or group_id != bucket_store.current_group_id
        ):
            self._run_single_bucket_reduction(bucket_store)

        pre_divisor = self._grad_pre_divisor.get(id(param))
        if pre_divisor is not None:
            param.grad.div_(pre_divisor)

        padding_size = self.get_param_padding_size(param)
        bucket_store.add_param_grad(group_id, param, padding_size)

    def _drain_ordered_queue(self, queue: _OrderedPGQueue):
        while queue.cursor in queue.ready:
            queue.ready.remove(queue.cursor)
            param, group_id = queue.items[queue.cursor]
            queue.pending_bytes -= param.numel() * param.element_size()
            self._add_to_single_bucket_store(param, group_id, queue.bucket_store)
            queue.cursor += 1

    def _missing_grad_consensus_groups(self) -> List[ProcessGroup]:
        """Return deduplicated groups across which backward missing-gradient errors must agree."""
        groups: List[ProcessGroup] = []
        for grp in self._grad_norm_process_groups():
            if not any(grp is existing for existing in groups):
                groups.append(grp)
        if self._replica_size > 1 and self._replica_group is not None:
            if not any(self._replica_group is existing for existing in groups):
                groups.append(self._replica_group)
        return groups

    def _finish_ordered_gradients(self):
        # Advance every slot per PG queue so peers parked at a reduction reach the epilogue cleanly.
        any_missing = False
        for queue in self._ordered_pg_queues.values():
            while queue.cursor < len(queue.items):
                param, _ = queue.items[queue.cursor]
                param.grad = torch.zeros_like(param)
                any_missing = True
                queue.ready.add(queue.cursor)
                queue.pending_bytes += param.numel() * param.element_size()
                self._drain_ordered_queue(queue)
            self._run_single_bucket_reduction(queue.bucket_store)
            queue.cursor = 0
            queue.pending_bytes = 0

        if self._ordered_config.missing_grad_policy == "error":
            flag = torch.tensor(int(any_missing), device=self._ordered_gradients[0][0].device, dtype=torch.int32)
            for grp in self._missing_grad_consensus_groups():
                if dist.get_world_size(grp) > 1:
                    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=grp)
            if flag.item():
                if self._overlap_communication:
                    get_accelerator().synchronize()
                self.zero_grad()
                raise RuntimeError("An ordered trainable parameter did not participate in backward on every DP rank")

    def _run_single_bucket_reduction(self, bucket_store: BucketStore):
        if bucket_store.num_elements_in_bucket() <= 0:
            return

        bucket_store.build_grad_in_bucket()

        flat_grads = bucket_store.get_flatten_grad()
        original_grad_dtype = flat_grads.dtype
        if self._ordered_config is not None and self._ordered_config.fp32_reduce:
            flat_grads = flat_grads.float()
        flat_grads /= bucket_store.world_size

        # ready to add other tensors to bucket
        bucket_store.reset_num_elements_in_bucket()

        if self._overlap_communication:
            stream = bucket_store.comm_stream
            # in case of the memory being reused in the default stream
            flat_grads.record_stream(stream)
            # waiting for ops in the default stream finishing
            stream.wait_stream(get_accelerator().current_stream())
        else:
            stream = get_accelerator().current_stream()

        with get_accelerator().stream(stream):
            group_id = bucket_store.current_group_id

            grad_dtype = flat_grads.dtype
            if self._communication_dtype is not None:
                flat_grads = flat_grads.to(self._communication_dtype)

            if not self._partition_grads:
                for i, sz in enumerate(bucket_store.sizes):
                    grp = bucket_store.torch_pg if len(bucket_store.sizes) == 1 else bucket_store.torch_pg[i]
                    if self._fp8_communication:
                        all_reduce_fp8(flat_grads, group=grp)
                    else:
                        dist.all_reduce(flat_grads, group=grp)
                self._all_reduce_across_replicas(flat_grads)
                if flat_grads.dtype != grad_dtype:
                    flat_grads = flat_grads.to(grad_dtype)
                if self._replica_size > 1:
                    flat_grads.div_(self._replica_size)

                flat_grads_per_rank = flat_grads.split(flat_grads.numel() // bucket_store.world_size)
                grad_in_bucket = bucket_store.get_grad()
                self._update_unpartitoned_grad(bucket_store, grad_in_bucket.values(), flat_grads_per_rank, group_id)
            else:
                cur_flat_grads = flat_grads
                for i, sz in enumerate(bucket_store.sizes):
                    grp = bucket_store.torch_pg if len(bucket_store.sizes) == 1 else bucket_store.torch_pg[i]
                    flat_grads_list = list(cur_flat_grads.split(len(cur_flat_grads) // sz))
                    received_grad = torch.empty_like(flat_grads_list[0])
                    if self._fp8_communication:
                        reduce_scatter_fp8(
                            received_grad,
                            flat_grads_list,
                            group=grp,
                        )
                    else:
                        dist.reduce_scatter_tensor(received_grad, cur_flat_grads, group=grp)
                    cur_flat_grads = received_grad

                self._all_reduce_across_replicas(received_grad)
                if received_grad.dtype != grad_dtype:
                    received_grad = received_grad.to(grad_dtype)
                if self._replica_size > 1:
                    received_grad.div_(self._replica_size)

                if self._ordered_config is not None and self._ordered_config.round_reduced_to_grad_dtype:
                    received_grad = received_grad.to(original_grad_dtype).to(grad_dtype)

                grad_in_bucket_current_rank = bucket_store.get_grad()[bucket_store.local_rank]
                self._update_partitoned_grad(bucket_store, grad_in_bucket_current_rank, received_grad, group_id, 1)

            bucket_store.reset()

    def _run_reduction(self):
        for bucket_store in self.pg_to_bucket_store.values():
            self._run_single_bucket_reduction(bucket_store)

    def _all_reduce_across_replicas(self, flat_grad: Tensor) -> None:
        """Accumulate one gradient shard over the replica group (the second level of HSDP gradient sync).

        The caller divides by the replica group size afterwards, so this only sums. A no-op unless the optimizer was
        built with a replica group, i.e. unless the run shards inside a node and replicates across nodes.
        """
        if self._replica_size <= 1:
            return
        if self._fp8_communication:
            all_reduce_fp8(flat_grad, group=self._replica_group)
        else:
            dist.all_reduce(flat_grad, group=self._replica_group)

    def _update_unpartitoned_grad(
        self, bucket_store: BucketStore, origin_grad_list: List, flat_grad_list: List, group_id: int
    ) -> None:
        for rank, grad_list in enumerate(origin_grad_list):
            sync_tensor(flat_grad_list[rank], grad_list)
            for grad in grad_list:
                param_id = bucket_store.get_param_id_of_grad(grad)
                self._add_grad(grad, bucket_store.world_size, group_id, param_id, rank)

    def _update_partitoned_grad(
        self,
        bucket_store: BucketStore,
        origin_grad_list: List,
        flat_grad: torch.Tensor,
        group_id: int,
        partition_num: int,
    ) -> None:
        sync_tensor(flat_grad, origin_grad_list)
        for grad in origin_grad_list:
            param_id = bucket_store.get_param_id_of_grad(grad)
            self._add_grad(grad, partition_num, group_id, param_id)

    def _add_grad(
        self,
        grad: torch.Tensor,
        partition_num: int,
        group_id: int,
        param_id: int,
        rank: int = 0,
    ) -> None:
        if (
            len(self.pid_to_grad_store[param_id].get_partitioned_gradients_by_param_id(group_id, param_id))
            < partition_num
        ):
            self.pid_to_grad_store[param_id].append_gradients_by_param_id(grad, group_id, param_id)
        else:
            self.pid_to_grad_store[param_id].add_gradients_by_param_id(grad, rank, group_id, param_id)

    def _add_to_bucket(self, param, group_id):
        param_size = param.numel()

        # check if the bucket is full
        # if full, will reduce the grads already in the bucket
        # or got a grad of param from another group
        # after reduction, the bucket will be empty
        if (
            self.pid_to_bucket_store[id(param)].num_elements_in_bucket() + param_size > self._reduce_bucket_size
            or group_id != self.pid_to_bucket_store[id(param)].current_group_id
        ):
            self._run_reduction()

        pre_divisor = self._grad_pre_divisor.get(id(param))
        if pre_divisor is not None:
            param.grad.div_(pre_divisor)

        padding_size = self.get_param_padding_size(param)
        self.pid_to_bucket_store[id(param)].add_param_grad(group_id, param, padding_size)

    ################################
    # torch.optim.Optimizer methods
    ################################

    def backward(self, loss, inputs=None, retain_graph=False):
        assert not (
            self._partition_grads and not self.require_grad_sync
        ), "ZeRO2(partition_grads) and no_sync are not compatible"

        if self.mixed_precision_mixin is not None:
            loss = self.mixed_precision_mixin.pre_backward(loss)

        ctx = nullcontext() if self._backward_context is None else self._backward_context()
        with ctx:
            loss.backward(inputs=inputs, retain_graph=retain_graph)

        if not self.require_grad_sync:
            return

        self._reduce_grad(self._partition_grads)

        # clear reduced grads
        if self._overlap_communication:
            get_accelerator().synchronize()

    def backward_by_grad(self, tensor, grad, inputs: Tensor = None, retain_graph: bool = False):
        assert not (
            self._partition_grads and not self.require_grad_sync
        ), "ZeRO2(partition_grads) and gradient accumulation(no_sync) are not compatible"

        if self.mixed_precision_mixin is not None:
            grad = self.mixed_precision_mixin.pre_backward_by_grad(tensor, grad)
        torch.autograd.backward(
            tensor,
            grad,
            inputs=inputs,
            retain_graph=retain_graph,
        )

        if not self.require_grad_sync:
            return
        self._reduce_grad(self._partition_grads)

        # clear reduced grads
        if self._overlap_communication:
            get_accelerator().synchronize()

    def zero_bucket_stores(self):
        for bucket_store in self.pg_to_bucket_store.values():
            bucket_store.reset_all()

    def zero_grad_stores(self):
        for grad_store in self.pg_to_grad_store.values():
            grad_store.reset_all_gradients()

    def zero_grad(self, set_to_none=True):
        """
        Set parameter gradients to zero. If set_to_none = True, gradient
        will be set to None to save memory.

        :param set_to_none: Whether set the gradient to None. Default value is True.
        :type set_to_none: bool
        """
        if self.mixed_precision_mixin is not None:
            self.mixed_precision_mixin.pre_zero_grad()
        for _, param_group in self._working_param_groups.items():
            for param in param_group:
                if set_to_none:
                    param.grad = None
                else:
                    if param.grad is not None:
                        param.grad.detach()
                        param.grad.zero_()
        self.zero_grad_stores()
        self.zero_bucket_stores()

    ####################
    # Update Parameter #
    ####################

    def _reused_buffer(self, buffers, tensor, dtype, device=None):
        """One persistent cast buffer per tensor; the shape/dtype/device check catches a reloaded or resized param."""
        device = tensor.device if device is None else device
        buffer = buffers.get(id(tensor))
        if buffer is None or buffer.shape != tensor.shape or buffer.dtype != dtype or buffer.device != device:
            buffer = torch.empty(tensor.shape, dtype=dtype, device=device)
            buffers[id(tensor)] = buffer
        return buffer

    def _master_grad_buffer(self, master_param):
        """The fp32 shard the partitioned grad is copied into."""
        return self._reused_buffer(self._master_grad_buffers, master_param, master_param.dtype)

    def _working_cast_buffer(self, master_param, working_param):
        """The working-dtype shard the updated master param is copied back into before the all-gather.

        It lives on the working param's device, not the master's: with ``cpu_offload`` the master is on CPU while the
        working param and the collective stay on the accelerator, and the gather input must be on the collective's
        device. The copy into it is a cross-device copy in that case, which is what the per-parameter ``.to(device)``
        did before the buffer was reused.
        """
        return self._reused_buffer(self._working_cast_buffers, master_param, self._dtype, device=working_param.device)

    def _multi_tensor_copy(self, destinations, sources):
        """One multi-tensor copy instead of one launch per parameter. Copying is idempotent, so a backend without the
        foreach kernel can fall back to the per-tensor loop without leaving a half-copied result."""
        if not destinations:
            return
        try:
            torch._foreach_copy_(destinations, sources)
        except (RuntimeError, NotImplementedError, TypeError):
            for destination, source in zip(destinations, sources):
                destination.copy_(source)

    def step(self, closure=None):
        assert closure is None, "closure is not supported by step()"
        if not self.require_grad_sync:
            return

        if self.mixed_precision_mixin is not None and self.mixed_precision_mixin.should_skip_step():
            if self._verbose:
                self._logger.info(f"Found overflow. Skip step")
            self.zero_grad()
            return

        # record all grads for unscale and clip
        grad_partition_groups = []
        norm_groups = []

        # sometimes not all params are 'really' working
        # for instance, when layer drop, the dropped layer has no grad
        # and should not be updated
        real_working_params = dict()
        real_master_params = dict()
        group_grads = [[] for _ in range(self.num_param_groups)]
        group_grad_weights = [[] for _ in range(self.num_param_groups)]
        grad_casts = []

        for group_id in range(self.num_param_groups):
            master_params = self._master_param_groups_of_current_rank[group_id]
            working_params = self._working_param_groups[group_id]
            real_working_params[group_id] = []
            real_master_params[group_id] = []
            for working_param, master_param in zip(working_params, master_params):
                # if a working param requires grad and has no grad
                # it is not 'really' working, e.g. the droped layer
                # else the splited grad should be attached to the splited param
                grad_store = self.pid_to_grad_store[id(working_param)]
                grads = grad_store.get_partitioned_gradients_by_param_id(group_id, id(working_param))
                grad_index = 0 if self._partition_grads else grad_store.local_rank
                if len(grads) > 0:
                    real_working_params[group_id].append(working_param)
                    grad = grads[grad_index]
                    # no need to copy fp32 grad if master_weights is False
                    if self._master_weights:
                        if (
                            self._reuse_fp32_grad
                            and grad.dtype == master_param.dtype
                            and grad.device == master_param.device
                            and grad.shape == master_param.shape
                            and grad.is_contiguous()
                        ):
                            grad = grad.detach()
                        else:
                            master_grad = self._master_grad_buffer(master_param)
                            grad_casts.append((master_grad, grad))
                            grad = master_grad
                    master_param.grad = grad
                    grad_partition_groups.append(grad)
                    group_grads[group_id].append(grad)
                    # The weight is read from the working grad: that is the tensor the grad store can map back to
                    # its parameter, while the master grad above is a fresh cast with no such entry.
                    group_grad_weights[group_id].append(self._grad_norm_weight(grads[grad_index]))
                    real_master_params[group_id].append(master_param)

            # update the params in the optimizer
            self.optim.param_groups[group_id]["params"] = real_master_params[group_id]

        # All grad shards go to fp32 in one multi-tensor copy; the norm below then reads the master grads, which are
        # already in the dtype it wants.
        self._multi_tensor_copy([buffer for buffer, _ in grad_casts], [grad for _, grad in grad_casts])
        for group_id in range(self.num_param_groups):
            # One norm over the group's grads, so that experts and dense params are combined correctly.
            norm_groups.append(self._compute_grad_norm(group_grads[group_id], weights=group_grad_weights[group_id]))

        # unscale and clip grads
        global_norm = calculate_global_norm_from_list(norm_list=norm_groups)
        if (
            self._ordered_config is not None
            and self._ordered_config.raise_on_nonfinite
            and not math.isfinite(global_norm)
        ):
            for group_id, master_params in self._master_param_groups_of_current_rank.items():
                self.optim.param_groups[group_id]["params"] = master_params
                release_param_grad(master_params)
            self.zero_grad()
            raise FloatingPointError("Nonfinite ordered ZeRO-2 gradient norm")
        self._current_grad_norm = global_norm
        self._unscale_and_clip_grads(grad_partition_groups, global_norm)

        # update the parameters
        self.optim.step()

        # release the grad
        grad_partition_groups = []
        for group_id in range(self.num_param_groups):
            release_param_grad(self._master_param_groups_of_current_rank[group_id])

        self.pg_to_tensor_bucket = {
            pg: TensorBucket(self._allgather_bucket_size or self.pg_to_bucket_store[pg].reduce_bucket_size)
            for pg in self.pg_to_param_list
        }

        # The opt-in low-memory path lets each synchronous gather/bucket own a temporary input instead of
        # retaining all master shards in working dtype. Keep the original cache policy by default; asynchronous
        # gathers also need persistent inputs because their consumers can outlive this step.
        temporary_writeback = self._cpu_offload and not self._overlap_allgather and not self._offload_writeback_cache
        if not temporary_writeback:
            writeback = []
            for group_id in range(self.num_param_groups):
                for master_param, working_param in zip(
                    self.optim.param_groups[group_id]["params"], real_working_params[group_id]
                ):
                    writeback.append((self._working_cast_buffer(master_param, working_param), master_param))
            self._multi_tensor_copy(
                [buffer for buffer, _ in writeback], [master_param for _, master_param in writeback]
            )

        for group_id in range(self.num_param_groups):
            master_working_param = self.optim.param_groups[group_id]["params"]
            for idx, master_param in enumerate(master_working_param):
                working_param = real_working_params[group_id][idx]
                if temporary_writeback:
                    param_to_gather = torch.empty(master_param.shape, dtype=self._dtype, device=working_param.device)
                    param_to_gather.copy_(master_param)
                else:
                    param_to_gather = self._working_cast_buffer(master_param, working_param)
                pg = self.param_to_pg[working_param]
                padded_working_param = self._working_param_to_padded_working_param[working_param]
                if self._overlap_allgather:
                    # handle = dist.all_gather_into_tensor(padded_working_param, param_to_gather, pg, async_op=True)
                    handle = all_gather_into_flat_tensor_nd(padded_working_param, param_to_gather, pg, async_op=True)
                    set_all_gather_handle(working_param, handle)
                else:
                    if param_to_gather.numel() > self.pg_to_tensor_bucket[pg].max_size:
                        if self._fp8_communication:
                            # TODO: fit fp8 communication
                            all_gather_fp8(
                                list(padded_working_param.chunk(dist.get_world_size(pg))),
                                param_to_gather,
                                pg,
                                fp8_format="e4m3",
                            )
                        else:
                            # dist.all_gather_into_tensor(padded_working_param, param_to_gather, pg)
                            all_gather_into_flat_tensor_nd(padded_working_param, param_to_gather, pg)
                        if temporary_writeback:
                            del param_to_gather
                        continue
                    try:
                        self.pg_to_tensor_bucket[pg].add_to_bucket(param_to_gather, write_back_tensor=working_param)
                    except RuntimeError:
                        self.pg_to_tensor_bucket[pg].all_gather(pg, fp8_communication=self._fp8_communication)
                        self.pg_to_tensor_bucket[pg].add_to_bucket(param_to_gather, write_back_tensor=working_param)
                    if temporary_writeback:
                        del param_to_gather
            self.optim.param_groups[group_id]["params"] = self._master_param_groups_of_current_rank[group_id]
        if not self._overlap_allgather:
            for pg, tensor_bucket in self.pg_to_tensor_bucket.items():
                if not tensor_bucket.is_empty():
                    tensor_bucket.all_gather(pg, fp8_communication=self._fp8_communication)

    # Shards larger than this are normed in pieces whose results are summed in float64, which bounds the reduction
    # length inside one kernel. The value is deliberately far above a ZeRO shard: every piece costs a launch (a
    # 64k-element chunk on the 322-shard geometry turned one multi-tensor norm into ~2900 launches and 45 ms, against
    # 2.5 ms for the whole shards), and on real data a whole shard already lands within 3e-8 of a float64 reference.
    _GRAD_NORM_CHUNK = 1 << 24

    def _compute_grad_norm(
        self, gradients: List[Tensor], norm_type: int = 2, weights: Optional[List[float]] = None
    ) -> float:
        r"""
        Compute the norm of the whole gradient, viewed as a single vector, for gradient clipping.

        Each rank passes the gradient shards it owns, from all gradient stores. Their p-th power sum (or max for the
        infinity norm) is reduced over the groups of ``_grad_norm_process_groups`` and the root is taken once, so
        every element is counted once and all ranks get the same value. Copies of the same element held by several
        ranks are weighted by ``weights`` (``_grad_norm_weight`` per shard when omitted). Every rank must call this,
        even without gradients.

        The shards are normed by one ``torch._foreach_norm`` call instead of a float64 cast and a norm kernel per
        shard; a shard above ``_GRAD_NORM_CHUNK`` elements is cut into pieces, whose results are raised and summed in
        float64. A non-fp32 shard (no fp32 master weights) keeps the per-shard path. The multi-tensor norm runs in
        the shard's own dtype, so an fp32 shard can overflow to infinity or (when the whole gradient is tiny)
        underflow to zero where the norm itself is representable; a later float64 cast cannot recover either. Those
        chunks are recomputed before the p-th powers are summed: in float64 where the device has it, otherwise
        max-scaled in the shard dtype, because torch_npu casts float64 back to float32 (and its float32 ``norm``
        still returns inf for the same magnitudes).

        The cross-rank scalar is float32, not float64: HCCL has no float64 all-reduce. To keep the float32 reduce
        from overflowing, the local p-th powers are scaled by the global maximum chunk norm first, so every term is
        at most one and the root can be taken after unscaling.

        Args:
            gradients (List[Tensor]): The gradient shards owned by this rank
            norm_type (int, optional): type of the used p-norm, Can be ``'inf'`` for infinity norm. Defaults to 2.
            weights (List[float], optional): How much each shard counts; ``_grad_norm_weight`` per shard when None.

        Returns:
            float: The total norm of the gradients
        """
        norm_type = float(norm_type)
        device = get_accelerator().get_current_device()
        local_norms = None
        local_weights = None
        if norm_type == inf:
            local = max((float(grad.data.abs().max()) for grad in gradients), default=0.0)
            scale_tensor = torch.tensor([float(local)], dtype=torch.float32, device=device)
        elif not gradients:
            local = 0.0
            scale_tensor = torch.zeros(1, dtype=torch.float32, device=device)
        elif gradients[0].data.dtype not in (torch.float32, torch.float64):
            if weights is None:
                weights = [self._grad_norm_weight(grad) for grad in gradients]
            norms = [LowLevelZeroOptimizer._shard_norm(grad.data, norm_type) for grad in gradients]
            local_norms = torch.tensor(norms, dtype=torch.float64, device=device)
            local_weights = torch.tensor(weights, dtype=torch.float64, device=device)
            local = sum(weight * norm**norm_type for weight, norm in zip(weights, norms))
            scale_tensor = torch.tensor([max(norms, default=0.0)], dtype=torch.float32, device=device)
        else:
            chunks = []
            part_weights = []
            for index, grad in enumerate(gradients):
                data = grad.data
                # A shard that fits in one chunk is passed as it is: building view and split objects for hundreds of
                # shards costs more than the norm itself at this size.
                if data.is_contiguous() and data.numel() > self._GRAD_NORM_CHUNK:
                    pieces = list(data.view(-1).split(self._GRAD_NORM_CHUNK))
                else:
                    pieces = [data]
                chunks.extend(pieces)
                weight = weights[index] if weights is not None else self._grad_norm_weight(grad)
                part_weights.extend([weight] * len(pieces))
            parts = torch._foreach_norm(chunks, norm_type)
            values = torch.stack(parts).double()
            weights_tensor = None
            if any(weight != 1.0 for weight in part_weights):
                weights_tensor = torch.tensor(part_weights, dtype=torch.float64, device=values.device)

            def _local_power_sum() -> float:
                powers = values.pow(norm_type)
                if weights_tensor is not None:
                    powers = powers * weights_tensor
                return float(powers.sum())

            local = _local_power_sum()
            if not math.isfinite(local) or local == 0.0:
                # The norm above ran in the shard dtype: a large shard can overflow to inf, and a wholly tiny
                # gradient can underflow to 0 (squared values of order 1e-45 for the 2-norm), neither of which the
                # float64 cast recovers. Recompute the affected chunks with the max-scaled norm and redo the sum. A
                # zero part next to normal-sized shards is left alone: its contribution is below float64 resolution
                # of the total.
                for index, value in enumerate(values.tolist()):
                    if not math.isfinite(value) or (value == 0.0 and torch.count_nonzero(chunks[index]) > 0):
                        values[index] = LowLevelZeroOptimizer._shard_norm(chunks[index].data, norm_type)
                local = _local_power_sum()
            local_norms = values
            local_weights = weights_tensor
            scale_tensor = (
                values.max().to(torch.float32).reshape(1)
                if values.numel()
                else torch.zeros(1, dtype=torch.float32, device=device)
            )

        groups = self._grad_norm_process_groups()
        if not groups:
            if norm_type == inf:
                return float(local)
            if math.isfinite(local) and local > 0.0:
                return float(local) ** (1.0 / norm_type)
            # The unscaled p-th powers can overflow (or underflow) the shard dtype even though every shard norm is
            # finite; fall back to the same max-scaled sum the collective uses.
            scale = float(local_norms.max()) if local_norms is not None and local_norms.numel() else 0.0
            if scale == 0.0:
                return 0.0
            if not math.isfinite(scale):
                return scale
            powers = (local_norms / scale).pow(norm_type)
            if local_weights is not None:
                powers = powers * local_weights
            return scale * float(powers.sum()) ** (1.0 / norm_type)

        scale_tensor = scale_tensor.to(device)
        if norm_type == inf:
            for group in groups:
                dist.all_reduce(scale_tensor, op=dist.ReduceOp.MAX, group=group)
            return float(scale_tensor.item())

        # float32 collective: HCCL has no float64 all-reduce, so a float64 scalar would fail on Ascend. Reducing
        # the p-th powers directly in float32 could overflow (a norm above ~1e19 squares past the float32 range),
        # which would turn a finite global norm into inf and clip every gradient to zero. Scaling by the global
        # maximum chunk norm first bounds every term by one, so the sum is safe; the root is taken after unscaling.
        scale_tensor = scale_tensor.clamp(max=float(torch.finfo(torch.float32).max))
        for group in groups:
            dist.all_reduce(scale_tensor, op=dist.ReduceOp.MAX, group=group)
        global_scale = float(scale_tensor.item())
        if not math.isfinite(global_scale):
            return global_scale
        if global_scale == 0.0:
            return 0.0
        if local_norms is None:
            scaled_local = 0.0
        else:
            powers = (local_norms / global_scale).pow(norm_type)
            if local_weights is not None:
                powers = powers * local_weights
            scaled_local = float(powers.sum())
        total = torch.tensor([scaled_local], dtype=torch.float32, device=device)
        for group in groups:
            dist.all_reduce(total, op=dist.ReduceOp.SUM, group=group)
        return global_scale * float(total.item()) ** (1.0 / norm_type)

    @staticmethod
    def _shard_norm(data: Tensor, norm_type: float) -> float:
        """The p-norm of one shard, computed so it cannot overflow in the shard's dtype.

        ``data.double()`` is exact where float64 is real (CPU/CUDA). torch_npu has no float64: the cast returns a
        float32 tensor, whose ``norm`` is still inf above ~1e19 and zero for a wholly tiny shard. Scaling by the
        shard's largest magnitude first bounds every term by one, so the same value is recovered without float64.
        """
        norm = float(data.double().norm(norm_type))
        if math.isfinite(norm) and norm != 0.0:
            return norm
        if torch.count_nonzero(data) == 0:
            return 0.0
        scale = float(data.abs().max())
        if not math.isfinite(scale) or scale == 0.0:
            return norm
        return scale * float((data / scale).norm(norm_type))

    def _grad_norm_process_groups(self) -> List[ProcessGroup]:
        """The groups the local grad norm is reduced over, one after another."""
        group = self._grad_norm_process_group
        return list(group) if isinstance(group, tuple) else [group]

    def _grad_norm_weight(self, grad: Tensor) -> float:
        """How much this rank's copy of a gradient counts towards the norm; copies of one gradient sum to 1."""
        return 1.0

    #############################
    # Mixed Precision Utilities #
    #############################

    def _unscale_and_clip_grads(self, grad_groups_flat, total_norm):
        # compute combined scale factor for this group
        div_scale = 1.0
        if self.mixed_precision_mixin is not None:
            div_scale = self.mixed_precision_mixin.get_grad_div_scale()

        if self._clip_grad_norm > 0.0:
            # norm is in fact norm*scale
            clip = ((total_norm / div_scale) + 1e-6) / self._clip_grad_norm
            if clip > 1:
                div_scale = clip * div_scale

        if not grad_groups_flat:
            return
        scale = 1.0 / div_scale
        # A per-tensor loop issues one launch per shard (hundreds per step under ZeRO-2);
        # the foreach form folds them into a single multi-tensor kernel. The math is unchanged.
        if len(grad_groups_flat) == 1:
            grad_groups_flat[0].data.mul_(scale)
            return
        same_placement = all(
            grad.dtype == grad_groups_flat[0].dtype and grad.device == grad_groups_flat[0].device
            for grad in grad_groups_flat
        )
        if same_placement:
            try:
                torch._foreach_mul_([grad.data for grad in grad_groups_flat], scale)
                return
            except (RuntimeError, NotImplementedError, TypeError):
                # Dispatch fails before any kernel runs, so no tensor is half-scaled; the loop below covers
                # backends without a foreach kernel.
                pass
        for grad in grad_groups_flat:
            grad.data.mul_(scale)

    ############################
    # Gradient Synchronization #
    ############################

    # this method is used to sync gradient manually
    def _sync_grad(self):
        for group_id in range(self.num_param_groups):
            param_group = self._working_param_groups[group_id]
            for param in param_group:
                if is_moe_tensor(param) and param.requires_grad and param.grad is None:
                    # TODO better of of doing this
                    # assign zero grad to unrouted expert to avoid hang during grad reduction
                    param.grad = torch.zeros_like(param)

                if param.requires_grad and param.grad is not None:
                    self._add_to_bucket(param, group_id)

        self._run_reduction()

    def _reduce_grad(self, partition_grad):
        # if not overlapping communication (no reduction hook is attached) when zero1
        # we need to manually reduce these gradients
        if self._ordered_gradients is not None:
            self._finish_ordered_gradients()
        elif not partition_grad and not self._overlap_communication:
            self._sync_grad()
        else:
            self._run_reduction()

    # this context comes from pytorch DDP
    @contextmanager
    def no_sync(self):
        old_require_grad_sync = self.require_grad_sync
        self.require_grad_sync = False
        try:
            yield
        finally:
            self.require_grad_sync = old_require_grad_sync

    ##############
    # State Dict #
    ##############

    def _pack_state(self, state: Dict) -> Dict:
        # comes from pytorch optimizer.state_dict()
        param_mappings = {}
        start_index = 0

        def pack_group(group):
            nonlocal start_index
            packed = {k: v for k, v in group.items() if k != "params"}
            param_mappings.update(
                {id(p): i for i, p in enumerate(group["params"], start_index) if id(p) not in param_mappings}
            )
            packed["params"] = [param_mappings[id(p)] for p in group["params"]]
            start_index += len(packed["params"])
            return packed

        param_groups = [pack_group(g) for g in self.optim.param_groups]
        # Remap state to use order indices as keys
        packed_state = {(param_mappings[id(k)] if isinstance(k, torch.Tensor) else k): v for k, v in state.items()}

        return {"state": packed_state, "param_groups": param_groups}

    def state_dict(
        self, pinned_state_dicts: Optional[Dict[str, Dict[str, torch.Tensor]]] = None, only_on_master: bool = False
    ) -> Dict:
        """Return PyTorch-style optimizer state, including FP32 masters for exact resume.

        Master tensors are stored under a private key inside each parameter state.
        ``load_state_dict`` removes this metadata before passing states to the optimizer.

        Returns:
            Dict: the pytorch form state_dict
        """
        zero_state = dict()
        device = get_accelerator().get_current_device()
        for param_group in self.optim.param_groups:
            for param in param_group["params"]:
                if param not in self.optim.state and not self._master_weights:
                    continue
                state = dict(self.optim.state.get(param, {}))
                if self._master_weights:
                    # FP16/BF16 working weights cannot reconstruct sub-precision master updates.
                    state[_MASTER_PARAM_STATE_KEY] = param.detach()
                working_param = self.master_to_working_param[id(param)]
                pg = self.param_to_pg[working_param]
                if not only_on_master or get_nd_rank(pg) == 0:
                    zero_state[param] = copy.deepcopy(state)
                else:
                    zero_state[param] = {}

                if pinned_state_dicts is not None and param not in pinned_state_dicts:
                    pinned_state_dicts[param] = {}

                for k, v in state.items():
                    if isinstance(v, torch.Tensor) and k != "step":
                        gathered_tensor = torch.empty(v.numel() * get_nd_world_size(pg), device=device, dtype=v.dtype)
                        all_gather_into_flat_tensor_nd(gathered_tensor, v.to(device).flatten(), pg)
                        param_state = gathered_tensor[: working_param.numel()].reshape_as(working_param)
                        if not only_on_master or get_nd_rank(pg) == 0:
                            if pinned_state_dicts is not None and k not in pinned_state_dicts[param]:
                                pinned_state_dicts[param][k] = torch.empty_like(
                                    param_state, pin_memory=True, device="cpu"
                                )
                            if pinned_state_dicts is not None:
                                pinned_state_dicts[param][k].copy_(param_state)
                                zero_state[param][k] = pinned_state_dicts[param][k]
                            else:
                                zero_state[param][k] = param_state.cpu()

        states_dict = self._pack_state(zero_state)

        return states_dict

    def load_state_dict(self, state_dict: Dict):
        """Load state dict, requires the state_dict be the pytorch form

        Args:
            state_dict (dict): A pytorch form state_dict
        """
        zero_state_dict = copy.deepcopy(state_dict)
        idx2master = {}
        cnt = 0
        for param_group in self.optim.param_groups:
            for param in param_group["params"]:
                idx2master[cnt] = param
                cnt += 1
        for param_idx, state in zero_state_dict["state"].items():
            pg = self.param_to_pg[self.master_to_working_param[id(idx2master[param_idx])]]
            world_size = get_nd_world_size(pg)
            rank = get_nd_rank(pg)
            for k, v in state.items():
                if isinstance(v, torch.Tensor) and k != "step":
                    padding_size = (world_size - v.numel() % world_size) % world_size
                    with torch.no_grad():
                        v = v.flatten()
                        if padding_size > 0:
                            v = torch.nn.functional.pad(v, [0, padding_size])
                        v_list = v.split(v.numel() // world_size)
                        zero_state_dict["state"][param_idx][k] = v_list[rank].detach().clone()

            self.load_master_param_from_state(idx2master[param_idx], state)

        self.optim.load_state_dict(zero_state_dict)

    @staticmethod
    @torch.no_grad()
    def load_master_param_from_state(param: Tensor, state: Dict) -> None:
        """Restore a partitioned master and keep private metadata out of the Adam state."""
        master = state.pop(_MASTER_PARAM_STATE_KEY, None)
        if master is not None:
            if master.shape != param.shape:
                raise ValueError(f"Master checkpoint shape {master.shape} does not match parameter {param.shape}")
            param.copy_(master)

    def state_dict_shard(
        self,
        max_shard_size: int = 1024,
        pinned_state_dicts: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
        only_on_master: bool = False,
    ) -> Iterator[Tuple[Dict, int]]:
        """Returns dictionaries containing a whole state of the module one by one. The max size of dictionary shard is specified by ``max_shard_size``.
           Only include the 'state' in state_dict.

        Args:
            max_shard_size (int, optional): max size of state shard (in MB). Defaults to 1024.

        Yields:
            Iterator[OrderedDict]: A generator of state dict shard
        """
        ret_block = dict()
        ret_block_size = 0

        device = get_accelerator().get_current_device()
        local_states = self.optim.state_dict()["state"]

        master2idx = {}
        cnt = 0
        for param_group in self.optim.param_groups:
            for param in param_group["params"]:
                master2idx[param] = cnt
                cnt += 1

        for param_group in self.optim.param_groups:
            for master_param in param_group["params"]:
                param_idx = master2idx[master_param]
                states = dict(local_states.get(param_idx, {}))
                if self._master_weights:
                    states[_MASTER_PARAM_STATE_KEY] = master_param.detach()

                current_block_size = 0
                if pinned_state_dicts is not None and param_idx not in pinned_state_dicts:
                    pinned_state_dicts[param_idx] = {}
                working_param = self.master_to_working_param[id(master_param)]
                pg = self.param_to_pg[working_param]
                if not only_on_master or get_nd_rank(pg) == 0:
                    current_block = copy.deepcopy(states)
                else:
                    current_block = {}

                for k, v in states.items():
                    if isinstance(v, torch.Tensor) and k != "step":
                        state_tensor = torch.empty(v.numel() * get_nd_world_size(pg), device=device, dtype=v.dtype)
                        all_gather_into_flat_tensor_nd(state_tensor, v.to(device).flatten(), pg)
                        state_tensor = state_tensor[: working_param.numel()].reshape_as(working_param)
                        if not only_on_master or get_nd_rank(pg) == 0:
                            if pinned_state_dicts is not None and k not in pinned_state_dicts[param_idx]:
                                pinned_state_dicts[param_idx][k] = torch.empty_like(
                                    state_tensor, pin_memory=True, device="cpu"
                                )
                            if pinned_state_dicts is not None:
                                pinned_state_dicts[param_idx][k].copy_(state_tensor)
                                current_block[k] = pinned_state_dicts[param_idx][k]
                            else:
                                current_block[k] = state_tensor.cpu()
                        current_block_size += calculate_tensor_size(state_tensor)

                if ret_block_size + current_block_size > max_shard_size and len(ret_block) > 0:
                    yield ret_block, ret_block_size
                    ret_block = dict()
                    ret_block_size = 0

                ret_block[param_idx] = current_block
                ret_block_size += current_block_size

        yield ret_block, ret_block_size

    def update_master_params(self, model: nn.Module) -> None:
        """Update master params from working params

        Args:
            model (nn.Module): The model to update master params
        """
        for p in model.parameters():
            p_id = id(p)
            if p_id in self.working_to_master_param:
                pg = self.param_to_pg[p]
                world_size = get_nd_world_size(pg)
                rank = get_nd_rank(pg)
                master_param = self.working_to_master_param[p_id]
                padding_size = self.get_param_padding_size(p)
                working_param = p.data.view(-1)
                if padding_size > 0:
                    working_param = torch.nn.functional.pad(working_param, [0, padding_size])
                master_param.copy_(working_param.chunk(world_size)[rank])

    def get_working_to_master_map(self) -> Dict[int, torch.Tensor]:
        return self.working_to_master_param

    def get_master_to_working_map(self) -> Dict[int, torch.Tensor]:
        return self.master_to_working_param

    def get_param_padding_map(self) -> Dict[int, torch.Tensor]:
        return self._padding_map

    def record_param_padding_size(self, param: Tensor, padding_size: int):
        """Record the padding size of a param

        Args:
            param (Tensor): The parameter
            padding_size (int): The padding size of the parameter
        """

        self._padding_map[id(param)] = padding_size

    def get_param_padding_size(self, param: Tensor) -> int:
        """Return the padding size of the parameter

        Args:
            param (Tensor): The parameter

        Returns:
            int: the padding size of the parameter
        """

        return self._padding_map[id(param)]

    def link_master_and_working_param(self, master_param: Tensor, working_param: Tensor):
        """Mapping master parameter and working parameter

        Args:
            master_param (Tensor): The parameter copy in optimizer
            working_param (Tensor): The parameter of the model
        """

        self.master_to_working_param[id(master_param)] = working_param
        self.working_to_master_param[id(working_param)] = master_param

    def get_padding_map(self) -> Dict[int, Tensor]:
        """Return the padding map

        Returns:
            Dict[int, Tensor]: The padding map
        """

        return self._padding_map

    def get_param_grad(self, working_param: nn.Parameter) -> Tensor:
        grad_store = self.pid_to_grad_store[id(working_param)]
        grad = grad_store.get_working_grad_by_param_id(id(working_param))
        if grad is None:
            return None
        grad_flat = grad.flatten()
        output_grad = torch.empty(
            grad_flat.numel() * grad_store.world_size, device=grad_flat.device, dtype=grad_flat.dtype
        )
        all_gather_into_flat_tensor_nd(output_grad, grad_flat, grad_store.torch_pg)
        return output_grad.view(-1)[: working_param.numel()].view_as(working_param)

    def get_working_grads_by_group_id(self, group_id: int) -> List[Tensor]:
        working_grads = []
        for grad_store in self.pg_to_grad_store.values():
            working_grads.extend(grad_store.get_working_grads_by_group_id(group_id))
        return working_grads

    def get_param_id_for_grad(self, grad: Tensor) -> int:
        param_id = None
        for grad_store in self.pg_to_grad_store.values():
            id_maybe_none = grad_store.get_param_id_for_grad(grad)
            if id_maybe_none is not None:
                if param_id is not None:
                    raise ValueError("The grad mapping is not unique")
                param_id = id_maybe_none
        return param_id

    def get_working_grad_by_param_id(self, param_id: int) -> Tensor:
        grad_store = self.pid_to_grad_store[param_id]
        return grad_store.get_working_grad_by_param_id(param_id)

    def get_partitioned_gradients_by_param_id(self, group_id: int, param_id: int) -> List:
        grad_store = self.pid_to_grad_store[param_id]
        return grad_store.get_partitioned_gradients_by_param_id(group_id, param_id)

    def _force_wait_all_gather(self):
        for param in self._working_param_to_padded_working_param.keys():
            wait_all_gather_handle(param)

    def get_grad_norm(self, norm_type=2, **kwargs):
        return self._current_grad_norm
