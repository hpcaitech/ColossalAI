"""CloudRobo-specific ZeRO experiments and plugin integration."""

from collections import defaultdict
from copy import deepcopy
from inspect import signature
from types import MethodType

from colossalai.booster.plugin.hybrid_parallel_plugin import HybridParallelPlugin, get_param_info
from colossalai.interface import OptimizerWrapper
from colossalai.interface.optimizer import DistributedOptim
from colossalai.nn.optimizer import DistGaloreAdamW, cast_to_distributed
from colossalai.zero.low_level import GradientOrderConfig


class CloudRoboHybridParallelPlugin(HybridParallelPlugin):
    """Keep the CloudRobo-only optimizer flags out of the public plugin."""

    def __init__(self, *args, zero_flat_param=False, zero_flat_ds_exact=False, zero_ds_grad_clip=False, **kwargs):
        bound = signature(HybridParallelPlugin.__init__).bind(self, *args, **kwargs)
        bound.apply_defaults()
        options = bound.arguments
        sp_size = 1 if options["sp_size"] is None else options["sp_size"]
        if zero_flat_ds_exact and (
            not zero_flat_param
            or options["zero_stage"] != 2
            or options["tp_size"] != 1
            or options["pp_size"] != 1
            or sp_size != 1
            or options["hsdp_shard_size"] is not None
        ):
            raise ValueError("zero_flat_ds_exact requires flat parameters and pure data parallel ZeRO-2")
        if zero_flat_param and (options["tp_size"] > 1 or options["pp_size"] > 1 or sp_size > 1):
            raise ValueError("zero_flat_param requires pure data parallelism")
        self._cloudrobo_zero_options = dict(
            flat_param=bool(zero_flat_param),
            flat_ds_exact=bool(zero_flat_ds_exact),
            ds_grad_clip=bool(zero_ds_grad_clip),
        )
        super().__init__(*args, **kwargs)

    def configure(self, model, optimizer=None, criterion=None, dataloader=None, lr_scheduler=None):
        if (
            not any(self._cloudrobo_zero_options.values())
            or optimizer is None
            or isinstance(optimizer, OptimizerWrapper)
            or self.zero_stage == 0
        ):
            return super().configure(model, optimizer, criterion, dataloader, lr_scheduler)

        # Mirror the base plugin's pre-wrapping snapshot and distributed optimizer conversion.
        param_info = get_param_info(optimizer)
        distributed_optimizer = cast_to_distributed(optimizer)
        if isinstance(distributed_optimizer, DistGaloreAdamW) and self.dp_size > 0:
            return super().configure(model, optimizer, criterion, dataloader, lr_scheduler)
        optimizer = distributed_optimizer
        model, _, criterion, dataloader, lr_scheduler = super().configure(
            model, None, criterion, dataloader, lr_scheduler
        )
        if self.dp_size == 1:
            self.logger.warning(
                "Use Zero Optimizer when data parallel size is 1 may introduce unnecessary overhead. "
                "If you do not intend to use cpu_offload, please consider set zero_stage=0.",
                ranks=[0],
            )
        assert self.precision != "fp32", "Please set precision to 'fp16' or 'bf16' when using ZeRO."
        zero_config = deepcopy(self.zero_config)
        if self.zero_gradient_order is not None:
            named_parameters = dict(model.unwrap().named_parameters())
            cfg = self.zero_gradient_order
            if isinstance(cfg, GradientOrderConfig):
                if cfg.mode == "explicit":
                    resolved = [named_parameters[p] if isinstance(p, str) else p for p in (cfg.parameters or ())]
                    zero_config["gradient_order"] = GradientOrderConfig(
                        mode="explicit",
                        parameters=tuple(resolved),
                        missing_grad_policy=cfg.missing_grad_policy,
                        fp32_reduce=cfg.fp32_reduce,
                        round_reduced_to_grad_dtype=cfg.round_reduced_to_grad_dtype,
                        raise_on_nonfinite=cfg.raise_on_nonfinite,
                    )
                else:
                    zero_config["gradient_order"] = cfg
            else:
                zero_config["gradient_order"] = [named_parameters[name] for name in cfg]
        optimizer = CloudRoboHybridParallelZeroOptimizer(
            optimizer,
            model,
            use_pipeline=self.enable_pipeline_parallelism,
            param_info=param_info,
            dp_process_group=self.shard_group,
            replica_group=self.replica_group,
            tp_process_group=self.tp_group,
            pp_process_group=self.pp_group,
            verbose=True,
            clip_grad_norm=self.max_norm,
            **zero_config,
            **self.amp_config,
            **self._cloudrobo_zero_options,
        )
        model.update_master_params = MethodType(optimizer.update_master_params, model)
        optim = optimizer.optim
        if isinstance(optim, DistributedOptim):
            is_zero = self.dp_size > 1
            shard_to_param = optimizer.get_master_to_working_map() if is_zero else {}
            padding_map = optimizer.get_param_padding_map() if is_zero else defaultdict(int)
            optim.setup_distributed(self.tp_group, self.dp_group, shard_to_param, padding_map, is_zero)
        return model, optimizer, criterion, dataloader, lr_scheduler


# The flat optimizer is deliberately kept local to this experiment.
import copy
import math
from collections import deque
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor, inf

from colossalai.accelerator import get_accelerator
from colossalai.booster.plugin.hybrid_parallel_plugin import HybridParallelZeroOptimizer
from colossalai.checkpoint_io.utils import calculate_tensor_size
from colossalai.quantization.fp8 import all_gather_fp8
from colossalai.zero.low_level.bookkeeping import TensorBucket
from colossalai.zero.low_level.low_level_optim import (
    _MASTER_PARAM_STATE_KEY,
    LowLevelZeroOptimizer,
    _OrderedPGQueue,
    all_gather_into_flat_tensor_nd,
    calculate_global_norm_from_list,
    get_nd_rank,
    get_nd_world_size,
    release_param_grad,
    set_all_gather_handle,
)
from examples.worldmodel.cloudrobo_wm.flat_param12 import (
    assign_balanced_rank_owners,
    build_ds_contiguous_partition_plan,
    clip_grads_ds_style,
    clip_grads_ds_tensor_style,
    compute_ds_slice_grad_norm,
    compute_ds_style_grad_norm,
    plan_ds_ipg_subbuckets,
    pop_flat_elements,
)


class CloudRoboFlatZeroMixin:
    """Flat ZeRO-2 and DeepSpeed-compatible clipping for the CloudRobo experiment."""

    def __init__(self, *args, flat_param=False, flat_ds_exact=False, ds_grad_clip=False, **kwargs):
        self.grad_handles = []
        self._flat_param = bool(flat_param)
        self._flat_ds_exact = bool(flat_ds_exact)
        self._ds_grad_clip = bool(ds_grad_clip)
        self._ds_norm_tensors = []
        if self._flat_ds_exact and not self._flat_param:
            raise ValueError("flat_ds_exact requires flat_param=True")
        if self._flat_param:
            bound = signature(super().__init__).bind(*args, **kwargs)
            bound.apply_defaults()
            opts = bound.arguments
            optimizer = opts["optimizer"]
            groups = opts.get("pg_to_param_list")
            dp_group = opts.get("dp_process_group")
            extra_group = opts.get("extra_dp_group")
            if groups is None:
                pg = dist.group.WORLD if dp_group is None else dp_group
                groups = {(extra_group, pg) if extra_group is not None else pg: []}
            if (
                not opts.get("partition_grad", False)
                or not opts.get("master_weights", True)
                or opts.get("cpu_offload", False)
                or opts.get("fp8_communication", False)
                or opts.get("replica_group") is not None
                or opts.get("grad_sync_plan")
                or opts.get("overlap_communication", False)
                or opts.get("overlap_allgather", False)
                or opts.get("reuse_fp32_grad", False)
                or opts.get("allgather_bucket_size") is not None
                or extra_group is not None
                or len(optimizer.param_groups) != 1
                or len(groups) != 1
                or isinstance(next(iter(groups)), tuple)
            ):
                raise ValueError(
                    "flat_param requires ZeRO-2 with FP32 masters, one parameter group and one DP group, without offload, FP8, overlap, replica, sync plan or buffer options"
                )
            if opts.get("gradient_order") is None:
                raise ValueError("flat_param requires gradient_order")
            flat_dtype = opts.get("forced_dtype") or optimizer.param_groups[0]["params"][0].dtype
            if self._flat_ds_exact and (
                flat_dtype != torch.bfloat16 or opts.get("communication_dtype") not in (None, torch.float32)
            ):
                raise ValueError("flat_ds_exact requires BF16 working parameters and FP32 communication")
            if self._flat_ds_exact and opts["reduce_bucket_size"] < 1:
                raise ValueError("flat_ds_exact requires a positive reduce_bucket_size")
            if flat_dtype == torch.float16:
                raise ValueError("flat_param does not support FP16 working parameters")
            if not flat_dtype.is_floating_point:
                raise ValueError("flat_param requires floating-point working parameters")
            if optimizer.state:
                raise ValueError("flat_param requires an optimizer without existing state")
            pg = next(iter(groups))
            norm_pg = opts.get("grad_norm_process_group")
            if norm_pg is not None and norm_pg is not pg:
                raise ValueError("flat_param requires the DP group for gradient norm reduction")
            if opts["reduce_bucket_size"] <= 0:
                raise ValueError("reduce_bucket_size must be positive")
        super().__init__(*args, **kwargs)

    def _init_master_params(self):
        if not self._flat_param:
            return super()._init_master_params()
        if self._flat_ds_exact and (
            not self._ordered_config.fp32_reduce or not self._ordered_config.round_reduced_to_grad_dtype
        ):
            raise ValueError("flat_ds_exact requires ordered FP32 reduction with gradient dtype rounding")
        self._init_flat_params(next(iter(self.pg_to_param_list)))

    def _init_flat_params(self, pg):
        if self._flat_ds_exact:
            return self._init_flat_ds_exact(pg)
        ordered = [p for p, _ in self._ordered_gradients]
        if {id(p) for p in self.pg_to_param_list[pg] if p.requires_grad} != {id(p) for p in ordered}:
            raise ValueError("flat_param DP group must contain every trainable optimizer parameter")
        if any(not p.is_contiguous() for p in ordered):
            raise ValueError("flat_param requires contiguous working parameters")
        if any(p.device != ordered[0].device for p in ordered):
            raise ValueError("flat_param requires all parameters on one device")
        self._flat_pg = pg
        self._flat_world_size = dist.get_world_size(pg)
        self._flat_rank = dist.get_rank(pg)
        self._flat_plan = assign_balanced_rank_owners(ordered, self._flat_world_size)
        self._flat_working = torch.zeros(
            (self._flat_world_size, self._flat_plan.partition_size), dtype=self._dtype, device=ordered[0].device
        )
        with torch.no_grad():
            for rank, params in enumerate(self._flat_plan.rank_params):
                for param in params:
                    start, end = self._flat_plan.rank_spans[rank][id(param)]
                    view = self._flat_working[rank, start:end].view_as(param)
                    view.copy_(param.data)
                    param.data = view
        valid = self._flat_plan.rank_valid_lengths[self._flat_rank]
        self._flat_master = self._flat_working[self._flat_rank, :valid].detach().clone().float()
        self._flat_grad = None
        self._flat_has_grad = False
        self._flat_deques = [deque() for _ in range(self._flat_world_size)]
        self._flat_queued = [0] * self._flat_world_size
        self._flat_offset = 0
        self._flat_chunk_size = max(1, self._reduce_bucket_size // self._flat_world_size)
        masters = [self._flat_master] if valid else []
        self._master_param_groups_of_current_rank[0] = masters
        self.optim.param_groups[0]["params"] = masters

    def _init_flat_ds_exact(self, pg):
        # Partition parameters in optimizer registration order, independently of hook order.
        params = self._working_param_groups[0]
        if {id(p) for p in self.pg_to_param_list[pg] if p.requires_grad} != {id(p) for p in params}:
            raise ValueError("flat_ds_exact DP group must contain every trainable parameter")
        if any(not p.is_contiguous() or p.dtype != self._dtype or p.device != params[0].device for p in params):
            raise ValueError("flat_ds_exact requires contiguous BF16 parameters on one device")
        self._flat_pg = pg
        self._flat_world_size = dist.get_world_size(pg)
        self._flat_rank = dist.get_rank(pg)
        self._flat_plan = build_ds_contiguous_partition_plan(params, self._flat_world_size)
        self._flat_working = torch.zeros(
            (self._flat_world_size, self._flat_plan.partition_size), dtype=self._dtype, device=params[0].device
        )
        self._flat_ds_param_offsets = []
        self._flat_ds_offsets = {}
        offset = 0
        with torch.no_grad():
            for param in params:
                end = offset + param.numel()
                view = self._flat_working.view(-1)[offset:end].view_as(param)
                view.copy_(param.data)
                param.data = view
                self._flat_ds_param_offsets.append((param, offset, end))
                self._flat_ds_offsets[id(param)] = (offset, end)
                offset = end
        self._flat_master = self._flat_working[self._flat_rank].detach().clone().float()
        self._flat_grad = None
        self._flat_has_grad = False
        self._flat_deques = [deque() for _ in range(self._flat_world_size)]
        self._flat_queued = [0] * self._flat_world_size
        self._flat_offset = 0
        self._flat_ds_ipg_buffer = torch.empty(self._reduce_bucket_size, dtype=self._dtype, device=params[0].device)
        ordered = [p for p, _ in self._ordered_gradients]
        planned = plan_ds_ipg_subbuckets(
            self._flat_plan, ordered, self._reduce_bucket_size, use_multi_rank_bucket_allreduce=True
        )
        buckets, current, count = [], [], 0
        for param in ordered:
            if current and count + param.numel() > self._reduce_bucket_size:
                buckets.append(current)
                current, count = [], 0
            current.append(param)
            count += param.numel()
        if current:
            buckets.append(current)
        assert len(buckets) == len(planned)
        self._flat_ds_schedule = []
        for bucket, subbuckets in zip(buckets, planned):
            offsets, count = {}, 0
            for param in bucket:
                offsets[id(param)] = count
                count += param.numel()
            scheduled = []
            for ranges in subbuckets:
                start = ranges[0][1]
                end = start
                for _, offset, length in ranges:
                    assert offset == end
                    end += length
                scheduled.append((start, end, []))
            for part in self._flat_plan.rank_slices[self._flat_rank]:
                base = offsets.get(id(part.param))
                if base is None:
                    continue
                ipg_offset = base + part.param_offset
                matching = [
                    (start, writes)
                    for start, end, writes in scheduled
                    if start <= ipg_offset and ipg_offset + part.numel <= end
                ]
                assert len(matching) == 1
                start, writes = matching[0]
                writes.append((ipg_offset - start, part.partition_offset, part.numel))
            self._flat_ds_schedule.append((tuple(id(param) for param in bucket), count, scheduled))
        self._flat_ds_bucket_idx = 0
        self._flat_ds_bucket_numel = 0
        self._flat_ds_bucket_pids = []
        self._flat_ds_oversized = None
        self._master_param_groups_of_current_rank[0] = [self._flat_master]
        self.optim.param_groups[0]["params"] = [self._flat_master]

    def _flat_ds_enqueue(self, param):
        if self._flat_ds_bucket_numel and self._flat_ds_bucket_numel + param.numel() > self._reduce_bucket_size:
            self._flush_flat_ds_bucket()
        flat = param.grad.detach().contiguous().view(-1)
        param.grad = None
        if param.numel() > self._reduce_bucket_size:
            assert self._flat_ds_bucket_numel == 0
            self._flat_ds_oversized = flat
            self._flat_ds_bucket_numel = param.numel()
            self._flat_ds_bucket_pids.append(id(param))
            self._flush_flat_ds_bucket()
        else:
            start = self._flat_ds_bucket_numel
            self._flat_ds_ipg_buffer[start : start + param.numel()].copy_(flat)
            self._flat_ds_bucket_numel += param.numel()
            self._flat_ds_bucket_pids.append(id(param))

    def _flush_flat_ds_bucket(self):
        if self._flat_ds_bucket_numel == 0:
            return
        expected_pids, expected_numel, subbuckets = self._flat_ds_schedule[self._flat_ds_bucket_idx]
        assert tuple(self._flat_ds_bucket_pids) == expected_pids
        assert self._flat_ds_bucket_numel == expected_numel
        ipg = (
            self._flat_ds_oversized
            if self._flat_ds_oversized is not None
            else self._flat_ds_ipg_buffer[: self._flat_ds_bucket_numel]
        )
        ipg.div_(self._flat_world_size)
        if self._flat_grad is None:
            self._flat_grad = torch.zeros_like(self._flat_master)
        for start, end, writes in subbuckets:
            send = ipg[start:end].float()
            dist.all_reduce(send, group=self._flat_pg)
            for sub_offset, part_offset, numel in writes:
                owned = send[sub_offset : sub_offset + numel].to(self._dtype).float()
                dest = self._flat_grad[part_offset : part_offset + numel]
                if self._flat_has_grad:
                    dest.add_(owned)
                else:
                    dest.copy_(owned)
        self._flat_ds_oversized = None
        self._flat_ds_bucket_pids.clear()
        self._flat_ds_bucket_numel = 0
        self._flat_ds_bucket_idx += 1

    def _finish_flat_ds_gradients(self):
        queue = next(iter(self._ordered_pg_queues.values()))
        missing = False
        while queue.cursor < len(queue.items):
            if queue.cursor not in queue.ready:
                param, _ = queue.items[queue.cursor]
                param.grad = torch.zeros_like(param)
                missing = True
                queue.ready.add(queue.cursor)
                queue.pending_bytes += param.numel() * param.element_size()
            self._drain_ordered_queue(queue)
        self._flush_flat_ds_bucket()
        assert self._flat_ds_bucket_idx == len(self._flat_ds_schedule)
        self._flat_ds_bucket_idx = 0
        if self._flat_grad is None:
            self._flat_grad = torch.zeros_like(self._flat_master)
        queue.cursor = 0
        queue.pending_bytes = 0
        self._flat_has_grad = True
        if self._ordered_config.missing_grad_policy == "error":
            flag = torch.tensor(int(missing), device=self._flat_working.device, dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self._flat_pg)
            if flag.item():
                self.zero_grad()
                raise RuntimeError("An ordered trainable parameter did not participate in backward on every DP rank")

    def _flat_ds_step(self):
        if not self._flat_has_grad:
            return
        slices = [
            self._flat_grad[x.partition_offset : x.partition_offset + x.numel]
            for x in self._flat_plan.rank_slices[self._flat_rank]
        ]
        norm = compute_ds_slice_grad_norm(slices, [self._flat_pg], self._flat_working.device, mask_nonfinite=False)
        if not torch.isfinite(norm).item():
            self._current_grad_norm = float("nan")
            self.zero_grad()
            if self._ordered_config.raise_on_nonfinite:
                raise FloatingPointError("Nonfinite ordered ZeRO-2 gradient norm")
            return
        self._current_grad_norm = float(norm.item())
        div_scale = self.mixed_precision_mixin.get_grad_div_scale() if self.mixed_precision_mixin else 1.0
        clip_grads_ds_tensor_style([self._flat_grad], norm, self._clip_grad_norm, div_scale)
        self._flat_master.grad = self._flat_grad
        self.optim.step()
        self._flat_master.grad = None
        self._flat_all_gather()

    def _drain_ordered_queue(self, queue: _OrderedPGQueue):
        while queue.cursor in queue.ready:
            queue.ready.remove(queue.cursor)
            param, group_id = queue.items[queue.cursor]
            queue.pending_bytes -= param.numel() * param.element_size()
            if self._flat_param:
                self._flat_enqueue(param)
            else:
                self._add_to_single_bucket_store(param, group_id, queue.bucket_store)
            queue.cursor += 1

    def _flat_enqueue(self, param):
        if self._flat_ds_exact:
            return self._flat_ds_enqueue(param)
        owner = self._flat_plan.owner_by_pid[id(param)]
        self._flat_deques[owner].append(param.grad.detach().contiguous().reshape(-1))
        self._flat_queued[owner] += param.numel()
        param.grad = None
        while min(self._flat_queued) >= self._flat_chunk_size:
            self._flush_flat_bucket(self._flat_chunk_size)

    def _flush_flat_bucket(self, n):
        reduce_dtype = torch.float32 if self._ordered_config.fp32_reduce else self._dtype
        comm_dtype = self._communication_dtype or reduce_dtype
        send = torch.empty((self._flat_world_size, n), dtype=reduce_dtype, device=self._flat_working.device)
        for rank, queue in enumerate(self._flat_deques):
            pieces = pop_flat_elements(queue, n)
            send[rank].copy_(pieces[0] if len(pieces) == 1 else torch.cat(pieces))
            self._flat_queued[rank] -= n
        send.div_(self._flat_world_size)
        comm_send = send.view(-1) if comm_dtype == reduce_dtype else send.view(-1).to(comm_dtype)
        received = torch.empty(n, device=send.device, dtype=comm_dtype)
        dist.reduce_scatter_tensor(received, comm_send, group=self._flat_pg)
        received = received.to(reduce_dtype)
        if self._ordered_config.round_reduced_to_grad_dtype:
            received = received.to(self._dtype).to(reduce_dtype)
        start = self._flat_offset
        valid = self._flat_plan.rank_valid_lengths[self._flat_rank]
        end = min(start + n, valid)
        if end > start:
            if self._flat_grad is None:
                self._flat_grad = torch.empty(valid, dtype=torch.float32, device=self._flat_working.device)
            dest = self._flat_grad[start:end]
            source = received[: end - start].float()
            if self._flat_has_grad:
                dest.add_(source)
            else:
                dest.copy_(source)
        self._flat_offset += n

    def _finish_flat_gradients(self):
        if self._flat_ds_exact:
            return self._finish_flat_ds_gradients()
        queue = next(iter(self._ordered_pg_queues.values()))
        missing = False
        while queue.cursor < len(queue.items):
            if queue.cursor not in queue.ready:
                param, _ = queue.items[queue.cursor]
                param.grad = torch.zeros_like(param)
                queue.ready.add(queue.cursor)
                queue.pending_bytes += param.numel() * param.element_size()
                missing = True
            self._drain_ordered_queue(queue)
        while max(self._flat_queued):
            n = min(self._flat_chunk_size, max(self._flat_queued))
            for rank in range(self._flat_world_size):
                pad = max(0, n - self._flat_queued[rank])
                if pad:
                    self._flat_deques[rank].append(
                        torch.zeros(pad, device=self._flat_working.device, dtype=self._dtype)
                    )
                    self._flat_queued[rank] += pad
            self._flush_flat_bucket(n)
        assert self._flat_offset == max(self._flat_plan.rank_valid_lengths)
        self._flat_offset = 0
        queue.cursor = 0
        queue.pending_bytes = 0
        self._flat_has_grad = True
        if self._ordered_config.missing_grad_policy == "error":
            flag = torch.tensor(int(missing), device=self._flat_working.device, dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self._flat_pg)
            if flag.item():
                self.zero_grad()
                raise RuntimeError("An ordered trainable parameter did not participate in backward on every DP rank")

    def _finish_ordered_gradients(self):
        if self._flat_param:
            return self._finish_flat_gradients()
        return super()._finish_ordered_gradients()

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
        if self._flat_param:
            self._flat_grad = None
            self._flat_has_grad = False
            self._flat_offset = 0
            self._flat_queued = [0] * self._flat_world_size
            for q in self._flat_deques:
                q.clear()
            for q in self._ordered_pg_queues.values():
                q.ready.clear()
                q.cursor = 0
                q.pending_bytes = 0
            self._flat_master.grad = None
            if self._flat_ds_exact:
                self._flat_ds_oversized = None
                self._flat_ds_bucket_pids.clear()
                self._flat_ds_bucket_numel = 0
                self._flat_ds_bucket_idx = 0

    def step(self, closure=None):
        if not self._flat_param and not self._ds_grad_clip:
            return super().step(closure)
        assert closure is None, "closure is not supported by step()"
        if not self.require_grad_sync:
            return

        if self.mixed_precision_mixin is not None and self.mixed_precision_mixin.should_skip_step():
            if self._verbose:
                self._logger.info(f"Found overflow. Skip step")
            self.zero_grad()
            return

        if self._flat_param:
            return self._flat_step()
        self._ds_norm_tensors = []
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

        # update working partition updated by the current rank: the master shards go back to the working dtype in
        # one multi-tensor copy, into buffers that are reused across steps
        writeback = []
        for group_id in range(self.num_param_groups):
            for master_param, working_param in zip(
                self.optim.param_groups[group_id]["params"], real_working_params[group_id]
            ):
                writeback.append((self._working_cast_buffer(master_param, working_param), master_param))
        self._multi_tensor_copy([buffer for buffer, _ in writeback], [master_param for _, master_param in writeback])

        for group_id in range(self.num_param_groups):
            master_working_param = self.optim.param_groups[group_id]["params"]
            for idx, master_param in enumerate(master_working_param):
                working_param = real_working_params[group_id][idx]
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
                        continue
                    try:
                        self.pg_to_tensor_bucket[pg].add_to_bucket(param_to_gather, write_back_tensor=working_param)
                    except RuntimeError:
                        self.pg_to_tensor_bucket[pg].all_gather(pg, fp8_communication=self._fp8_communication)
                        self.pg_to_tensor_bucket[pg].add_to_bucket(param_to_gather, write_back_tensor=working_param)
            self.optim.param_groups[group_id]["params"] = self._master_param_groups_of_current_rank[group_id]
        if not self._overlap_allgather:
            for pg, tensor_bucket in self.pg_to_tensor_bucket.items():
                if not tensor_bucket.is_empty():
                    tensor_bucket.all_gather(pg, fp8_communication=self._fp8_communication)

    def _flat_step(self):
        if self._flat_ds_exact:
            return self._flat_ds_step()
        if not self._flat_has_grad:
            return
        self._ds_norm_tensors = []
        spans = self._flat_plan.rank_spans[self._flat_rank]
        grads = (
            [self._flat_grad[start:end] for start, end in spans.values() if end > start]
            if self._flat_grad is not None
            else []
        )
        norm = self._compute_grad_norm(grads, weights=[1.0] * len(grads))
        if self._ordered_config.raise_on_nonfinite and not math.isfinite(norm):
            self.zero_grad()
            raise FloatingPointError("Nonfinite ordered ZeRO-2 gradient norm")
        self._current_grad_norm = norm
        self._unscale_and_clip_grads([self._flat_grad] if self._flat_grad is not None else [], norm)
        if self._flat_master.numel():
            self._flat_master.grad = self._flat_grad
        self.optim.step()
        self._flat_master.grad = None
        self._flat_all_gather()

    def _flat_all_gather(self):
        with torch.no_grad():
            if self._flat_ds_exact:
                send_shard = self._flat_master.to(self._dtype)
                dist.all_gather_into_tensor(self._flat_working.view(-1), send_shard, group=self._flat_pg)
                return
            send_shard = torch.zeros(
                self._flat_plan.partition_size, dtype=self._dtype, device=self._flat_working.device
            )
            valid = self._flat_plan.rank_valid_lengths[self._flat_rank]
            if valid:
                send_shard[:valid].copy_(self._flat_master)
            dist.all_gather_into_tensor(self._flat_working.view(-1), send_shard, group=self._flat_pg)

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
        if (
            self._ds_grad_clip
            and norm_type == 2
            and (self._master_weights or self._dtype in (torch.float32, torch.float64))
        ):
            if weights is None:
                weights = [self._grad_norm_weight(grad) for grad in gradients]
            value, tensor = compute_ds_style_grad_norm(
                gradients, self._grad_norm_process_groups(), device, weights=weights
            )
            self._ds_norm_tensors.append(tensor)
            if value is not None:
                return value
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

    def _unscale_and_clip_grads(self, grad_groups_flat, total_norm):
        # compute combined scale factor for this group
        div_scale = 1.0
        if self.mixed_precision_mixin is not None:
            div_scale = self.mixed_precision_mixin.get_grad_div_scale()

        if self._ds_grad_clip and self._clip_grad_norm > 0.0 and math.isfinite(total_norm):
            tensors = self._ds_norm_tensors
            limit = torch.finfo(torch.float32)
            factor = max(((total_norm / div_scale) + 1e-6) / self._clip_grad_norm, 1.0) * div_scale
            # Keep the float64 Python value if a float32 norm or clipping factor would overflow or underflow.
            extreme = (
                total_norm > limit.max
                or (0 < total_norm < limit.tiny)
                or factor > limit.max
                or not math.isfinite(factor)
                or (len(tensors) > 1 and total_norm > math.sqrt(limit.max))
            )
            if extreme:
                norm = total_norm
            elif tensors and all(t is not None for t in tensors):
                norm = tensors[0] if len(tensors) == 1 else torch.linalg.vector_norm(torch.cat(tensors)).reshape(1)
            else:
                norm = float(total_norm)
            clip_grads_ds_style(grad_groups_flat, norm, self._clip_grad_norm, div_scale)
            return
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

    def state_dict(
        self, pinned_state_dicts: Optional[Dict[str, Dict[str, torch.Tensor]]] = None, only_on_master: bool = False
    ) -> Dict:
        """Return PyTorch-style optimizer state, including FP32 masters for exact resume.

        Master tensors are stored under a private key inside each parameter state.
        ``load_state_dict`` removes this metadata before passing states to the optimizer.

        Returns:
            Dict: the pytorch form state_dict
        """
        if self._flat_param:
            raise NotImplementedError("flat_param optimizer checkpointing is not supported")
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
        if self._flat_param:
            raise NotImplementedError("flat_param optimizer checkpointing is not supported")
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
        if self._flat_param:
            raise NotImplementedError("flat_param optimizer checkpointing is not supported")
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
        if self._flat_ds_exact:
            with torch.no_grad():
                for param, start, end in self._flat_ds_param_offsets:
                    view = self._flat_working.view(-1)[start:end].view_as(param)
                    if param.data.data_ptr() != view.data_ptr():
                        view.copy_(param.data)
                        param.data = view
                self._flat_master.copy_(self._flat_working[self._flat_rank])
            return
        if self._flat_param:
            with torch.no_grad():
                for rank, params in enumerate(self._flat_plan.rank_params):
                    for param in params:
                        start, end = self._flat_plan.rank_spans[rank][id(param)]
                        view = self._flat_working[rank, start:end].view_as(param)
                        if param.data.data_ptr() != view.data_ptr():
                            view.copy_(param.data)
                            param.data = view
                self._flat_master.copy_(self._flat_working[self._flat_rank, : self._flat_master.numel()])
            return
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

    def get_param_grad(self, working_param: nn.Parameter) -> Tensor:
        if self._flat_ds_exact:
            if not self._flat_has_grad:
                return None
            start, end = self._flat_ds_offsets[id(working_param)]
            full = torch.empty(
                self._flat_world_size * self._flat_plan.partition_size,
                device=self._flat_grad.device,
                dtype=self._flat_grad.dtype,
            )
            dist.all_gather_into_tensor(full, self._flat_grad, group=self._flat_pg)
            return full[start:end].view_as(working_param)
        if self._flat_param:
            if not self._flat_has_grad:
                return None
            owner = self._flat_plan.owner_by_pid[id(working_param)]
            start, end = self._flat_plan.rank_spans[owner][id(working_param)]
            grad = torch.empty(working_param.shape, dtype=torch.float32, device=working_param.device)
            if self._flat_rank == owner:
                grad.copy_(self._flat_grad[start:end].view_as(working_param))
            dist.broadcast(grad, src=dist.get_global_rank(self._flat_pg, owner), group=self._flat_pg)
            return grad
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
        if self._flat_ds_exact:
            if group_id != 0 or not self._flat_has_grad:
                return []
            return [
                self._flat_grad[x.partition_offset : x.partition_offset + x.numel]
                for x in self._flat_plan.rank_slices[self._flat_rank]
            ]
        if self._flat_param:
            if group_id != 0 or not self._flat_has_grad:
                return []
            return [
                self._flat_grad[start:end].view_as(p)
                for p in self._flat_plan.rank_params[self._flat_rank]
                for start, end in [self._flat_plan.rank_spans[self._flat_rank][id(p)]]
            ]
        working_grads = []
        for grad_store in self.pg_to_grad_store.values():
            working_grads.extend(grad_store.get_working_grads_by_group_id(group_id))
        return working_grads

    def get_param_id_for_grad(self, grad: Tensor) -> int:
        if self._flat_ds_exact:
            if not self._flat_has_grad:
                return None
            for x in self._flat_plan.rank_slices[self._flat_rank]:
                view = self._flat_grad[x.partition_offset : x.partition_offset + x.numel]
                if grad.data_ptr() == view.data_ptr() and grad.numel() == x.numel:
                    return id(x.param)
            return None
        if self._flat_param:
            if self._flat_grad is None:
                return None
            for p in self._flat_plan.rank_params[self._flat_rank]:
                start, end = self._flat_plan.rank_spans[self._flat_rank][id(p)]
                if grad.data_ptr() == self._flat_grad[start:end].data_ptr() and grad.numel() == p.numel():
                    return id(p)
            return None
        param_id = None
        for grad_store in self.pg_to_grad_store.values():
            id_maybe_none = grad_store.get_param_id_for_grad(grad)
            if id_maybe_none is not None:
                if param_id is not None:
                    raise ValueError("The grad mapping is not unique")
                param_id = id_maybe_none
        return param_id

    def get_working_grad_by_param_id(self, param_id: int) -> Tensor:
        if self._flat_ds_exact:
            if not self._flat_has_grad:
                return None
            for x in self._flat_plan.rank_slices[self._flat_rank]:
                if id(x.param) == param_id:
                    grad = self._flat_grad[x.partition_offset : x.partition_offset + x.numel]
                    return grad.view_as(x.param) if x.numel == x.param.numel() else grad
            return None
        if self._flat_param:
            if not self._flat_has_grad or self._flat_plan.owner_by_pid[param_id] != self._flat_rank:
                return None
            start, end = self._flat_plan.rank_spans[self._flat_rank][param_id]
            param = next(p for p in self._flat_plan.rank_params[self._flat_rank] if id(p) == param_id)
            return self._flat_grad[start:end].view_as(param)
        grad_store = self.pid_to_grad_store[param_id]
        return grad_store.get_working_grad_by_param_id(param_id)

    def get_partitioned_gradients_by_param_id(self, group_id: int, param_id: int) -> List:
        if self._flat_param:
            grad = self.get_working_grad_by_param_id(param_id) if group_id == 0 else None
            return [] if grad is None else [grad]
        grad_store = self.pid_to_grad_store[param_id]
        return grad_store.get_partitioned_gradients_by_param_id(group_id, param_id)


class CloudRoboLowLevelZeroOptimizer(CloudRoboFlatZeroMixin, LowLevelZeroOptimizer):
    pass


class CloudRoboHybridParallelZeroOptimizer(CloudRoboFlatZeroMixin, HybridParallelZeroOptimizer):
    def __init__(self, *args, flat_param=False, flat_ds_exact=False, ds_grad_clip=False, **kwargs):
        self.grad_handles = []
        options = signature(HybridParallelZeroOptimizer.__init__).bind(self, *args, **kwargs)
        options.apply_defaults()
        opts = options.arguments
        if flat_ds_exact and (not flat_param or not opts["partition_grad"] or opts["replica_group"] is not None):
            raise ValueError("flat_ds_exact requires flat parameters and pure data parallel ZeRO-2")
        if flat_param and (
            opts["use_pipeline"]
            or (opts["tp_process_group"] is not None and dist.get_world_size(opts["tp_process_group"]) > 1)
            or (opts["pp_process_group"] is not None and dist.get_world_size(opts["pp_process_group"]) > 1)
        ):
            raise ValueError("flat_param does not support tensor or pipeline parallelism")
        super().__init__(*args, flat_param=flat_param, flat_ds_exact=flat_ds_exact, ds_grad_clip=ds_grad_clip, **kwargs)
