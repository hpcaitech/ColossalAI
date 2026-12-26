from collections import defaultdict
from types import MethodType
from typing import Callable, Dict, List, Optional, OrderedDict, Tuple

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup
from torch.nn import Module
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler as LRScheduler
from torch.utils.data import DataLoader

from colossalai.booster.plugin.hybrid_parallel_plugin import (
    PRECISION_TORCH_TYPE,
    HybridParallelAMPOptimizer,
    HybridParallelModule,
    HybridParallelNaiveOptimizer,
    HybridParallelPlugin,
    HybridParallelZeroOptimizer,
    get_param_info,
)
from colossalai.checkpoint_io import MoECheckpointIO
from colossalai.cluster.process_group_mesh import ProcessGroupMesh
from colossalai.interface import ModelWrapper, OptimizerWrapper
from colossalai.interface.optimizer import DistributedOptim
from colossalai.logging import get_dist_logger
from colossalai.moe._zero2_sync import MoeZero2GradSync
from colossalai.nn.optimizer import cast_to_distributed
from colossalai.pipeline.schedule.interleaved_pp import InterleavedSchedule
from colossalai.pipeline.schedule.one_f_one_b import OneForwardOneBackwardSchedule
from colossalai.pipeline.schedule.zero_bubble_pp import ZeroBubbleVPipeScheduler
from colossalai.pipeline.stage_manager import PipelineStageManager
from colossalai.shardformer.policies.base_policy import Policy
from colossalai.shardformer.shard.grad_ckpt_config import GradientCheckpointConfig
from colossalai.shardformer.shard.shard_config import SUPPORT_SP_MODE, ShardConfig
from colossalai.tensor.d_tensor import is_customized_distributed_tensor
from colossalai.tensor.moe_tensor.api import is_moe_tensor, is_moe_tensor_ep_fused
from colossalai.tensor.moe_tensor.grad_sync import GradSyncSpec, build_grad_sync_plan, has_reduction_scaled_experts


def _check_moe_zero2_config(
    *,
    tp_size,
    pp_size,
    ep_size,
    sequence_parallelism,
    overlap_communication,
    overlap_allgather,
    fp8_communication,
    use_fp8=False,
    precision=None,
):
    unsupported = []
    for enabled, name in (
        (tp_size != 1 and (tp_size != 2 or ep_size != 1), "tensor parallelism outside TP=2, EP=1"),
        (pp_size != 1, "pipeline parallelism"),
        (sequence_parallelism, "sequence parallelism"),
        (overlap_communication, "communication overlap"),
        (overlap_allgather, "all-gather overlap"),
        (fp8_communication or use_fp8, "FP8"),
        (precision is not None and precision not in ("fp16", "bf16"), "precision other than fp16/bf16"),
    ):
        if enabled:
            unsupported.append(name)
    if unsupported:
        raise ValueError("MoE ZeRO-2 post-backward synchronization does not support " + ", ".join(unsupported))


class MoeHybridParallelZeroOptimizer(HybridParallelZeroOptimizer):
    """MoE ZeRO optimizer with fixed post-backward synchronization for stage 2.

    Stage 2 agrees whole-Parameter participation within each replica group before
    reducing deterministic buckets. Gradients are partitioned after reduction,
    but complete local gradients remain on device until backward finishes.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        model: Module,
        use_pipeline: bool,
        dp_process_group: Optional[ProcessGroup],  # the dp pg for comm
        tp_process_group: Optional[ProcessGroup],  # if using tp
        pp_process_group: Optional[ProcessGroup],  # if using pp
        moe_dp_group: ProcessGroup,  # moe dp pg for comm
        param_info: OrderedDict,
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
        forced_dtype: Optional[torch.dtype] = None,
        overlap_allgather: bool = False,
        grad_sync_plan: Optional[Dict[torch.nn.Parameter, GradSyncSpec]] = None,
        offload_writeback_cache: bool = True,
    ):
        model_parameter_ids = {id(param) for param in model.parameters()}
        tracked_parameters = tuple(
            param for group in optimizer.param_groups for param in group["params"] if id(param) in model_parameter_ids
        )
        if partition_grad:
            shard_config = getattr(model, "shard_config", None)
            tp_size = dist.get_world_size(tp_process_group) if tp_process_group is not None else 1
            if getattr(shard_config, "enable_tensor_parallelism", False):
                tp_size = max(tp_size, getattr(shard_config, "tensor_parallel_size", 1))
            pp_size = dist.get_world_size(pp_process_group) if pp_process_group is not None else 1
            if getattr(model, "stage_manager", None) is not None:
                pp_size = max(pp_size, 2)
            _check_moe_zero2_config(
                tp_size=tp_size,
                pp_size=pp_size,
                ep_size=getattr(shard_config, "expert_parallel_size", None),
                sequence_parallelism=getattr(shard_config, "enable_sequence_parallelism", False),
                overlap_communication=overlap_communication,
                overlap_allgather=overlap_allgather,
                fp8_communication=getattr(shard_config, "fp8_communication", False),
                use_fp8=getattr(model, "use_fp8", False),
            )
            dense_group = dp_process_group if dp_process_group is not None else dist.group.WORLD
            expert_group = moe_dp_group if moe_dp_group is not None else dist.group.WORLD
            if tp_size == 2:
                if (
                    tp_process_group is None
                    or getattr(shard_config, "tensor_parallel_process_group", None) is not tp_process_group
                ):
                    raise ValueError("MoE ZeRO-2 tensor parallelism requires the model's explicit TP group")
                dense_ranks = dist.get_process_group_ranks(dense_group)
                tp_ranks = dist.get_process_group_ranks(tp_process_group)
                if (
                    len(tp_ranks) != 2
                    or len(set(tp_ranks).intersection(dense_ranks)) != 1
                    or dist.get_process_group_ranks(expert_group) != dense_ranks
                ):
                    raise ValueError("MoE ZeRO-2 requires orthogonal TP and DP groups and EP=1")
                experts = [param for param in model.parameters() if is_moe_tensor(param)]
                if not experts or not all(
                    is_moe_tensor_ep_fused(param) and is_customized_distributed_tensor(param) for param in experts
                ):
                    raise ValueError("MoE ZeRO-2 TP requires fused experts with registered TP slices")
            if not set(dist.get_process_group_ranks(expert_group)).issubset(dist.get_process_group_ranks(dense_group)):
                raise ValueError("MoE ZeRO-2 expert replica groups must be subgroups of the dense DP group")
            if grad_sync_plan is None:
                grad_sync_plan = build_grad_sync_plan(model.parameters(), dp_process_group, moe_dp_group)
        if dp_process_group is moe_dp_group:
            pg_param_list = {
                dp_process_group: list(model.parameters()),
            }
        else:
            pg_param_list = {
                dp_process_group: list(filter(lambda p: not is_moe_tensor(p), model.parameters())),
                moe_dp_group: list(filter(is_moe_tensor, model.parameters())),
            }

        if len(pg_param_list[moe_dp_group]) == 0:
            raise ValueError("No parameters found in moe_dp_group, please consider using HybridParallelPlugin instead")

        super().__init__(
            model=model,
            optimizer=optimizer,
            use_pipeline=use_pipeline,
            param_info=param_info,
            initial_scale=initial_scale,
            min_scale=min_scale,
            growth_factor=growth_factor,
            backoff_factor=backoff_factor,
            growth_interval=growth_interval,
            hysteresis=hysteresis,
            max_scale=max_scale,
            clip_grad_norm=clip_grad_norm,
            verbose=verbose,
            reduce_bucket_size=reduce_bucket_size,
            communication_dtype=communication_dtype,
            overlap_communication=overlap_communication,
            partition_grad=partition_grad,
            cpu_offload=cpu_offload,
            tp_process_group=tp_process_group,
            pp_process_group=pp_process_group,
            forced_dtype=forced_dtype,
            pg_to_param_list=pg_param_list,
            overlap_allgather=overlap_allgather,
            # the dp group spans the moe_dp and ep axes, so it covers every shard of dense and expert grads
            grad_norm_process_group=dp_process_group,
            grad_sync_plan=grad_sync_plan,
            offload_writeback_cache=offload_writeback_cache,
        )
        if self._partition_grads:
            self._moe_zero2_sync = MoeZero2GradSync(
                self._working_param_groups,
                self.param_to_pg,
                model.named_parameters(),
                list(self.pg_to_bucket_store),
                tracked_parameters=tracked_parameters,
                tp_group=tp_process_group if tp_size > 1 else None,
            )

    def _attach_reduction_hook(self):
        if not self._partition_grads:
            super()._attach_reduction_hook()

    def _assert_zero2_buckets_empty(self):
        if any(store.num_elements_in_bucket() or store._param_list for store in self.pg_to_bucket_store.values()):
            raise RuntimeError("MoE ZeRO-2 must flush every bucket before switching replica groups")

    def _zero2_optimizer_error(self):
        try:
            if len(self.optim.param_groups) != self.num_param_groups or any(
                len(group["params"]) != len(self._master_param_groups_of_current_rank[group_id])
                or any(
                    actual is not expected
                    for actual, expected in zip(group["params"], self._master_param_groups_of_current_rank[group_id])
                )
                for group_id, group in enumerate(self.optim.param_groups)
            ):
                return "optimizer parameter groups changed after MoE ZeRO-2 initialization"
        except (AttributeError, KeyError, TypeError, ValueError):
            return "optimizer parameter groups became invalid after MoE ZeRO-2 initialization"
        return None

    def _reduce_grad(self, partition_grad):
        if not partition_grad:
            return super()._reduce_grad(partition_grad)
        self._moe_zero2_sync.reduce(
            self._add_to_bucket,
            self._run_reduction,
            self._assert_zero2_buckets_empty,
            invalid_reason=self._zero2_optimizer_error(),
        )

    def step(self, *args, **kwargs):
        if self._partition_grads:
            invalid_reason = self._zero2_optimizer_error()
            try:
                if any(param.grad is not None for params in self._working_param_groups.values() for param in params):
                    invalid_reason = "MoE ZeRO-2 requires optimizer.backward() or backward_by_grad() before step()"
            except (AttributeError, TypeError):
                invalid_reason = "MoE ZeRO-2 working parameter groups became invalid"
            self._moe_zero2_sync.validate(invalid_reason=invalid_reason)
        return super().step(*args, **kwargs)


class MoeHybridParallelPlugin(HybridParallelPlugin):
    """
    Plugin for MoE Hybrid Parallel Training, which is similar to HybridParallelPlugin
    Tensor parallel, pipeline parallel and data parallel(DDP/ZeRO) can be picked and combined in this plugin.
    The size of tp and pp should be passed in by user, then the size of dp is automatically calculated from dp_size = world_size / (tp_size * pp_size).

    ```python
    from colossalai.booster import Booster
    from colossalai.booster.plugin import MoeHybridParallelPlugin

    model, train_dataset, optimizer, criterion = ...
    plugin =  MoeHybridParallelPlugin(tp_size=2, pp_size=2, ep_size=2)

    train_dataloader = plugin.prepare_dataloader(train_dataset, batch_size=8)
    booster = Booster(plugin=plugin)
    model, optimizer, criterion, train_dataloader, _ = booster.boost(model, optimizer, criterion, train_dataloader)
    ```

    Args:
        tp_size (int): The size of tensor parallelism. Tensor parallelism will not be used when tp_size is set to 1.
        pp_size (int): The number of pipeline stages in pipeline parallelism. Pipeline parallelism will not be used when pp_size is set to 1.
        ep_size (int): The size of expert parallelism
        sp_size (int): The size of sequence parallelism.
        precision (str, optional): Specifies the precision of parameters during training.
                                    Auto-mixied precision will be used when this argument is set to 'fp16' or 'bf16', otherwise model is trained with 'fp32'.
                                    Defaults to 'fp16'.
        zero_stage (int, optional): The stage of ZeRO for data parallelism. Can only be choosed from [0, 1, 2].
            Stage 2 uses experimental post-backward reduction and requires PP=1, TP=1 or (TP=2 and EP=1), no sequence parallelism,
            no FP8 and no communication/all-gather overlap. It retains complete gradients until backward ends.
                                        When set to 0, ZeRO will not be used. Defaults to 0.
        enable_all_optimization (bool, optional): Whether to switch on all the optimizations supported by Shardformer.
                                                    Currently all the optimization methods include fused normalization, flash attention and JIT.
                                                    Defaults to False.
        enable_fused_normalization (bool, optional): Whether to switch on fused normalization in Shardformer. Defaults to False.
        enable_flash_attention (bool, optional): Whether to switch on flash attention in Shardformer. Defaults to False.
        enable_jit_fused (bool, optional): Whether to switch on JIT in Shardformer. Default to False.
        enable_sequence_parallelism (bool): Whether to turn on sequence parallelism in Shardformer. Defaults to False.
        sequence_parallelism_mode (str): The Sequence parallelism mode. Can only be choosed from ["split_gather", "ring", "all_to_all"]. Defaults to "split_gather".
        parallel_output (bool): Whether to keep the output parallel when enabling tensor parallelism. Default to True.
        num_microbatches (int, optional): Number of microbatches when using pipeline parallelism. Defaults to None.
        microbatch_size (int, optional): Microbatch size when using pipeline parallelism.
            Either ``num_microbatches`` or ``microbatch_size`` should be provided if using pipeline.
            If ``num_microbatches`` is provided, this will be ignored. Defaults to None.
        initial_scale (float, optional): The initial loss scale of AMP. Defaults to 2**16.
        min_scale (float, optional): The minimum loss scale of AMP. Defaults to 1.
        growth_factor (float, optional): The multiplication factor for increasing loss scale when using AMP. Defaults to 2.
        backoff_factor (float, optional): The multiplication factor for decreasing loss scale when using AMP. Defaults to 0.5.
        growth_interval (int, optional): The number of steps to increase loss scale when no overflow occurs when using AMP. Defaults to 1000.
        hysteresis (int, optional):  The number of overflows before decreasing loss scale when using AMP. Defaults to 2.
        max_scale (float, optional): The maximum loss scale of AMP. Defaults to 2**32.
        max_norm (float, optional): Maximum norm for gradient clipping. Defaults to 0.
        broadcast_buffers (bool, optional): Whether to broadcast buffers in the beginning of training when using DDP. Defaults to True.
        ddp_bucket_cap_mb (int, optional): The bucket size in MB when using DDP. Defaults to 25.
        find_unused_parameters (bool, optional): Whether to find unused parameters when using DDP. Defaults to False.
        check_reduction (bool, optional): Whether to check reduction when using DDP. Defaults to False.
        gradient_as_bucket_view (bool, optional): Whether to use gradient as bucket view when using DDP. Defaults to False.
        static_graph (bool, optional): Whether to use static graph when using DDP. Defaults to False.
        zero_bucket_size_in_m (int, optional): Gradient reduce bucket size in million elements when using ZeRO. Defaults to 12.
        cpu_offload (bool, optional): Whether to open cpu_offload when using ZeRO. Defaults to False.
        communication_dtype (torch.dtype, optional): Communication dtype when using ZeRO. If not specified, the dtype of param will be used. Defaults to None.
        overlap_communication (bool, optional): Whether to overlap communication and computation when using ZeRO. Defaults to True.
        custom_policy (Policy, optional): Custom policy for Shardformer. Defaults to None.
        pp_style (str, optional): The style for pipeline parallelism. Defaults to '1f1b'.
        num_model_chunks (int, optional): The number of model chunks for interleaved pipeline parallelism. Defaults to 1.
        gradient_checkpoint_config (GradientCheckpointConfig, optional): Configuration for gradient checkpointing. Defaults to None.
        enable_metadata_cache (bool, optional): Whether to enable metadata cache for pipeline parallelism. Defaults to True.
        make_vocab_size_divisible_by (int, optional): it's used when padding the vocabulary size, to make it choose an faster kenel. Default to 64.
        overlap_p2p (bool, optional): Whether to overlap the p2p communication in pipeline parallelism.
        cast_inputs (bool, optional): Whether to cast every floating-point argument of the model's forward to the
            mixed-precision dtype. Defaults to True. See :class:`HybridParallelPlugin`.
        use_fp8 (bool, optional): Whether to enable fp8 mixed precision training. Defaults to False.
        cast_buffers (bool, optional): Whether the mixed-precision cast reaches the model's buffers as
            well as its parameters. Defaults to True; see HybridParallelPlugin.
        fp8_communication (bool, optional): Whether to enable fp8 communication. Defaults to False.
        offload_writeback_cache (bool, optional): Whether to retain working-dtype writeback buffers across steps
            with CPU offload. Defaults to True, preserving allocation reuse. Set False to use temporary inputs
            owned by synchronous parameter gathers/buckets and reduce retained accelerator memory. False requires
            ``cpu_offload=True`` and ``overlap_allgather=False`` and may increase allocation/copy-call overhead.
    """

    def __init__(
        self,
        tp_size: int,
        pp_size: int,
        ep_size: int,
        sp_size: int = None,
        precision: str = "fp16",
        zero_stage: int = 0,
        enable_all_optimization: bool = False,
        enable_fused_normalization: bool = False,
        enable_flash_attention: bool = False,
        enable_jit_fused: bool = False,
        enable_sequence_parallelism: bool = False,
        sequence_parallelism_mode: str = None,
        parallel_output: bool = True,
        num_microbatches: Optional[int] = None,
        microbatch_size: Optional[int] = None,
        initial_scale: float = 2**16,
        min_scale: float = 1,
        growth_factor: float = 2,
        backoff_factor: float = 0.5,
        growth_interval: int = 1000,
        hysteresis: int = 2,
        max_scale: float = 2**32,
        max_norm: float = 0,
        broadcast_buffers: bool = True,
        ddp_bucket_cap_mb: int = 25,
        find_unused_parameters: bool = False,
        check_reduction: bool = False,
        gradient_as_bucket_view: bool = False,
        static_graph: bool = False,
        zero_bucket_size_in_m: int = 12,
        cpu_offload: bool = False,
        communication_dtype: Optional[torch.dtype] = None,
        overlap_communication: bool = False,
        custom_policy: Policy = None,
        pp_style: str = "1f1b",
        num_model_chunks: int = 1,
        scheduler_nodes: List = None,
        num_layers_per_stage: Optional[List[int]] = None,
        gradient_checkpoint_config: Optional[GradientCheckpointConfig] = None,
        enable_metadata_cache: bool = True,
        make_vocab_size_divisible_by: int = 64,
        moe_dp_outside: bool = True,
        overlap_p2p: bool = True,
        overlap_allgather: bool = False,
        fp8_communication: bool = False,
        cast_inputs: bool = True,
        use_fp8: bool = False,
        cast_buffers: bool = True,
        offload_writeback_cache: bool = True,
    ) -> None:
        self.logger = get_dist_logger()
        if zero_stage == 2:
            _check_moe_zero2_config(
                tp_size=tp_size,
                pp_size=pp_size,
                ep_size=ep_size,
                sequence_parallelism=enable_sequence_parallelism,
                overlap_communication=overlap_communication,
                overlap_allgather=overlap_allgather,
                fp8_communication=fp8_communication,
                use_fp8=use_fp8,
                precision=precision,
            )
        elif overlap_communication:
            overlap_communication = False
            zero_stage = 1
            self.logger.warning(
                "MoE communication overlap is not supported; using zero_stage=1 " "with overlap_communication=False.",
                ranks=[0],
            )

        assert (
            dist.get_world_size() % (tp_size * pp_size) == 0
        ), f"World size {dist.get_world_size()} is not divisible by tp_size {tp_size} * pp_size {pp_size}"
        if enable_sequence_parallelism:
            self.sequence_parallelism_mode = (
                sequence_parallelism_mode if sequence_parallelism_mode is not None else "all_to_all"
            )
            assert (
                self.sequence_parallelism_mode in SUPPORT_SP_MODE
            ), f"Sequence parallelism mode {self.sequence_parallelism_mode} is not in the supported list {SUPPORT_SP_MODE}"
            if self.sequence_parallelism_mode in ["split_gather", "ring"]:
                assert (
                    tp_size > 1
                ), f"Sequence parallelism mode {self.sequence_parallelism_mode} must be enabled when using tensor parallelism"
                if sp_size != 1:
                    self.logger.warning(
                        f"The sp_size will be the same as tp_size in sequence parallelism mode {self.sequence_parallelism_mode},"
                        "will ignore the given sequence parallelism size.",
                        ranks=[0],
                    )
                self.sp_size = 1
                self.dp_size = dist.get_world_size() // (tp_size * pp_size)
            elif self.sequence_parallelism_mode in ["all_to_all"]:
                self.sp_size = 1 if sp_size is None else sp_size
                self.dp_size = dist.get_world_size() // (self.sp_size * pp_size * tp_size)
        else:
            self.dp_size = dist.get_world_size() // (tp_size * pp_size)
            assert (
                sp_size == 1 or sp_size is None
            ), f"You should not set sp_size when sequence parallelism is not enabled."
            self.sp_size = 1

        assert self.dp_size % ep_size == 0, f"dp_size should be divisible by ep_size, {self.dp_size=} {ep_size=}"
        self.moe_dp_size = self.dp_size // ep_size
        self.ep_size = ep_size
        self.tp_size = tp_size
        self.pp_size = pp_size
        self.precision = precision
        self.zero_stage = zero_stage
        self.cpu_offload = cpu_offload
        self.enable_all_optimization = enable_all_optimization
        self.enable_fused_normalization = enable_fused_normalization
        self.enable_flash_attention = enable_flash_attention
        self.enable_jit_fused = enable_jit_fused
        self.enable_sequence_parallelism = enable_sequence_parallelism
        if moe_dp_outside:
            self.moe_dp_axis, self.pp_axis, self.ep_axis, self.tp_axis, self.sp_axis = 0, 1, 2, 3, 4
            self.pg_mesh = ProcessGroupMesh(self.moe_dp_size, self.pp_size, self.ep_size, self.tp_size, self.sp_size)
        else:
            self.pp_axis, self.moe_dp_axis, self.ep_axis, self.tp_axis, self.sp_axis = 0, 1, 2, 3, 4
            self.pg_mesh = ProcessGroupMesh(self.pp_size, self.moe_dp_size, self.ep_size, self.tp_size, self.sp_size)

        self.stage_manager = None
        self.scheduler = None
        self.custom_policy = custom_policy
        assert zero_stage in (0, 1, 2)
        if self.pp_size > 1:
            assert pp_style in ["1f1b", "interleaved", "zbv"], "Unsupported pipeline parallelism style"
            assert (
                pp_style in ["interleaved", "zbv"] or num_model_chunks == 1
            ), "num_model_chunks must be 1 when using 1f1b"
            assert (
                pp_style in ["1f1b", "interleaved"] or num_model_chunks == 2
            ), "num_model_chunks must be 2 when using zero bubble pipeline"
            assert (
                num_microbatches is not None or microbatch_size is not None
            ), "num_microbatches or microbatch_size must be specified when using pipeline parallelism"
            assert (
                self.zero_stage <= 1
            ), "To avoid prohibitive gradient synchronization costs, zero stage must be 0 or 1 when using pipeline parallelism"
            self.stage_manager = PipelineStageManager(
                self.pg_mesh,
                pipeline_axis=self.pp_axis,
                enable_interleave=(pp_style == "interleaved" or pp_style == "zbv"),
                num_model_chunks=num_model_chunks,
                num_layers_per_stage=num_layers_per_stage,
                use_zbv=(pp_style == "zbv"),
            )

            if pp_style == "interleaved":
                assert num_model_chunks > 1, "number of model chunks must be > 1 when using interleaved"
                self.scheduler = InterleavedSchedule(
                    stage_manager=self.stage_manager,
                    num_model_chunks=num_model_chunks,
                    num_microbatch=num_microbatches,
                    microbatch_size=microbatch_size,
                    enable_metadata_cache=enable_metadata_cache,
                    overlap_p2p=overlap_p2p,
                )
            elif pp_style == "1f1b":
                self.scheduler = OneForwardOneBackwardSchedule(
                    stage_manager=self.stage_manager,
                    num_microbatches=num_microbatches,
                    microbatch_size=microbatch_size,
                    enable_metadata_cache=enable_metadata_cache,
                )
            elif pp_style == "zbv":
                assert num_model_chunks > 1, "number of model chunks must be > 1 when using ZerbubbleV"
                self.scheduler = ZeroBubbleVPipeScheduler(
                    schedule=scheduler_nodes,
                    stage_manager=self.stage_manager,
                    num_model_chunks=num_model_chunks,
                    num_microbatch=num_microbatches,
                    overlap_p2p=overlap_p2p,
                )
            else:
                raise NotImplementedError()

        self.tp_group = self.pg_mesh.get_group_along_axis(self.tp_axis)
        self.dp_group = self.pg_mesh.get_group_along_axis([self.moe_dp_axis, self.ep_axis])
        self.pp_group = self.pg_mesh.get_group_along_axis(self.pp_axis)
        self.moe_dp_group = self.pg_mesh.get_group_along_axis(self.moe_dp_axis)
        self.ep_group = self.pg_mesh.get_group_along_axis(self.ep_axis)
        if self.enable_sequence_parallelism and self.sequence_parallelism_mode in ["split_gather", "ring"]:
            self.sp_group = self.pg_mesh.get_group_along_axis(self.tp_axis)
        else:
            self.sp_group = self.pg_mesh.get_group_along_axis(self.sp_axis)

        # sync gradients across DP * SP ranks
        if self.enable_sequence_parallelism and self.sequence_parallelism_mode == "all_to_all":
            self.mixed_dp_group = self.pg_mesh.create_group_along_axis([self.moe_dp_axis, self.ep_axis, self.sp_axis])
            self.dp_size = dist.get_world_size(self.mixed_dp_group)
            # sp ranks hold the same experts but see different tokens, so expert grads are synced over moe_dp * sp
            self.mixed_moe_dp_group = self.pg_mesh.create_group_along_axis([self.moe_dp_axis, self.sp_axis])
        else:
            self.mixed_dp_group = self.dp_group
            self.mixed_moe_dp_group = self.moe_dp_group

        self.cast_inputs = cast_inputs
        self.use_fp8 = use_fp8
        self.cast_buffers = cast_buffers

        self.shard_config = ShardConfig(
            tensor_parallel_process_group=self.tp_group,
            sequence_parallel_process_group=self.sp_group,
            ep_group=self.ep_group,
            moe_dp_group=self.moe_dp_group,
            pipeline_stage_manager=self.stage_manager,
            enable_tensor_parallelism=self.tp_size > 1,
            enable_all_optimization=self.enable_all_optimization,
            enable_fused_normalization=self.enable_fused_normalization,
            enable_flash_attention=self.enable_flash_attention,
            enable_jit_fused=self.enable_jit_fused,
            enable_sequence_parallelism=enable_sequence_parallelism,
            sequence_parallelism_mode=sequence_parallelism_mode,
            parallel_output=parallel_output,
            make_vocab_size_divisible_by=make_vocab_size_divisible_by,
            gradient_checkpoint_config=gradient_checkpoint_config,
            fp8_communication=fp8_communication,
        )
        self.amp_config = dict(
            initial_scale=initial_scale,
            growth_factor=growth_factor,
            backoff_factor=backoff_factor,
            growth_interval=growth_interval,
            hysteresis=hysteresis,
            min_scale=min_scale,
            max_scale=max_scale,
        )

        self.ddp_config = dict(
            broadcast_buffers=broadcast_buffers,
            bucket_cap_mb=ddp_bucket_cap_mb,
            find_unused_parameters=find_unused_parameters,
            check_reduction=check_reduction,
            gradient_as_bucket_view=gradient_as_bucket_view,
            static_graph=static_graph,
        )

        self.zero_config = dict(
            reduce_bucket_size=zero_bucket_size_in_m * 1024 * 1024,
            communication_dtype=communication_dtype,
            overlap_communication=overlap_communication,
            cpu_offload=cpu_offload,
            partition_grad=(self.zero_stage == 2),
            forced_dtype=PRECISION_TORCH_TYPE[precision],
            overlap_allgather=overlap_allgather,
            offload_writeback_cache=offload_writeback_cache,
        )

        self.max_norm = max_norm

    def get_checkpoint_io(self) -> MoECheckpointIO:
        return MoECheckpointIO(
            self.mixed_dp_group,
            self.pp_group,
            self.tp_group,
            self.sp_group,
            self.ep_group,
            self.mixed_moe_dp_group,
            self.zero_stage,
        )

    def configure(
        self,
        model: Module,
        optimizer: Optional[Optimizer] = None,
        criterion: Optional[Callable] = None,
        dataloader: Optional[DataLoader] = None,
        lr_scheduler: Optional[LRScheduler] = None,
    ) -> Tuple[Module, OptimizerWrapper, Callable, DataLoader, LRScheduler]:
        param_info = get_param_info(optimizer)

        # TODO: Support Galore + ZeRO
        # Replace with distributed implementation if exists
        optimizer = cast_to_distributed(optimizer, lr_scheduler)

        if not isinstance(model, ModelWrapper):
            use_ddp = (self.dp_size > 1 and self.pp_size == 1 and self.zero_stage == 0) or (
                self.dp_size == 1
                and self.pp_size == 1
                and self.enable_sequence_parallelism
                and self.sequence_parallelism_mode == "all_to_all"
            )

            if use_ddp:
                self.logger.warning(
                    f"Will have to check all params are used in pytorch DDP since not all experts are always activated",
                    ranks=[0],
                )
                self.ddp_config["find_unused_parameters"] = True

                if dist.get_process_group_ranks(self.mixed_dp_group) != dist.get_process_group_ranks(self.moe_dp_group):
                    raise ValueError(
                        f"if pytorch DDP is used, dp_group and moe_dp_group are expected to be the same since DDP can only reduce grad across a single group, but found dp_group {dist.get_process_group_ranks(dp_group)} and moe_dp_group {dist.get_process_group_ranks(self.moe_dp_group)}, you might want to modify your config to bypass DDP \nhint: check the above ddp condition to by pass this"
                    )

            model = HybridParallelModule(
                module=model,
                precision=self.precision,
                shard_config=self.shard_config,
                dp_group=self.mixed_dp_group,
                tp_group=self.tp_group,
                sp_group=self.sp_group,
                use_ddp=use_ddp,
                ddp_config=self.ddp_config,
                custom_policy=self.custom_policy,
                cast_inputs=self.cast_inputs,
                use_fp8=self.use_fp8,
                cast_buffers=self.cast_buffers,
            )
        if optimizer is not None and not isinstance(optimizer, OptimizerWrapper):
            if self.zero_stage == 0:
                if has_reduction_scaled_experts(model.parameters()):
                    raise NotImplementedError(
                        "Experts with ExpertGradScale.IN_REDUCTION need the gradient sync plan, which only the ZeRO "
                        "optimizer reads so far; use zero_stage >= 1 or ExpertGradScale.IN_FORWARD."
                    )
                is_zero = False
                if self.precision in ["fp16", "bf16"]:
                    optimizer = HybridParallelAMPOptimizer(
                        optimizer,
                        model,
                        use_pipeline=self.enable_pipeline_parallelism or self.ep_size > 1,
                        param_info=param_info,
                        precision=self.precision,
                        max_norm=self.max_norm,
                        **self.amp_config,
                    )
                else:
                    optimizer = HybridParallelNaiveOptimizer(
                        optimizer,
                        model,
                        use_pipeline=self.enable_pipeline_parallelism or self.ep_size > 1,
                        param_info=param_info,
                        max_norm=self.max_norm,
                        pp_process_group=self.pp_group,
                        tp_process_group=self.tp_group,
                    )
            else:
                is_zero = True
                if self.dp_size <= 1:
                    self.logger.warning(
                        "Use Zero Optimizer when data parallel size is 1 may introduce unnecessary overhead. "
                        "If you do not intend to use cpu_offload, please consider set zero_stage=0.",
                        ranks=[0],
                    )
                assert self.precision != "fp32", "Please set precision to 'fp16' or 'bf16' when using ZeRO."
                optimizer = MoeHybridParallelZeroOptimizer(
                    optimizer,
                    model,
                    use_pipeline=self.enable_pipeline_parallelism or self.ep_size > 1,
                    param_info=param_info,
                    grad_sync_plan=build_grad_sync_plan(
                        model.parameters(), self.mixed_dp_group, self.mixed_moe_dp_group
                    ),
                    dp_process_group=self.mixed_dp_group,
                    tp_process_group=self.tp_group,
                    pp_process_group=self.pp_group,
                    moe_dp_group=self.mixed_moe_dp_group,
                    verbose=True,
                    clip_grad_norm=self.max_norm,
                    **self.zero_config,
                    **self.amp_config,
                )
            # inject update_master_params
            model.update_master_params = MethodType(optimizer.update_master_params, model)

            # Setup optimizers that require global states
            optim = optimizer.optim
            if isinstance(optim, DistributedOptim):
                shard_to_param = optimizer.get_master_to_working_map() if is_zero else {}
                padding_map = optimizer.get_param_padding_map() if is_zero else defaultdict(int)
                optim.setup_distributed(self.tp_group, self.dp_group, shard_to_param, padding_map, is_zero)

        return model, optimizer, criterion, dataloader, lr_scheduler
