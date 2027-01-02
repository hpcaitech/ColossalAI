import copy
import logging
import os
from pathlib import Path
from shutil import rmtree
from typing import Dict, Iterator, Optional, OrderedDict, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed import ProcessGroup
from torch.distributed.distributed_c10d import get_global_rank
from torch.utils._pytree import tree_map

from colossalai.checkpoint_io import CheckpointIndexFile
from colossalai.checkpoint_io.hybrid_parallel_checkpoint_io import (
    HybridParallelCheckpointIO,
    _optimizer_checkpoint_states,
    _restore_optimizer_master,
)
from colossalai.checkpoint_io.index_file import CheckpointIndexFile
from colossalai.checkpoint_io.utils import (
    StateDictSharder,
    async_save_state_dict_shards,
    gather_distributed_param,
    gather_state_dict_fast,
    get_lora_state_dict,
    get_model_base_filenames,
    get_optimizer_base_filenames,
    load_optim_or_model_shard,
    load_optimizer_state,
    load_param_groups,
    load_states_into_optimizer,
    restore_param_group,
    save_config_file,
    save_param_groups,
    save_state_dict,
    save_state_dict_shards,
    search_padding_dim,
    search_tp_partition_dim,
    sharded_optimizer_loading_epilogue,
)
from colossalai.interface import ModelWrapper, OptimizerWrapper
from colossalai.tensor.d_tensor import is_customized_distributed_tensor
from colossalai.tensor.moe_tensor.api import is_moe_tensor, is_moe_tensor_ep_fused
from colossalai.tensor.padded_tensor import init_as_padded_tensor, to_padded_tensor, to_unpadded_tensor
from colossalai.utils import get_current_device, get_non_persistent_buffers_set

try:
    from torch.nn.modules.module import _EXTRA_STATE_KEY_SUFFIX
except ImportError:
    _EXTRA_STATE_KEY_SUFFIX = "_extra_state"


class MoECheckpointIO(HybridParallelCheckpointIO):
    def __init__(
        self,
        global_dp_group: ProcessGroup,
        pp_group: ProcessGroup,
        tp_group: ProcessGroup,
        sp_group: ProcessGroup,
        ep_group: ProcessGroup,
        moe_dp_group: ProcessGroup,
        zero_stage: int,
        verbose: bool = True,
    ) -> None:
        super().__init__(global_dp_group, pp_group, tp_group, sp_group, zero_stage, verbose)
        self.global_dp_group = global_dp_group
        self.global_dp_rank = dist.get_rank(global_dp_group)
        self.global_dp_size = dist.get_world_size(global_dp_group)
        self.pp_group = pp_group
        self.tp_group = tp_group

        self.moe_dp_group = moe_dp_group
        self.moe_dp_size = dist.get_world_size(moe_dp_group)
        self.moe_dp_rank = dist.get_rank(moe_dp_group)
        self.ep_group = ep_group
        self.ep_size = dist.get_world_size(ep_group)
        self.ep_rank = dist.get_rank(ep_group)

    @staticmethod
    def _model_sharder(
        model: nn.Module,
        prefix: str = "",
        keep_vars: bool = False,
        size_per_shard: int = 1024,
        param_name_pattern: Optional[str] = None,
        pinned_state_dicts: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Iterator[Tuple[OrderedDict, int]]:
        # An internel method that breaks state_dict of model into shards within limited size.

        state_dict_sharder = StateDictSharder(size_per_shard)

        def maybe_pin_tensor(name: str, tensor: torch.Tensor) -> torch.Tensor:
            if pinned_state_dicts is None or not torch.is_tensor(tensor) or tensor.device.type != "cuda":
                return tensor
            full_name = prefix + name
            if full_name not in pinned_state_dicts:
                pinned_state_dicts[full_name] = torch.empty_like(tensor, device="cpu", pin_memory=True)
            pinned_state_dicts[full_name].copy_(tensor)
            return pinned_state_dicts[full_name]

        # Save parameters.
        for name, param in model.named_parameters():
            if param is None:
                continue
            if param_name_pattern is not None and param_name_pattern not in name:
                continue
            # Gather tensor pieces when using tensor parallel.
            param_ = gather_distributed_param(param, keep_vars=False)
            # Fused experts have the same name on every EP rank, while a sharded checkpoint has one
            # weight-map entry per name. Gather their EP-local slices to the EP root so every rank can
            # reload the same full tensor and let the model's load hook select its local slice.
            # Per-expert parameters already have distinct names on each EP rank and are not gathered.
            if is_moe_tensor_ep_fused(param):
                ep_group = param.ep_group
                ep_size = dist.get_world_size(ep_group)
                if ep_size > 1:
                    ep_rank = dist.get_rank(ep_group)
                    ep_root = get_global_rank(ep_group, 0)
                    gathered = [torch.empty_like(param_) for _ in range(ep_size)] if ep_rank == 0 else None
                    dist.gather(param_.contiguous(), gather_list=gathered, dst=ep_root, group=ep_group)
                    if ep_rank == 0:
                        param_ = torch.cat(gathered, dim=0)
            param_ = maybe_pin_tensor(name, param_)
            block, block_size = state_dict_sharder.append_param(prefix + name, param_)
            if block is not None:
                yield block, block_size

        # Save buffers.
        non_persistent_buffers = get_non_persistent_buffers_set(model)
        for name, buf in model.named_buffers():
            if buf is not None and name not in non_persistent_buffers:
                buffer = buf if keep_vars else buf.detach()
                buffer = maybe_pin_tensor(name, buffer)
                block, block_size = state_dict_sharder.append_param(prefix + name, buffer)
                if block is not None:
                    yield block, block_size

        # Save extra states.
        extra_state_key = prefix + _EXTRA_STATE_KEY_SUFFIX
        if (
            getattr(model.__class__, "get_extra_state", torch.nn.Module.get_extra_state)
            is not torch.nn.Module.get_extra_state
        ):
            extra_state = model.get_extra_state()
            extra_state = maybe_pin_tensor(_EXTRA_STATE_KEY_SUFFIX, extra_state)
            block, block_size = state_dict_sharder.append_param(extra_state_key, extra_state)
            if block is not None:
                yield block, block_size

        # Return the last block in sharder.
        yield state_dict_sharder.current_block, state_dict_sharder.current_block_size

    def save_sharded_model(
        self,
        model: ModelWrapper,
        checkpoint: str,
        gather_dtensor: bool = True,
        prefix: Optional[str] = None,
        size_per_shard: int = 1024,
        use_safetensors: bool = False,
        use_async: bool = False,
    ) -> None:
        """
        Save sharded model checkpoint under the given checkpointing path.
        The following files will be created under the path:
        - An index file (pytorch_model.bin.index.json) containing a map between model params/buffers and file names.
        - Multiple files that store state tensors of models.
          If pipeline parallelism is used, the filenames are in the form of "pytorch_model.<prefix>-stage-000XX-shard-000XX.bin".
          If pipeline parallelism is not used, "pytorch_model.<prefix>-000XX.bin"


        Args:
            model (nn.Module): Model on local device to be saved.
            checkpoint (str): Checkpointing path which should be a directory path.
            gather_dtensor (bool, optional): Whether to gather_dtensor, currently not used. Defaults to True.
            prefix (str, optional): Perfix of file to save. Defaults to None.
            size_per_shard (int, optional): Size per shard in MB. Defaults to 1024.
            use_safetensors (bool, optional): Whether to use safe tensors. Defaults to False.
        """

        assert isinstance(model, ModelWrapper), "Please boost the model before saving!"
        model = model.unwrap()

        if os.path.isfile(checkpoint):
            logging.error(f"Provided path ({checkpoint}) should be a directory, not a file")
            return

        Path(checkpoint).mkdir(parents=True, exist_ok=True)

        if self.moe_dp_rank != 0:
            dist.barrier()
            return

        # Fused experts are gathered across EP by `_model_sharder`, so only ep_rank 0 writes them.
        # Otherwise ep_rank 0 saves all the parameters and buffers, and other ep_ranks save their own experts.
        gathers_fused_experts = self.ep_size > 1 and any(is_moe_tensor_ep_fused(p) for p in model.parameters())

        # Then collect the sharded parameters & buffers along tp_group.
        # Only devices with tp_rank == 0 are responsible for model saving.
        weights_name, save_index_file = get_model_base_filenames(prefix, use_safetensors)
        index_file = CheckpointIndexFile(checkpoint)
        control_saving = self.tp_rank == 0 and self.sp_rank == 0 and (self.ep_rank == 0 or not gathers_fused_experts)
        pinned_state_dicts = None
        if self.pp_size == 1 and self.ep_size == 1 and use_async and control_saving:
            pinned_state_dicts = self.pinned_state_dicts.setdefault(hash(model), {})
        state_dict_shard = MoECheckpointIO._model_sharder(
            model, size_per_shard=size_per_shard, pinned_state_dicts=pinned_state_dicts
        )

        if self.pp_size == 1 and self.ep_size == 1:
            # When pipeline is not used, save the model shards as in general checkpointIO
            if use_async:
                total_size, writers = async_save_state_dict_shards(
                    sharded_state_dict=state_dict_shard,
                    checkpoint=checkpoint,
                    index_file=index_file,
                    base_filename=weights_name,
                    is_master=control_saving,
                )
                self.async_writers.extend(writers)
            else:
                total_size = save_state_dict_shards(
                    sharded_state_dict=state_dict_shard,
                    checkpoint=checkpoint,
                    index_file=index_file,
                    base_filename=weights_name,
                    is_master=control_saving,
                    use_safetensors=use_safetensors,
                )
            if control_saving:
                index_file.append_meta_data("total_size", total_size)
                index_file.write_index_file(save_index_file)
                save_config_file(model, checkpoint)
                if self.verbose and self.coordinator.is_master():
                    logging.info(
                        f"The model is split into checkpoint shards. "
                        f"You can find where each parameters has been saved in the "
                        f"index located at {save_index_file}."
                    )

            dist.barrier()
        else:
            # When pipeline or expert parallelism is used, each stage (and each EP rank that saves) produces
            # its own shard files and index files under a temporary folder ./tmp_index_files/.
            # After all the state_dicts have been saved, the master rank integrates all the index files into one final index file and deletes the tmp folder.

            final_index_file_path = copy.deepcopy(save_index_file)
            tmp_index_file_folder = os.path.join(checkpoint, "tmp_index_files")
            Path(tmp_index_file_folder).mkdir(parents=True, exist_ok=True)

            # Manage filenames of sharded weights and index file for each pipeline stage.
            weights_name = weights_name.replace(".bin", f"-stage-{self.pp_rank+1:05d}-{self.ep_rank+1:05d}-shard.bin")
            weights_name = weights_name.replace(
                ".safetensors", f"-stage-{self.pp_rank+1:05d}-{self.ep_rank+1:05d}-shard.safetensors"
            )
            save_index_file = save_index_file.replace(".json", f"-stage-{self.pp_rank+1:05d}-{self.ep_rank+1:05d}.json")
            save_index_file = os.path.join("tmp_index_files", save_index_file)

            total_size = save_state_dict_shards(
                sharded_state_dict=state_dict_shard,
                checkpoint=checkpoint,
                index_file=index_file,
                base_filename=weights_name,
                is_master=control_saving,
                use_safetensors=use_safetensors,
                use_pp_format=True,
            )
            if control_saving:
                index_file.append_meta_data("total_size", total_size)
                index_file.write_index_file(save_index_file)
            else:
                dist.barrier()
                return

            dist.barrier()

            # The global master rank integrates the index files and clean the folder.
            if self.coordinator.is_master():
                final_index_file = CheckpointIndexFile(checkpoint)
                final_index_file.append_meta_data("total_size", 0)

                for filename in os.listdir(tmp_index_file_folder):
                    stage_index_file = CheckpointIndexFile.from_file(os.path.join(tmp_index_file_folder, filename))
                    final_index_file.metadata["total_size"] += stage_index_file.metadata["total_size"]
                    for weight, weight_filename in stage_index_file.weight_map.items():
                        final_index_file.append_weight_map(weight, weight_filename)

                final_index_file.write_index_file(final_index_file_path)
                save_config_file(model, checkpoint)
                rmtree(tmp_index_file_folder)
                if self.verbose and self.coordinator.is_master():
                    logging.info(
                        f"The model is split into checkpoint shards. "
                        f"You can find where each parameters has been saved in the "
                        f"index located at {final_index_file_path}."
                    )

    @staticmethod
    def gather_from_sharded_optimizer_state(
        state: OrderedDict,
        param: torch.Tensor,
        original_shape: torch.Size,
        global_dp_group: ProcessGroup,
        tp_group: ProcessGroup,
        use_zero: bool,
        inplace: bool,
        is_moe_param: bool,
        moe_dp_group: ProcessGroup = None,
        device: torch.device = torch.device("cpu"),
    ) -> OrderedDict:
        """
        With given parameter and its optimizer states, gather the complete optimizer state for saving.

        Args:
            state (OrderedDict): Optimizer states of given parameter, might be distributed among tp/dp group if using TP/Zero.
            param (torch.Tensor): The given parameter. It should be working_param when using Zero.
            original_shape (torch.Size): The size of parameter before sharding.
            global_dp_group (ProcessGroup): The process group of data parallel.
            tp_group (ProcessGroup): The process group of tensor parallel.
            use_zero (bool): Whether Zero is used.
            inplace (bool): If set to True, will update the values of argument 'state' in place. Else will make a copy of state.
            device (torch.device): The destination device of loaded optimizer states. Defaults to torch.device('cpu').

        Returns:
            OrderedDict: The complete optimizer state of given parameter.
        """
        global_dp_size = dist.get_world_size(global_dp_group)
        tp_size = dist.get_world_size(tp_group)
        moe_dp_size = dist.get_world_size(moe_dp_group) if moe_dp_group is not None else 1
        current_shape = param.shape
        if inplace:
            state_ = state
        else:
            state_ = OrderedDict(
                (k, v.clone() if isinstance(v, torch.Tensor) and k == "step" else v) for k, v in state.items()
            )
        partition_dim = search_tp_partition_dim(current_shape, original_shape, tp_size) if tp_size > 1 else None
        for k, v in state_.items():
            if isinstance(v, torch.Tensor) and k != "step":
                v = v.to(param.device)
                # Only the root of the Zero group gets the complete state; the other ranks keep a flat shard.
                # Ranks in one TP / EP group share their Zero group position, so they skip the gathers below together.
                holds_full_state = True
                freshly_gathered = False

                # First gather Zero shards.
                if use_zero and is_moe_param and moe_dp_size > 1:
                    moe_dp_rank = dist.get_rank(moe_dp_group)
                    dst = get_global_rank(moe_dp_group, 0)
                    if moe_dp_rank == 0:
                        gather_tensor = [torch.empty_like(v) for _ in range(moe_dp_size)]
                        dist.gather(v, gather_tensor, group=moe_dp_group, dst=dst)
                        v = torch.stack(gather_tensor).view(-1)[: param.numel()].reshape_as(param)
                        freshly_gathered = True
                    else:
                        dist.gather(v, group=moe_dp_group, dst=dst)
                        holds_full_state = False

                elif use_zero and not is_moe_param and global_dp_size > 1:
                    dp_rank = dist.get_rank(global_dp_group)
                    dst = get_global_rank(global_dp_group, 0)
                    if dp_rank == 0:
                        gather_tensor = [torch.empty_like(v) for _ in range(global_dp_size)]
                        dist.gather(v, gather_tensor, group=global_dp_group, dst=dst)
                        v = torch.stack(gather_tensor).view(-1)[: param.numel()].reshape_as(param)
                        freshly_gathered = True
                    else:
                        dist.gather(v, group=global_dp_group, dst=dst)
                        holds_full_state = False

                if not holds_full_state:
                    # This rank does not save the state; a flat shard cannot be concatenated along a TP dimension.
                    state_[k] = v.detach() if v.device == device else v.detach().to(device)
                    continue

                if is_moe_tensor_ep_fused(param):
                    # Fused experts are sharded along dim 0 by EP (and possibly along other dims by TP),
                    # which `search_tp_partition_dim` cannot tell apart. Gather them like the model weights.
                    v = MoECheckpointIO._gather_fused_expert_state(v, param)
                    state_[k] = v.detach() if v.device == device else v.detach().to(device)
                    continue

                # Then gather TP shards.
                if partition_dim is not None:
                    # A size-one ZeRO group still keeps a flat master and flat moments.
                    if use_zero and v.numel() == param.numel():
                        v = v.reshape_as(param)
                    tp_rank = dist.get_rank(tp_group)
                    dst = get_global_rank(tp_group, 0)
                    if tp_rank == 0:
                        gather_tensor = [torch.empty_like(v) for _ in range(tp_size)]
                        dist.gather(v, gather_tensor, group=tp_group, dst=dst)
                        v = torch.cat(gather_tensor, dim=partition_dim)
                        freshly_gathered = True
                    else:
                        dist.gather(v, group=tp_group, dst=dst)

                padding_dim = search_padding_dim(v.shape, original_shape)
                if padding_dim is not None:
                    v = init_as_padded_tensor(v, v.shape[padding_dim], original_shape[padding_dim], padding_dim)
                    v = to_unpadded_tensor(v)

                if freshly_gathered:
                    state_[k] = v.detach() if v.device == device else v.detach().to(device)
                else:
                    state_[k] = v.detach().clone().to(device)

        return state_

    @staticmethod
    def _optimizer_sharder(
        optimizer: OptimizerWrapper,
        use_zero: bool,
        global_dp_group: ProcessGroup,
        tp_group: ProcessGroup,
        moe_dp_group: ProcessGroup,
        size_per_shard: int = 1024,
        only_moe_param: bool = False,
    ):
        # An internel method that breaks state_dict of optimizer into shards within limited size.

        state_dict_sharder = StateDictSharder(size_per_shard)
        param_info = optimizer.param_info
        master_to_working_map = optimizer.get_master_to_working_map()
        states = _optimizer_checkpoint_states(optimizer) if use_zero else optimizer.optim.state.items()
        for param, state in states:
            if param is None:
                continue

            if master_to_working_map is not None:
                working_param = master_to_working_map[id(param)]
            else:
                working_param = param
            param_id = param_info["param2id"][id(working_param)]
            original_shape = param_info["param2shape"][id(working_param)]
            state_ = MoECheckpointIO.gather_from_sharded_optimizer_state(
                state,
                working_param,
                original_shape=original_shape,
                global_dp_group=global_dp_group,
                moe_dp_group=moe_dp_group,
                tp_group=tp_group,
                use_zero=use_zero,
                inplace=False,
                is_moe_param=is_moe_tensor(working_param),  # TODO: Check correctness here
            )

            if only_moe_param and not is_moe_tensor(working_param):
                continue
            # Fused expert states were gathered to the EP root, which saves them.
            if is_moe_tensor_ep_fused(working_param) and dist.get_rank(working_param.ep_group) != 0:
                continue

            block, block_size = state_dict_sharder.append_optim_state(param_id, state_)
            if block is not None:
                yield block, block_size

        # Return the last block in sharder.
        yield state_dict_sharder.current_block, state_dict_sharder.current_block_size

    def save_sharded_optimizer(
        self,
        optimizer: OptimizerWrapper,
        checkpoint: str,
        gather_dtensor: bool = True,
        prefix: Optional[str] = None,
        size_per_shard: int = 1024,
        use_async: bool = False,
    ):
        """
        Save sharded optimizer checkpoint under the given checkpointing path.
        The following files will be created under the path:
        - An index file (pytorch_optim.bin.index.json) containing a map between optimizer states and file names
        - A group file (pytorch_optim_group.bin) recording information of param_groups
        - Multiple files that store state tensors of optimizers.
          If pipeline parallelism is used, the filenames are in the form of "pytorch_optim.<prefix>-stage-000XX-shard-000XX.bin".
          If pipeline parallelism is not used, "pytorch_optim.<prefix>-000XX.bin"

        Args:
            optimizer (OptimizerWrapper): Optimizer to save sharded state_dict
            checkpoint (str): Path to save optimizer state_dict
            gather_dtensor (bool): Whether to gather_dtensor, not used
            prefix (str): Perfix of file to save
            size_per_shard (int): Max file size of each file shard that store state tensors
        """
        assert isinstance(optimizer, OptimizerWrapper), "Please boost the optimizer before saving!"
        if os.path.isfile(checkpoint):
            logging.error(f"Provided path ({checkpoint}) should be a directory, not a file")
            return

        Path(checkpoint).mkdir(parents=True, exist_ok=True)

        # If optim states are not sharded, other ranks don't need to participate in gather.
        if not self.use_zero and self.moe_dp_rank != 0:
            dist.barrier()
            return

        # Then collect the sharded states along dp_group(if using zero)/tp_group.
        # Only devices with (dp_rank == 0 and tp_rank == 0) are responsible for states saving.
        state_dict_shard = MoECheckpointIO._optimizer_sharder(
            optimizer,
            use_zero=self.use_zero,
            global_dp_group=self.global_dp_group,
            tp_group=self.tp_group,
            moe_dp_group=self.moe_dp_group,
            size_per_shard=size_per_shard,
            only_moe_param=self.ep_rank != 0,
        )
        states_name, save_index_file, param_group_file = get_optimizer_base_filenames(prefix)
        index_file = CheckpointIndexFile(checkpoint)
        # e.g. dp_size = 4, moe_dp_size = 2, ep_size = 2 and use gather
        # rank 0 saves moe & non-moe params; rank 1 only saves moe params
        # rank 3 & 4 save nothing
        control_saving = self.tp_rank == 0 and self.moe_dp_rank == 0 and self.sp_rank == 0

        if self.pp_size == 1 and self.ep_size == 1:
            # When pipeline is not used, save the optimizer shards as in general checkpointIO
            total_size = save_state_dict_shards(
                sharded_state_dict=state_dict_shard,
                checkpoint=checkpoint,
                index_file=index_file,
                base_filename=states_name,
                is_master=control_saving,
            )

            if control_saving:
                # Store param groups.
                index_file.append_meta_data("param_groups", param_group_file)
                index_file.append_meta_data("param_groups_format", 2)
                group_file_path = os.path.join(checkpoint, param_group_file)
                param_groups = [
                    {**group, "params": group_info["params"]}
                    for group, group_info in zip(optimizer.param_groups, optimizer.param_info["param_groups"])
                ]
                save_param_groups({"param_groups": param_groups}, group_file_path)
                # Store index file.
                index_file.append_meta_data("total_size", total_size)
                index_file.write_index_file(save_index_file)
                if self.verbose and self.coordinator.is_master():
                    logging.info(
                        f"The optimizer is going to be split to checkpoint shards. "
                        f"You can find where each parameters has been saved in the "
                        f"index located at {save_index_file}."
                    )

            dist.barrier()
        else:
            # When pipeline is used, each stage produces its own shard files and index files.
            # Index files belonging to each stage are saved under a temporary folder ./tmp_index_files/
            # After all the state_dicts have been saved, the master rank integrates all the index files into one final index file and deletes the tmp folder.

            final_index_file_path = copy.deepcopy(save_index_file)
            tmp_index_file_folder = os.path.join(checkpoint, "tmp_index_files")
            Path(tmp_index_file_folder).mkdir(parents=True, exist_ok=True)

            # Manage filenames of sharded weights and index file for each pipeline stage.
            states_name = states_name.replace(".bin", f"-stage-{self.pp_rank+1:05d}-{self.ep_rank+1:05d}-shard.bin")
            save_index_file = save_index_file.replace(".json", f"-stage-{self.pp_rank+1:05d}-{self.ep_rank+1:05d}.json")
            save_index_file = os.path.join("tmp_index_files", save_index_file)

            total_size = save_state_dict_shards(
                sharded_state_dict=state_dict_shard,
                checkpoint=checkpoint,
                index_file=index_file,
                base_filename=states_name,
                is_master=control_saving,
                use_pp_format=True,
            )

            if control_saving:
                index_file.append_meta_data("total_size", total_size)
                index_file.write_index_file(save_index_file)
            else:
                dist.barrier()
                return

            dist.barrier()

            # The global master rank integrates the index files and clean the folder.
            if self.coordinator.is_master():
                final_index_file = CheckpointIndexFile(checkpoint)
                final_index_file.append_meta_data("total_size", 0)

                for filename in os.listdir(tmp_index_file_folder):
                    stage_index_file = CheckpointIndexFile.from_file(
                        os.path.join(tmp_index_file_folder, filename), is_optimizer=True
                    )
                    final_index_file.metadata["total_size"] += stage_index_file.metadata["total_size"]
                    for param_id, state_filename in stage_index_file.weight_map.items():
                        final_index_file.append_weight_map(param_id, state_filename)

                # Store param groups.
                final_index_file.append_meta_data("param_groups", param_group_file)
                final_index_file.append_meta_data("param_groups_format", 2)
                group_file_path = os.path.join(checkpoint, param_group_file)
                param_groups = [
                    {**group, "params": group_info["params"]}
                    for group, group_info in zip(optimizer.param_groups, optimizer.param_info["param_groups"])
                ]
                save_param_groups({"param_groups": param_groups}, group_file_path)

                final_index_file.write_index_file(final_index_file_path)
                rmtree(tmp_index_file_folder)

                if self.verbose and self.coordinator.is_master():
                    logging.info(
                        f"The model is split into checkpoint shards. "
                        f"You can find where each parameters has been saved in the "
                        f"index located at {final_index_file_path}."
                    )

    def load_sharded_optimizer(
        self,
        optimizer: OptimizerWrapper,
        checkpoint_index_file: str,
        prefix: str = "",
        low_cpu_mem_mode: bool = True,
        num_threads: int = 1,
    ):
        """
        Load sharded optimizer with the given path to index file of checkpoint folder.

        Args:
            optimizer (OptimizerWrapper): The optimizer to be loaded.
            checkpoint_index_file (str): Path to the index file of checkpointing folder.
            prefix (str): Not used.
        """
        assert isinstance(optimizer, OptimizerWrapper), "Please boost the optimizer before loading!"

        def _get_param_id_from_optimizer_param(
            param: torch.Tensor, master_to_working_map: Optional[Dict[int, torch.Tensor]] = None
        ):
            if master_to_working_map is not None:
                working_param = master_to_working_map[id(param)]
            else:
                working_param = param
            return optimizer.param_info["param2id"][id(working_param)]

        # id_map is a mapping from param ids kept by current pipeline, to their corresponding parameter objects.
        # When Zero is used, the mapped parameter objects should be fp32 master parameters.
        # IDs should be obtained through saved param2id mapping earlier saved in optimizer.param_info.
        id_map = {}
        master_to_working_map = optimizer.get_master_to_working_map()
        for pg in optimizer.optim.param_groups:
            for param in pg["params"]:
                param_id = _get_param_id_from_optimizer_param(param, master_to_working_map)
                id_map[param_id] = param

        # Read checkpoint index file.
        ckpt_index_file = CheckpointIndexFile.from_file(checkpoint_index_file, is_optimizer=True)
        ckpt_root_path = ckpt_index_file.root_path
        weight_map = ckpt_index_file.weight_map
        weight_map = {int(k): v for k, v in weight_map.items()}  # convert saved id from str to int

        # Load param_groups
        param_group_path = ckpt_index_file.get_param_group_filename()
        if param_group_path is None:
            raise RuntimeError(
                f"Invalid index file path {checkpoint_index_file} for an optimizer. \
                               Lacking param group file under current directory."
            )
        saved_groups = load_param_groups(param_group_path)

        updated_groups = []
        for old_pg, saved_pg in zip(optimizer.optim.param_groups, saved_groups):
            # The parameters in the same group shouldn't change.
            updated_groups.append(restore_param_group(saved_pg, old_pg))
        # ep param groups
        if len(optimizer.optim.param_groups) == len(saved_groups) + 1:
            updated_groups.append(restore_param_group(saved_pg, optimizer.optim.param_groups[-1]))
        optimizer.optim.__dict__.update({"param_groups": updated_groups})

        # Read each shard once, selecting only the IDs assigned to it by the index.
        local_shards = {}
        for param_id, param in id_map.items():
            if param_id in weight_map:
                local_shards.setdefault(weight_map[param_id], {})[param_id] = param
        for filename, shard_params in local_shards.items():
            file_path = os.path.join(ckpt_root_path, filename)
            state_dict = load_optim_or_model_shard(file_path, is_optim=True, use_safetensors=False)
            missing = shard_params.keys() - {int(k) for k in state_dict}
            if missing:
                raise ValueError(f"Optimizer shard {filename} is missing indexed parameter IDs {sorted(missing)}")
            load_states_into_optimizer(optimizer.optim, state_dict, shard_params, strict=True)

        # A parameter absent from an older checkpoint has no optimizer state at that step.
        for param_id, param in id_map.items():
            if param_id not in weight_map:
                optimizer.optim.state.pop(param, None)
                continue
            state = optimizer.optim.state[param]
            device = param.device
            if master_to_working_map is not None:
                working_param = master_to_working_map[id(param)]
            else:
                working_param = param
            original_shape = optimizer.param_info["param2shape"][id(working_param)]
            sharded_state = self.shard_from_complete_optimizer_state(
                state,
                current_shape=working_param.shape,
                original_shape=original_shape,
                device=device,
                inplace=True,
                is_moe_param=is_moe_tensor(working_param),
                working_param=working_param,
                master_param=param,
            )
            _restore_optimizer_master(param, sharded_state)
            if sharded_state:
                optimizer.optim.state[param] = sharded_state
            else:
                # A saved master can precede Adam's first update.
                optimizer.optim.state.pop(param, None)

        sharded_optimizer_loading_epilogue(optimizer.optim)
        if self.verbose and self.coordinator.is_master():
            logging.info(f"The optimizer has been successfully loaded from sharded checkpoint: {ckpt_root_path}.")

    @staticmethod
    def _gather_fused_expert_state(state: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
        """
        Gather the optimizer state of a fused expert parameter into the full ``[num_experts, ...]`` layout
        on the EP root. ``state`` holds this rank's complete (Zero-gathered) state, possibly flattened.
        """
        state = state.reshape(-1)[: param.numel()].reshape(param.shape)
        # Expert TP slices use the same gather function as the model checkpoint.
        if is_customized_distributed_tensor(param):
            state = param.gather_fn(state)
        ep_group = param.ep_group
        ep_size = dist.get_world_size(ep_group)
        if ep_size > 1:
            ep_rank = dist.get_rank(ep_group)
            gathered = [torch.empty_like(state) for _ in range(ep_size)] if ep_rank == 0 else None
            dist.gather(state.contiguous(), gather_list=gathered, dst=get_global_rank(ep_group, 0), group=ep_group)
            if ep_rank == 0:
                state = torch.cat(gathered, dim=0)
        return state

    def _shard_fused_expert_state(
        self, state: torch.Tensor, param: torch.Tensor, master_param: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """
        Slice this rank's part out of the full ``[num_experts, ...]`` optimizer state of a fused expert parameter.
        """
        if is_customized_distributed_tensor(param):
            # Selects this rank's EP experts and TP columns, as when loading the model weights.
            state = param.shard_fn(state)
        else:
            num_local_experts = param.shape[0]
            start = dist.get_rank(param.ep_group) * num_local_experts
            state = state[start : start + num_local_experts]

        if self.use_zero and self.moe_dp_size > 1:
            # LowLevelZeRO pads each param by the size of the group it is sharded over
            padding_size = (self.moe_dp_size - state.numel() % self.moe_dp_size) % self.moe_dp_size
            state = state.flatten()
            if padding_size > 0:
                state = torch.nn.functional.pad(state, [0, padding_size])
            state = state.split(state.numel() // self.moe_dp_size, dim=0)[self.moe_dp_rank]
        elif master_param is not None and state.numel() == master_param.numel():
            # Zero keeps flattened master parameters.
            state = state.reshape(master_param.shape)
        return state

    def shard_from_complete_optimizer_state(
        self,
        state: OrderedDict,
        current_shape: torch.Size,
        original_shape: torch.Size,
        device: torch.device,
        inplace: bool,
        is_moe_param: bool,
        working_param: Optional[torch.Tensor] = None,
        master_param: Optional[torch.Tensor] = None,
    ) -> OrderedDict:
        """
        With complete optimizer states of a specific parameter loaded from checkpoint,
        slice out the sharded optimizer states kept by current device.

        Args:
            state (OrderedDict): Complete optimizer states of a given parameter, loaded from checkpoint.
            current_shape (torch.Size): The size of parameter after sharding.
            original_shape (torch.Size): The size of parameter before sharding.
            device (torch.device): The destination device of loaded optimizer states.
            inplace (bool): If set to True, will update the values of argument 'state' in place. Else will make a copy of state.
            working_param (torch.Tensor, optional): The model parameter; needed to shard fused expert states.
            master_param (torch.Tensor, optional): The parameter the optimizer keeps states for (the fp32 master
                parameter when using Zero); fused expert states are reshaped to it.

        Returns:
            OrderedDict: The sharded optimizer state of the given parameter.
        """
        state_ = state if inplace else copy.deepcopy(state)
        partition_dim = (
            search_tp_partition_dim(current_shape, original_shape, self.tp_size) if self.tp_size > 1 else None
        )
        for k, v in state_.items():
            if isinstance(v, torch.Tensor) and k != "step":
                if working_param is not None and is_moe_tensor_ep_fused(working_param):
                    v = self._shard_fused_expert_state(v, working_param, master_param)
                    state_[k] = v.detach().clone().to(device)
                    continue

                # Shard state along tensor parallel group (accounting for padded-vocab TP params).
                global_shape = current_shape
                if partition_dim is not None:
                    global_shape = (
                        *current_shape[:partition_dim],
                        current_shape[partition_dim] * self.tp_size,
                        *current_shape[partition_dim + 1 :],
                    )

                padding_dim = search_padding_dim(global_shape, original_shape)
                if padding_dim is not None and v.shape[padding_dim] != global_shape[padding_dim]:
                    v = to_padded_tensor(v.detach().clone(), global_shape[padding_dim], padding_dim)

                if partition_dim is not None:
                    slice_size = current_shape[partition_dim]
                    v = v.split(slice_size, dim=partition_dim)[self.tp_rank]

                # Shard state along data parallel group when using Zero.
                if self.use_zero and not is_moe_param and self.global_dp_size > 1:
                    padding_size = (self.global_dp_size - v.numel() % self.global_dp_size) % self.global_dp_size
                    with torch.no_grad():
                        v = v.flatten()
                        if padding_size > 0:
                            v = torch.nn.functional.pad(v, [0, padding_size])
                        slice_size = v.numel() // self.global_dp_size
                        v = v.split(slice_size, dim=0)[self.global_dp_rank]

                elif self.use_zero and is_moe_param and self.moe_dp_size > 1:
                    # LowLevelZeRO pads each param by the size of the group it is sharded over
                    padding_size = (self.moe_dp_size - v.numel() % self.moe_dp_size) % self.moe_dp_size
                    with torch.no_grad():
                        v = v.flatten()
                        if padding_size > 0:
                            v = torch.nn.functional.pad(v, [0, padding_size])
                        slice_size = v.numel() // self.moe_dp_size
                        v = v.split(slice_size, dim=0)[self.moe_dp_rank]
                elif self.use_zero and master_param is not None and v.numel() == master_param.numel():
                    # Checkpoints from larger replica groups can contain a full model-shaped tensor.
                    v = v.reshape_as(master_param)

                state_[k] = v.detach().clone().to(device)

        return state_

    """Migration from MoEHybridParallelCheckpointIO. These functions mostly deals with unsharded saving,
    and can be savely deleted since large MoE models are often saved in shards.
    """

    # Copied from colossalai.moe
    def pre_save_model(self, model: nn.Module) -> dict:
        state_dict = model.state_dict()
        for name, param in model.named_parameters():
            if ".experts." in name and is_moe_tensor(param):
                ep_group = param.ep_group
                ep_rank = dist.get_rank(ep_group)
                ep_size = dist.get_world_size(ep_group)
                # TODO: check correctness here
                # dp_rank = get_dp_rank(param)
                dp_rank = dist.get_rank(self.global_dp_group)
                if dp_rank == 0:
                    param = param.detach().to(get_current_device())
                    if ep_rank == 0:
                        all_param = [torch.zeros_like(param) for _ in range(ep_size)]
                    else:
                        all_param = None
                    # gather param from every ep rank
                    # dist.all_gather(all_param, param, group=ep_group)
                    dist.gather(param, all_param, dst=dist.get_global_rank(ep_group, 0), group=ep_group)
                    if ep_rank == 0:
                        all_param = torch.cat(all_param, dim=0)
                        state_dict[name] = all_param.cpu()

        if self.pp_size > 1:
            if self.dp_rank == 0:
                if self.pp_rank == 0:
                    out = [None for _ in range(self.pp_size)]
                else:
                    out = None
                dist.gather_object(state_dict, out, dst=dist.get_global_rank(self.pp_group, 0), group=self.pp_group)
                if self.pp_rank == 0:
                    new_state_dict = {}
                    for o in out:
                        new_state_dict.update(o)
                    state_dict = new_state_dict
        dist.barrier()
        return state_dict

    def save_unsharded_model(
        self,
        model: nn.Module,
        checkpoint: str,
        gather_dtensor: bool,
        use_safetensors: bool,
        use_async: bool = False,
    ):
        state_dict = self.pre_save_model(model)
        if dist.get_rank() == 0:
            if use_async:
                super().save_unsharded_model(
                    model=model,
                    checkpoint=checkpoint,
                    gather_dtensor=gather_dtensor,
                    use_safetensors=use_safetensors,
                    use_async=use_async,
                )
            else:
                torch.save(state_dict, checkpoint)
        dist.barrier()

    # Copied from colossalai.moe
    def save_unsharded_optimizer(
        self,
        optimizer: OptimizerWrapper,
        checkpoint: str,
        gather_dtensor: bool,
        use_async: bool = False,
    ):
        """
        Save optimizer state dict to a file with given path.

        Args:
            optimizer (OptimizerWrapper): Optimizer to save sharded state_dict.
            checkpoint (str): Path to save optimizer state_dict.
            gather_dtensor (bool): Whether to gather_dtensor, not used.
        """
        if self.coordinator.is_master():
            logging.warning("Please avoid using unsharded checkpointing methods when dealing with large models!")

        assert isinstance(optimizer, OptimizerWrapper), "Please boost the optimizer before saving!"

        # optimizer states of parameters kept by local device('s pipeline stage)
        local_states = dict()

        for param, state in optimizer.optim.state.items():
            if param is None:
                continue

            # working param is needed for obtaining correct param_id
            master_to_working_map = optimizer.get_master_to_working_map()
            if master_to_working_map is not None and id(param) in master_to_working_map:
                working_param = master_to_working_map[id(param)]
            else:
                working_param = param

            # gather complete state from tp shards & dp shards
            param_id = optimizer.param_info["param2id"][id(working_param)]
            local_states[param_id] = self.gather_from_sharded_optimizer_state(
                state,
                working_param,
                original_shape=optimizer.param_info["param2shape"][id(working_param)],
                global_dp_group=self.global_dp_group,
                tp_group=self.tp_group,
                moe_dp_group=self.moe_dp_group,
                use_zero=self.use_zero,
                is_moe_param=is_moe_tensor(working_param),
                inplace=False,
            )

        # Serialize stable global parameter IDs, not the live Parameter tensors.
        param_groups = copy.deepcopy(optimizer.optim.state_dict()["param_groups"])
        for group, saved_group in zip(param_groups, optimizer.param_info["param_groups"]):
            group["params"] = saved_group["params"]

        if self.pp_size == 1:
            # When pipeline is not used, let master rank directly save the collected state_dict.
            state_dict = {"param_groups": param_groups, "state": local_states}
            if self.coordinator.is_master():
                save_state_dict(state_dict, checkpoint, use_safetensors=False)
        else:
            # When pipeline is used, first collect state_dict from every pipeline stage, then save the complete state_dict.
            states_list = [None for _ in range(self.pp_size)]
            dist.barrier(self.pp_group)
            # dist.all_gather_object(states_list, local_states, self.pp_group)
            dist.gather_object(local_states, states_list, self.pp_group)

            # Only the master rank do the saving.
            if self.coordinator.is_master():
                state_dict = {"param_groups": param_groups, "state": dict()}
                for _states in states_list:
                    state_dict["state"].update(_states)
                save_state_dict(state_dict, checkpoint, use_safetensors=False)
        dist.barrier()

    # Copied from colossalai.moe
    def load_unsharded_optimizer(
        self,
        optimizer: OptimizerWrapper,
        checkpoint: str,
        strict: bool = False,
        low_cpu_mem_mode: bool = True,
        num_threads: int = 1,
    ):
        """
        Load optimizer from a file with given path.

        Args:
            optimizer (OptimizerWrapper): The optimizer to be loaded.
            checkpoint_index_file (str): Path to the checkpoint file.
        """

        def _get_param_id_from_optimizer_param(
            param: torch.Tensor, master_to_working_map: Optional[Dict[int, torch.Tensor]] = None
        ):
            if master_to_working_map is not None and id(param) in master_to_working_map:
                working_param = master_to_working_map[id(param)]
            else:
                working_param = param
            if id(working_param) in optimizer.param_info["param2id"]:
                return optimizer.param_info["param2id"][id(working_param)]
            else:
                return None

        if self.coordinator.is_master():
            logging.warning("Please avoid using unsharded checkpointing methods when dealing with large models!")

        assert isinstance(optimizer, OptimizerWrapper), "Please boost the optimizer before loading!"

        # Complete optimizer state_dict loaded from checkpoint, need to be processed later.
        state_dict = load_optimizer_state(checkpoint)

        # Load param_groups.
        updated_groups = []
        saved_groups = state_dict["param_groups"]
        for old_pg, saved_pg in zip(optimizer.optim.param_groups, saved_groups):
            # Only keep the parameters kept by current pipeline stage.
            updated_groups.append(restore_param_group(saved_pg, old_pg))

        # ep extra group
        # if MOE_MANAGER.parallel == "EP":
        if self.ep_size > 1:
            # Only keep the parameters kept by current pipeline stage.
            new_pg = restore_param_group(saved_pg, optimizer.optim.param_groups[-1])
            for param in new_pg["params"]:
                param.data = param.data.to(torch.float32)
            updated_groups.append(new_pg)
        optimizer.optim.__dict__.update({"param_groups": updated_groups})

        # Load saved states to optimizer. First discard those states not belonging to current pipeline stage.
        master_to_working_map = optimizer.get_master_to_working_map()
        id_map = {}
        for pg in optimizer.optim.param_groups:
            for param in pg["params"]:
                param_id = _get_param_id_from_optimizer_param(param, master_to_working_map)
                if param_id is not None:
                    id_map[param_id] = param
        load_states_into_optimizer(optimizer.optim, state_dict["state"], id_map, strict=True)

        # Then shard the loaded optimizer states if using tp/zero.
        for param, state in optimizer.optim.state.items():
            if param is None:
                continue
            device = param.device
            if master_to_working_map is not None and id(param) in master_to_working_map:
                working_param = master_to_working_map[id(param)]
            else:
                working_param = param
            original_shape = optimizer.param_info["param2shape"][id(working_param)]
            sharded_state = self.pre_load_optim(
                state,
                param,
                current_shape=working_param.shape,
                original_shape=original_shape,
                device=device,
                inplace=True,
            )
            optimizer.optim.state[param] = sharded_state
        sharded_optimizer_loading_epilogue(optimizer.optim)
        dist.barrier()

    def save_lora_as_pretrained(self, model, checkpoint, use_safetensors, state_dict=None):
        if os.path.isfile(checkpoint):
            logging.error(f"Provided path ({checkpoint}) should be a directory, not a file")
            return
        from peft import PeftModel

        assert isinstance(model, ModelWrapper), "Please boost the model before saving!"
        model._force_wait_all_gather()
        peft_model = model.unwrap(unwrap_peft=False)
        assert isinstance(
            peft_model, PeftModel
        ), "The model doesn't have lora adapters, please enable lora before saving."
        if state_dict is None:
            state_dict = tree_map(lambda x: x.data if torch.is_tensor(x) else x, peft_model.state_dict())
        if self.ep_size > 1:
            lora_state_dict = get_lora_state_dict(peft_model, state_dict)
            moe_params = set(n for n, p in peft_model.named_parameters() if is_moe_tensor(p))
            expert_state_dict = {n: p for n, p in lora_state_dict.items() if n in moe_params}
            gathered_expert_state_dict = gather_state_dict_fast(expert_state_dict, self.ep_group)
            if self.ep_rank == 0:
                state_dict.update(gathered_expert_state_dict)
        return super().save_lora_as_pretrained(model, checkpoint, use_safetensors, state_dict)
