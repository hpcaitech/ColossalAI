import copy
import logging
import os
from collections import defaultdict
from pathlib import Path
from shutil import rmtree
from typing import Dict, Iterator, Optional, OrderedDict, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed import ProcessGroup
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler as LRScheduler
from torch.utils._pytree import tree_map

from colossalai.cluster import DistCoordinator
from colossalai.interface import ModelWrapper, OptimizerWrapper
from colossalai.interface.model import PeftUnwrapMixin
from colossalai.tensor.padded_tensor import (
    init_as_padded_tensor,
    is_padded_tensor,
    to_padded_tensor,
    to_unpadded_tensor,
)
from colossalai.utils import get_current_device, get_non_persistent_buffers_set
from colossalai.utils.safetensors import _flatten_optim_state_dict, load_flat

from .general_checkpoint_io import GeneralCheckpointIO
from .hf_weight_mapping import CheckpointNameMapping
from .index_file import CheckpointIndexFile
from .utils import (
    _MASTER_PARAM_STATE_KEY,
    StateDictSharder,
    _pin_tensor,
    async_save_state_dict_shards,
    create_pinned_state_dict,
    gather_distributed_param,
    gather_state_dict_fast,
    get_lora_state_dict,
    get_model_base_filenames,
    get_optimizer_base_filenames,
    is_safetensors_available,
    load_optim_or_model_shard,
    load_optimizer_state,
    load_param_groups,
    load_shard_state_dict,
    load_state_dict,
    load_state_dict_into_model,
    prepare_pinned_state_dict,
    restore_param_group,
    save_config_file,
    save_param_groups,
    save_state_dict,
    save_state_dict_shards,
    search_padding_dim,
    search_tp_partition_dim,
    sharded_optimizer_loading_epilogue,
)

try:
    from torch.nn.modules.module import _EXTRA_STATE_KEY_SUFFIX
except ImportError:
    _EXTRA_STATE_KEY_SUFFIX = "_extra_state"


def _optimizer_checkpoint_states(optimizer):
    # Include masters even before Adam creates its moments (e.g. a checkpoint before the first step).
    master_to_working = optimizer.get_master_to_working_map()
    for group in optimizer.optim.param_groups:
        for param in group["params"]:
            state = dict(optimizer.optim.state.get(param, {}))
            if master_to_working is not None and master_to_working[id(param)] is not param:
                state[_MASTER_PARAM_STATE_KEY] = param.detach()
            if state:
                yield param, state


@torch.no_grad()
def _restore_optimizer_master(param, state):
    """Restore a local FP32 master without passing private metadata to the optimizer."""
    master = state.pop(_MASTER_PARAM_STATE_KEY, None)
    if master is not None:
        if master.shape != param.shape:
            raise ValueError(f"Master checkpoint shape {master.shape} does not match parameter {param.shape}")
        param.copy_(master)


def _route_padded_parameter_aliases(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    """Route shared padded weights only through padding-aware module loaders."""
    from colossalai.shardformer.layer.parallel_module import PaddingParallelModule

    if isinstance(model, PeftUnwrapMixin):
        model = model.base_model
    modules = dict(model.named_modules(remove_duplicate=False))
    aliases = defaultdict(lambda: {"managed": [], "regular": []})
    for name, param in model.named_parameters(remove_duplicate=False):
        if not is_padded_tensor(param):
            continue
        module_name, _, _ = name.rpartition(".")
        module = modules[module_name]
        managed = isinstance(module, PaddingParallelModule)
        aliases[id(param)]["managed" if managed else "regular"].append(name)
        aliases[id(param)]["parameter"] = param
    routes = []
    for names in aliases.values():
        if not names["managed"] or not names["regular"]:
            continue
        present = [name for name in names["managed"] + names["regular"] if name in state_dict]
        if not present:
            continue
        parameter = names["parameter"]

        def logical_value(value):
            dim = parameter._padding_dim
            if value.shape[dim] == parameter._current_length:
                padding = value.narrow(
                    dim, parameter._origin_length, parameter._current_length - parameter._origin_length
                )
                if torch.count_nonzero(padding):
                    raise ValueError(f"Nonzero padding in checkpoint aliases: {present}")
                return value.narrow(dim, 0, parameter._origin_length)
            return value

        value = logical_value(state_dict[present[0]])
        for name in present[1:]:
            other = logical_value(state_dict[name])
            if value.shape != other.shape or not torch.equal(value, other):
                raise ValueError(f"Conflicting checkpoint values for shared padded aliases: {present}")
        routes.append((names, value))
    for names, value in routes:
        for name in names["managed"]:
            state_dict[name] = value
        for name in names["regular"]:
            state_dict.pop(name, None)


class HybridParallelCheckpointIO(GeneralCheckpointIO):
    """
    CheckpointIO for Hybrid Parallel Training.

    Args:
        dp_group (ProcessGroup): Process group along data parallel dimension.
        pp_group (ProcessGroup): Process group along pipeline parallel dimension.
        tp_group (ProcessGroup): Process group along tensor parallel dimension.
        zero_stage (int): The zero stage of plugin. Should be in [0, 1, 2].
        verbose (bool, optional): Whether to print logging massage when saving/loading has been successfully executed. Defaults to True.
    """

    def __init__(
        self,
        dp_group: ProcessGroup,
        pp_group: ProcessGroup,
        tp_group: ProcessGroup,
        sp_group: ProcessGroup,
        zero_stage: int,
        verbose: bool = True,
        replica_group: Optional[ProcessGroup] = None,
    ) -> None:
        super().__init__()
        self.global_dp_group = dp_group
        self.pp_group = pp_group
        self.tp_group = tp_group
        self.sp_group = sp_group
        self.dp_rank = dist.get_rank(self.global_dp_group)
        self.tp_rank = dist.get_rank(self.tp_group)
        self.pp_rank = dist.get_rank(self.pp_group)
        self.sp_rank = dist.get_rank(self.sp_group)
        # With hybrid sharded data parallelism every replica group holds a full copy of the model and the optimizer
        # state, so only the first replica writes and the others wait to load it back.
        self.replica_rank = 0 if replica_group is None else dist.get_rank(replica_group)
        self.global_dp_size = dist.get_world_size(dp_group)
        self.pp_size = dist.get_world_size(pp_group)
        self.tp_size = dist.get_world_size(tp_group)
        self.use_zero = zero_stage > 0
        self.verbose = verbose
        self.coordinator = DistCoordinator()
        # Async writers still reading the pinned buffers of a given model/optimizer. Those buffers
        # are reused by the next save of the same object, so it must join these writers first.
        self._staging_writers: Dict[object, list] = {}

    @staticmethod
    def _model_sharder(
        model: nn.Module,
        prefix: str = "",
        keep_vars: bool = False,
        size_per_shard: int = 1024,
        pinned_state_dicts: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Iterator[Tuple[OrderedDict, int]]:
        # An internel method that breaks state_dict of model into shards within limited size.

        state_dict_sharder = StateDictSharder(size_per_shard)

        # Save parameters.
        for name, param in model.named_parameters():
            if param is None:
                continue
            # Gather tensor pieces when using tensor parallel.
            param_ = gather_distributed_param(param, keep_vars=False)
            if is_padded_tensor(param_):
                param_ = to_unpadded_tensor(param_)
            if pinned_state_dicts is not None:
                if (prefix + name) not in pinned_state_dicts:
                    pinned_state_dicts[prefix + name] = _pin_tensor(param_)
                pinned_state_dicts[prefix + name].copy_(param_)
                param_ = pinned_state_dicts[prefix + name]
            block, block_size = state_dict_sharder.append_param(prefix + name, param_)
            if block is not None:
                yield block, block_size

        # Save buffers.
        non_persist_buffers_set = get_non_persistent_buffers_set(model)
        for name, buf in model.named_buffers():
            if buf is not None and name not in non_persist_buffers_set:
                buffer = buf if keep_vars else buf.detach()
                if pinned_state_dicts is not None:
                    if (prefix + name) not in pinned_state_dicts:
                        pinned_state_dicts[prefix + name] = _pin_tensor(buffer)
                    pinned_state_dicts[prefix + name].copy_(buffer)
                    buffer = pinned_state_dicts[prefix + name]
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
            if pinned_state_dicts is not None and isinstance(extra_state, torch.Tensor):
                if extra_state_key not in pinned_state_dicts:
                    pinned_state_dicts[extra_state_key] = _pin_tensor(extra_state)
                pinned_state_dicts[extra_state_key].copy_(extra_state)
                extra_state = pinned_state_dicts[extra_state_key]
            block, block_size = state_dict_sharder.append_param(extra_state_key, extra_state)
            if block is not None:
                yield block, block_size

        # Return the last block in sharder.
        yield state_dict_sharder.current_block, state_dict_sharder.current_block_size

    @staticmethod
    def _optimizer_sharder(
        optimizer: OptimizerWrapper,
        use_zero: bool,
        dp_group: ProcessGroup,
        tp_group: ProcessGroup,
        size_per_shard: int = 1024,
        pinned_state_dicts: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
    ):
        # An internel method that breaks state_dict of optimizer into shards within limited size.

        state_dict_sharder = StateDictSharder(size_per_shard)
        param_info = optimizer.param_info
        master_to_working_map = optimizer.get_master_to_working_map()

        for param, state in _optimizer_checkpoint_states(optimizer):
            if param is None:
                continue

            if master_to_working_map is not None:
                working_param = master_to_working_map[id(param)]
            else:
                working_param = param

            param_id = param_info["param2id"][id(working_param)]
            if pinned_state_dicts is not None:
                if param_id not in pinned_state_dicts:
                    pinned_state_dicts[param_id] = {}
            original_shape = param_info["param2shape"][id(working_param)]
            state_ = HybridParallelCheckpointIO.gather_from_sharded_optimizer_state(
                state,
                working_param,
                original_shape=original_shape,
                dp_group=dp_group,
                tp_group=tp_group,
                use_zero=use_zero,
                inplace=False,
                pinned_state_dicts=pinned_state_dicts[param_id] if pinned_state_dicts is not None else None,
            )

            block, block_size = state_dict_sharder.append_optim_state(param_id, state_)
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
            use_async (bool, optional): Whether to save the state_dicts of model asynchronously. Defaults to False.
        """

        assert isinstance(model, ModelWrapper), "Please boost the model before saving!"
        model._force_wait_all_gather()
        model = model.unwrap()

        if os.path.isfile(checkpoint):
            logging.error(f"Provided path ({checkpoint}) should be a directory, not a file")
            return

        Path(checkpoint).mkdir(parents=True, exist_ok=True)
        # Devices along the same dp_group share the same copies of model.
        # So only let the device with dp_rank == 0 save the model.
        if self.dp_rank != 0:
            return

        # Then collect the sharded parameters & buffers along tp_group.
        # Only devices with tp_rank == 0 are responsible for model saving.
        control_saving = self.tp_rank == 0 and self.sp_rank == 0 and self.replica_rank == 0
        staging_key = ("model", hash(model))
        if control_saving and use_async:
            self._join_pending_writers(self._staging_writers.pop(staging_key, ()))
            if hash(model) not in self.pinned_state_dicts:
                self.pinned_state_dicts[hash(model)] = {}
            pinned_state_dicts = self.pinned_state_dicts[hash(model)]
        else:
            pinned_state_dicts = None
        state_dict_shard = HybridParallelCheckpointIO._model_sharder(
            model, size_per_shard=size_per_shard, pinned_state_dicts=pinned_state_dicts
        )
        weights_name, save_index_file = get_model_base_filenames(prefix, use_safetensors)
        index_file = CheckpointIndexFile(checkpoint)

        if self.pp_size == 1:
            # When pipeline is not used, save the model shards as in general checkpointIO
            if use_async:
                total_size, writers = async_save_state_dict_shards(
                    sharded_state_dict=state_dict_shard,
                    checkpoint=checkpoint,
                    index_file=index_file,
                    base_filename=weights_name,
                    is_master=control_saving,
                    state_preprocess=False,
                )
                self.async_writers.extend(writers)
                if pinned_state_dicts is not None:
                    self._staging_writers[staging_key] = writers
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

        else:
            # When pipeline is used, each stage produces its own shard files and index files.
            # Index files belonging to each stage are saved under a temporary folder ./tmp_index_files/
            # After all the state_dicts have been saved, the master rank integrates all the index files into one final index file and deletes the tmp folder.
            final_index_file_path = copy.deepcopy(save_index_file)
            tmp_index_file_folder = os.path.join(checkpoint, "tmp_index_files")
            Path(tmp_index_file_folder).mkdir(parents=True, exist_ok=True)

            # Manage filenames of sharded weights and index file for each pipeline stage.
            weights_name = weights_name.replace(".bin", f"-stage-{self.pp_rank+1:05d}-shard.bin")
            weights_name = weights_name.replace(".safetensors", f"-stage-{self.pp_rank+1:05d}-shard.safetensors")
            save_index_file = save_index_file.replace(".json", f"-stage-{self.pp_rank+1:05d}.json")
            save_index_file = os.path.join("tmp_index_files", save_index_file)
            if use_async:
                total_size, writers = async_save_state_dict_shards(
                    sharded_state_dict=state_dict_shard,
                    checkpoint=checkpoint,
                    index_file=index_file,
                    base_filename=weights_name,
                    is_master=control_saving,
                    state_preprocess=False,
                )
                self.async_writers.extend(writers)
                if pinned_state_dicts is not None:
                    self._staging_writers[staging_key] = writers
            else:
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
                assert (
                    self.dp_rank == 0 and self.tp_rank == 0
                ), "The saving process should have both dp_rank and tp_rank as 0."
                index_file.append_meta_data("total_size", total_size)
                index_file.write_index_file(save_index_file)
            else:
                return

            dist.barrier(self.pp_group)

            # The global master rank integrates the index files and clean the folder.
            if self.pp_rank == 0:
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

    def load_sharded_model(
        self,
        model: ModelWrapper,
        checkpoint_index_file: Path,
        strict: bool = False,
        low_cpu_mem_mode: bool = True,
        num_threads: int = 1,
    ):
        """
        Load sharded model with the given path to index file of checkpoint folder.

        Args:
            model (nn.Module): The model to be loaded.
            checkpoint_index_file (str): Path to the index file of checkpointing folder.
            strict (bool, optional): Whether to raise an error when a weight held by this rank is not in the
                                     checkpoint. Defaults to False, which only logs a warning.
        """
        assert isinstance(model, ModelWrapper), "Please boost the model before loading!"
        model._force_wait_all_gather()
        model_before_wrapping = model  # backup for model before wrapping
        model = model.unwrap()

        # Check whether the checkpoint uses safetensors.
        use_safetensors = False
        if "safetensors" in checkpoint_index_file.name:
            use_safetensors = True

        if use_safetensors and not is_safetensors_available():
            raise ImportError("`safe_serialization` requires the `safetensors` library: `pip install safetensors`.")

        # Read checkpoint index file.
        ckpt_index_file = CheckpointIndexFile.from_file(checkpoint_index_file)
        ckpt_root_path = ckpt_index_file.root_path
        weight_map = ckpt_index_file.weight_map

        # Find out what each local tensor needs before the model is changed.
        name_mapping = CheckpointNameMapping(model, weight_map)
        self._check_missing_weights(name_mapping, ckpt_root_path, strict)

        # Keep a record of loaded files so that file will not be repeatedly loaded.
        loaded_file = set()

        def _load(name: str):
            if name not in weight_map:
                return
            filename = weight_map[name]

            # If this param/buffer has been loaded before, directly return.
            if filename in loaded_file:
                return

            file_path = os.path.join(ckpt_root_path, filename)
            state_dict = name_mapping.convert(load_shard_state_dict(Path(file_path), use_safetensors))
            if not low_cpu_mem_mode:
                state_dict = create_pinned_state_dict(state_dict, empty=False, num_threads=num_threads)

            # A file only holds a part of the model, so names can never match strictly at this level.
            load_state_dict_into_model(model, state_dict, missing_keys=[], strict=False, load_sub_module=True)
            loaded_file.add(filename)

        # Load parameters and persistent buffers.
        for name in weight_map:
            if name in name_mapping.required_keys:
                _load(name)

        # Load extra states.
        extra_state_key = _EXTRA_STATE_KEY_SUFFIX
        if (
            getattr(model.__class__, "get_extra_state", torch.nn.Module.get_extra_state)
            is not torch.nn.Module.get_extra_state
        ):
            _load(extra_state_key)

        # Update master params if mixed-precision training is enabled.
        model_before_wrapping.update_master_params()

        if self.verbose and self.coordinator.is_master():
            logging.info(f"The model has been successfully loaded from sharded checkpoint: {ckpt_root_path}.")

        if len(loaded_file) == 0:
            raise RuntimeError(
                "No weight is loaded into the model. Please check the checkpoint files and the model structure."
            )

    def _check_missing_weights(self, name_mapping: CheckpointNameMapping, checkpoint: str, strict: bool) -> None:
        """
        Report the local weights that the checkpoint does not contain.

        Only the local part of the model is checked: with pipeline parallelism a checkpoint always holds tensors that
        this rank does not need, so unexpected names are not an error.
        """
        if not name_mapping.missing_keys:
            return
        missing_keys = name_mapping.describe_missing_keys()
        if strict:
            raise RuntimeError(
                f"Error(s) in loading state_dict for {name_mapping.model_name}:\n\t"
                f"Missing key(s) in state_dict: {missing_keys}. The checkpoint is {checkpoint}. "
                f"Call load_model with strict=False to keep the current values of these weights. A model created "
                f"under LazyInitContext has no valid values to keep, so create it without the context instead."
            )
        # Every pipeline stage holds different weights, so one rank of each stage reports.
        if self.dp_rank == 0 and self.tp_rank == 0 and self.sp_rank == 0:
            logging.warning(
                f"These weights are not in checkpoint {checkpoint} and keep their current values: {missing_keys}"
            )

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

        # Devices along the same dp_group share the same copies of states when zero is not used.
        # In this case only let the device with dp_rank == 0 save the model.
        if not self.use_zero and self.dp_rank != 0:
            return

        # Then collect the sharded states along dp_group(if using zero)/tp_group.
        # Only devices with (dp_rank == 0 and tp_rank == 0) are responsible for states saving.
        control_saving = self.dp_rank == 0 and self.tp_rank == 0 and self.sp_rank == 0 and self.replica_rank == 0

        optimizer_staging_key = ("optimizer", id(optimizer))
        if use_async and control_saving:
            self._join_pending_writers(self._staging_writers.pop(optimizer_staging_key, ()))
            if id(optimizer) not in self.pinned_state_dicts:
                self.pinned_state_dicts[id(optimizer)] = {}
            pinned_state_dicts = self.pinned_state_dicts[id(optimizer)]
        else:
            pinned_state_dicts = None
        state_dict_shard = HybridParallelCheckpointIO._optimizer_sharder(
            optimizer,
            use_zero=self.use_zero,
            dp_group=self.global_dp_group,
            tp_group=self.tp_group,
            size_per_shard=size_per_shard,
            pinned_state_dicts=pinned_state_dicts,
        )
        states_name, save_index_file, param_group_file = get_optimizer_base_filenames(prefix, use_safetensors=use_async)
        index_file = CheckpointIndexFile(checkpoint)

        if self.pp_size == 1:
            # When pipeline is not used, save the optimizer shards as in general checkpointIO
            if use_async:
                total_size, writers = async_save_state_dict_shards(
                    sharded_state_dict=state_dict_shard,
                    checkpoint=checkpoint,
                    index_file=index_file,
                    base_filename=states_name,
                    is_master=control_saving,
                    use_pp_format=True,
                    state_preprocess=True,
                )
                self.async_writers.extend(writers)
                if pinned_state_dicts is not None:
                    self._staging_writers[optimizer_staging_key] = writers
            else:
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

        else:
            # When pipeline is used, each stage produces its own shard files and index files.
            # Index files belonging to each stage are saved under a temporary folder ./tmp_index_files/
            # After all the state_dicts have been saved, the master rank integrates all the index files into one final index file and deletes the tmp folder.

            final_index_file_path = copy.deepcopy(save_index_file)
            tmp_index_file_folder = os.path.join(checkpoint, "tmp_index_files")
            Path(tmp_index_file_folder).mkdir(parents=True, exist_ok=True)

            # Manage filenames of sharded weights and index file for each pipeline stage.
            if not use_async:
                states_name = states_name.replace(".bin", f"-stage-{self.pp_rank+1:05d}-shard.bin")
            else:
                states_name = states_name.replace(".safetensors", f"-stage-{self.pp_rank+1:05d}-shard.safetensors")
            save_index_file = save_index_file.replace(".json", f"-stage-{self.pp_rank+1:05d}.json")
            save_index_file = os.path.join("tmp_index_files", save_index_file)

            if use_async:
                total_size, writers = async_save_state_dict_shards(
                    sharded_state_dict=state_dict_shard,
                    checkpoint=checkpoint,
                    index_file=index_file,
                    base_filename=states_name,
                    is_master=control_saving,
                    use_pp_format=True,
                    state_preprocess=True,
                )
                self.async_writers.extend(writers)
                if pinned_state_dicts is not None:
                    self._staging_writers[optimizer_staging_key] = writers
            else:
                total_size = save_state_dict_shards(
                    sharded_state_dict=state_dict_shard,
                    checkpoint=checkpoint,
                    index_file=index_file,
                    base_filename=states_name,
                    is_master=control_saving,
                    use_pp_format=True,
                )

            if control_saving:
                assert (
                    self.dp_rank == 0 and self.tp_rank == 0
                ), "The saving process should have both dp_rank and tp_rank as 0."
                index_file.append_meta_data("total_size", total_size)
                index_file.write_index_file(save_index_file)
            else:
                return

            dist.barrier(self.pp_group)

            # The global master rank integrates the index files and clean the folder.
            if self.pp_rank == 0:
                final_index_file = CheckpointIndexFile(checkpoint)
                final_index_file.append_meta_data("total_size", 0)
                if use_async:
                    final_index_file.append_meta_data("optimizer_format", 2)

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
        optimizer.optim.__dict__.update({"param_groups": updated_groups})

        # Load saved states to optimizer.
        # Keep a record of loaded files so that file will not be repeatedly loaded.
        loaded_file = set()
        for pg in optimizer.optim.param_groups:
            for param in pg["params"]:
                if param is None:
                    continue
                param_id = _get_param_id_from_optimizer_param(param, master_to_working_map)
                if param_id not in weight_map:
                    continue
                filename = weight_map[param_id]

                # If this param's states has been loaded before, directly return.
                if filename in loaded_file:
                    continue

                file_path = os.path.join(ckpt_root_path, filename)
                state_dict = load_optim_or_model_shard(file_path, is_optim=True, use_safetensors=False)
                if not low_cpu_mem_mode:
                    state_dict = create_pinned_state_dict(state_dict, empty=False, num_threads=num_threads)
                self.load_states_into_optimizer(optimizer, state_dict, id_map)
                loaded_file.add(filename)

        sharded_optimizer_loading_epilogue(optimizer.optim)
        if self.verbose and self.coordinator.is_master():
            logging.info(f"The optimizer has been successfully loaded from sharded checkpoint: {ckpt_root_path}.")

    def load_states_into_optimizer(self, optimizer: Optimizer, state_dict: dict, id_map: dict):
        state_dict = {int(k): v for k, v in state_dict.items()}
        new_states = defaultdict(dict)
        master_to_working_map = optimizer.get_master_to_working_map()
        for k, state in state_dict.items():
            if k in id_map:
                param = id_map[k]
                device = param.device
                dtype = param.dtype
                if master_to_working_map is not None:
                    working_param = master_to_working_map[id(param)]
                else:
                    working_param = param
                original_shape = optimizer.param_info["param2shape"][id(working_param)]
                new_states[param] = self.shard_from_complete_optimizer_state(
                    state,
                    current_shape=working_param.shape,
                    original_shape=original_shape,
                    device=device,
                    dtype=dtype,
                    inplace=True,
                )
                _restore_optimizer_master(param, new_states[param])
                # Do not create an empty Adam state: Adam initializes moments only for missing state entries.
                if not new_states[param]:
                    del new_states[param]
        optimizer.optim.state.update(new_states)

    def save_unsharded_model(
        self, model: ModelWrapper, checkpoint: str, gather_dtensor: bool, use_safetensors: bool, use_async: bool = False
    ):
        """
        Save model state dict to a single file with given checkpointing path.

        Args:
            model (nn.Module): Model on local device to be saved.
            checkpoint (str): Checkpointing path which should be a file path. Can be absolute or relative path.
            gather_dtensor (bool, optional): Whether to gather dtensor, currently not used. Defaults to True.
            use_safetensors (bool, optional): Whether to use safe tensors. Defaults to False.
            use_async (bool, optional): Whether to save the state_dicts of model asynchronously. Defaults to False.
        """
        if self.coordinator.is_master():
            logging.warning("Please avoid using unsharded checkpointing methods when dealing with large models!")

        assert isinstance(model, ModelWrapper), "Please boost the model before saving!"
        model._force_wait_all_gather()
        model = model.unwrap()
        if self.dp_rank != 0 or self.sp_rank != 0 or self.replica_rank != 0:
            return

        # The logic of collecting parameter shards along tp degree
        # has been implemented by _save_to_state_dict method of ParallelModule in Shardformer.
        state_dict = model.state_dict()
        if self.pp_size == 1:
            # When pipeline is not used, let master rank directly save the collected state_dict.
            if self.tp_rank == 0 and self.sp_rank == 0 and self.replica_rank == 0:
                if use_async:
                    from colossalai.utils.safetensors import save

                    if hash(model) not in self.pinned_state_dicts:
                        self.pinned_state_dicts[hash(model)] = create_pinned_state_dict(state_dict)
                    for name, param in state_dict.items():
                        self.pinned_state_dicts[hash(model)][name].copy_(param)
                        state_dict[name] = self.pinned_state_dicts[hash(model)][name]
                    writer = save(path=checkpoint, state_dict=state_dict)
                    self.async_writers.append(writer)
                else:
                    save_state_dict(state_dict, checkpoint, use_safetensors)
        else:
            # When pipeline is used, first collect state_dict from every pipeline stage, then save the complete state_dict.
            state_dict_list = [None for _ in range(self.pp_size)]
            dist.barrier(self.pp_group)
            dist.all_gather_object(state_dict_list, state_dict, self.pp_group)
            # Only the master rank do the saving.
            if self.coordinator.is_master():
                complete_state_dict = dict()
                for _state_dict in state_dict_list:
                    complete_state_dict.update(_state_dict)
                if use_async:
                    from colossalai.utils.safetensors import save

                    if hash(model) not in self.pinned_state_dicts:
                        self.pinned_state_dicts[hash(model)] = create_pinned_state_dict(complete_state_dict)
                    for name, param in complete_state_dict.items():
                        self.pinned_state_dicts[hash(model)][name].copy_(param)
                        complete_state_dict[name] = self.pinned_state_dicts[hash(model)][name]
                    writer = save(path=checkpoint, state_dict=complete_state_dict)
                    self.async_writers.append(writer)
                else:
                    save_state_dict(complete_state_dict, checkpoint, use_safetensors)

    def load_unsharded_model(
        self,
        model: ModelWrapper,
        checkpoint: str,
        strict: bool = False,
        low_cpu_mem_mode: bool = True,
        num_threads: int = 1,
    ):
        """
        Load model from a single file with the given path of checkpoint.

        Args:
            model (nn.Module): The model to be loaded.
            checkpoint_index_file (str): Path to the checkpoint file.
            strict (bool, optional): Whether to raise an error when a weight held by this rank is not in the
                                     checkpoint. Defaults to False, which only logs a warning.
        """
        if self.coordinator.is_master():
            logging.warning("Please avoid using unsharded checkpointing methods when dealing with large models!")

        assert isinstance(model, ModelWrapper), "Please boost the model before loading!"
        model._force_wait_all_gather()
        model_before_wrapping = model
        model = model.unwrap()

        # Load from checkpoint. Since the logic of breaking parameter shards along tp degree
        # has been implemented by _load_from_state_dict method of ParallelModule in Shardformer,
        # model.load_state_dict can be directly called.
        state_dict = load_state_dict(checkpoint)
        name_mapping = CheckpointNameMapping(model, state_dict)
        self._check_missing_weights(name_mapping, checkpoint, strict)
        state_dict = name_mapping.convert(state_dict)
        _route_padded_parameter_aliases(model, state_dict)
        if not low_cpu_mem_mode:
            state_dict = create_pinned_state_dict(state_dict, empty=False, num_threads=num_threads)
        # Strictness has been checked above. With pipeline parallelism the names can never match exactly.
        model.load_state_dict(state_dict, strict=False)

        # Update master params if mixed-precision training is enabled.
        model_before_wrapping.update_master_params()

    def save_unsharded_optimizer(
        self, optimizer: OptimizerWrapper, checkpoint: str, gather_dtensor: bool, use_async: bool = False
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

        for param, state in _optimizer_checkpoint_states(optimizer):
            if param is None:
                continue

            # working param is needed for obtaining correct param_id
            master_to_working_map = optimizer.get_master_to_working_map()
            if master_to_working_map is not None:
                working_param = master_to_working_map[id(param)]
            else:
                working_param = param

            # gather complete state from tp shards & dp shards
            param_id = optimizer.param_info["param2id"][id(working_param)]
            original_shape = optimizer.param_info["param2shape"][id(working_param)]

            local_states[param_id] = HybridParallelCheckpointIO.gather_from_sharded_optimizer_state(
                state,
                working_param,
                original_shape=original_shape,
                dp_group=self.global_dp_group,
                tp_group=self.tp_group,
                use_zero=self.use_zero,
                inplace=False,
                device=get_current_device(),
            )

        if self.pp_size == 1:
            # When pipeline is not used, let master rank directly save the collected state_dict.
            param_groups = [
                {**group, "params": group_info["params"]}
                for group, group_info in zip(optimizer.param_groups, optimizer.param_info["param_groups"])
            ]
            state_dict = {"param_groups": param_groups, "state": local_states}
            if self.coordinator.is_master():
                if use_async:
                    from colossalai.utils.safetensors import save

                    flatten_state_dict, metadata = _flatten_optim_state_dict(state_dict)
                    buffers = prepare_pinned_state_dict(flatten_state_dict, self.pinned_state_dicts.get(id(optimizer)))
                    self.pinned_state_dicts[id(optimizer)] = buffers
                    for k, v in flatten_state_dict.items():
                        buffers[k].copy_(v)
                        flatten_state_dict[k] = buffers[k]
                    writer = save(path=checkpoint, state_dict=flatten_state_dict, metadata=metadata)
                    self.async_writers.append(writer)
                else:
                    save_state_dict(state_dict, checkpoint, use_safetensors=False)
        else:
            # When pipeline is used, first collect state_dict from every pipeline stage, then save the complete state_dict.
            states_list = [None for _ in range(self.pp_size)]
            dist.barrier(self.pp_group)
            dist.all_gather_object(states_list, local_states, self.pp_group)

            # Only the master rank do the saving.
            if self.coordinator.is_master():
                param_groups = [
                    {**group, "params": group_info["params"]}
                    for group, group_info in zip(optimizer.param_groups, optimizer.param_info["param_groups"])
                ]
                state_dict = {"param_groups": param_groups, "state": dict()}
                for _states in states_list:
                    state_dict["state"].update(_states)
                if use_async:
                    from colossalai.utils.safetensors import save

                    flatten_state_dict, metadata = _flatten_optim_state_dict(state_dict)
                    buffers = prepare_pinned_state_dict(flatten_state_dict, self.pinned_state_dicts.get(id(optimizer)))
                    self.pinned_state_dicts[id(optimizer)] = buffers
                    for k, v in flatten_state_dict.items():
                        buffers[k].copy_(v)
                        flatten_state_dict[k] = buffers[k]
                    writer = save(path=checkpoint, state_dict=flatten_state_dict, metadata=metadata)
                    self.async_writers.append(writer)
                else:
                    save_state_dict(state_dict, checkpoint, use_safetensors=False)

    def load_unsharded_optimizer(
        self, optimizer: OptimizerWrapper, checkpoint: str, low_cpu_mem_mode: bool = True, num_threads: int = 1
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
            if master_to_working_map is not None:
                working_param = master_to_working_map[id(param)]
            else:
                working_param = param
            return optimizer.param_info["param2id"][id(working_param)]

        if self.coordinator.is_master():
            logging.warning("Please avoid using unsharded checkpointing methods when dealing with large models!")

        assert isinstance(optimizer, OptimizerWrapper), "Please boost the optimizer before loading!"

        # Complete optimizer state_dict loaded from checkpoint, need to be processed later.
        if checkpoint.endswith(".safetensors"):
            state_dict = load_flat(checkpoint, expected_kind="full")
        else:
            state_dict = load_optimizer_state(checkpoint)
        if not low_cpu_mem_mode:
            state_dict = create_pinned_state_dict(state_dict, empty=False, num_threads=num_threads)

        # Load param_groups.
        updated_groups = []
        saved_groups = state_dict["param_groups"]
        for old_pg, saved_pg in zip(optimizer.optim.param_groups, saved_groups):
            # Only keep the parameters kept by current pipeline stage.
            updated_groups.append(restore_param_group(saved_pg, old_pg))
        optimizer.optim.__dict__.update({"param_groups": updated_groups})

        # Load saved states to optimizer. First discard those states not belonging to current pipeline stage.
        master_to_working_map = optimizer.get_master_to_working_map()
        id_map = {}
        for pg in optimizer.optim.param_groups:
            for param in pg["params"]:
                param_id = _get_param_id_from_optimizer_param(param, master_to_working_map)
                id_map[param_id] = param
        self.load_states_into_optimizer(optimizer, state_dict["state"], id_map)

        sharded_optimizer_loading_epilogue(optimizer.optim)

    def save_lr_scheduler(self, lr_scheduler: LRScheduler, checkpoint: str):
        """
        Save lr scheduler to checkpoint but only on master process.
        """
        if self.coordinator.is_master():
            super().save_lr_scheduler(lr_scheduler, checkpoint)

    @staticmethod
    def gather_from_sharded_optimizer_state(
        state: OrderedDict,
        param: torch.Tensor,
        original_shape: torch.Size,
        dp_group: ProcessGroup,
        tp_group: ProcessGroup,
        use_zero: bool,
        inplace: bool,
        device: torch.device = torch.device("cpu"),
        pinned_state_dicts: Optional[Dict[str, torch.Tensor]] = None,
    ) -> OrderedDict:
        """
        With given parameter and its optimizer states, gather the complete optimizer state for saving.

        Args:
            state (OrderedDict): Optimizer states of given parameter, might be distributed among tp/dp group if using TP/Zero.
            param (torch.Tensor): The given parameter. It should be working_param when using Zero.
            original_shape (torch.Size): The size of parameter before sharding.
            dp_group (ProcessGroup): The process group of data parallel.
            tp_group (ProcessGroup): The process group of tensor parallel.
            use_zero (bool): Whether Zero is used.
            inplace (bool): If set to True, will update the values of argument 'state' in place. Else will make a copy of state.
            device (torch.device): The destination device of loaded optimizer states. Defaults to torch.device('cpu').

        Returns:
            OrderedDict: The complete optimizer state of given parameter.
        """
        dp_size = dist.get_world_size(dp_group)
        tp_size = dist.get_world_size(tp_group)
        current_shape = param.shape
        if inplace:
            state_ = state
        else:
            # Shallow-copy container; tensor entries gathered below will be replaced
            # without redundant deep copies of the original local shards.
            state_ = OrderedDict(
                (k, v.clone() if isinstance(v, torch.Tensor) and k == "step" else v) for k, v in state.items()
            )

        partition_dim = search_tp_partition_dim(current_shape, original_shape, tp_size) if tp_size > 1 else None

        for k, v in state_.items():
            if v is None:
                continue
            if isinstance(v, torch.Tensor) and k != "step":
                freshly_gathered = False
                # First gather Zero shards into a single flat buffer via all_gather_into_tensor
                # to avoid allocating dp_size separate tensors plus an extra torch.stack copy.
                if use_zero and dp_size > 1:
                    v = v.to(get_current_device()).contiguous()
                    gathered = torch.empty((dp_size, v.numel()), dtype=v.dtype, device=v.device)
                    dist.all_gather_into_tensor(gathered.view(-1), v.view(-1), group=dp_group)
                    v = gathered.view(-1)[: param.numel()].reshape_as(param)
                    freshly_gathered = True

                # Then gather TP shards (single-buffer all_gather_into_tensor when partition_dim == 0).
                if partition_dim is not None:
                    v = v.contiguous()
                    if partition_dim == 0:
                        out_shape = list(v.shape)
                        out_shape[0] *= tp_size
                        gathered_tp = torch.empty(out_shape, dtype=v.dtype, device=v.device)
                        dist.all_gather_into_tensor(gathered_tp.view(-1), v.view(-1), group=tp_group)
                        v = gathered_tp
                    else:
                        gather_tensor = [torch.empty_like(v) for _ in range(tp_size)]
                        dist.all_gather(gather_tensor, v, group=tp_group)
                        v = torch.cat(gather_tensor, dim=partition_dim)
                    freshly_gathered = True

                padding_dim = search_padding_dim(v.shape, original_shape)
                if padding_dim is not None:
                    v = init_as_padded_tensor(v, v.shape[padding_dim], original_shape[padding_dim], padding_dim)
                    v = to_unpadded_tensor(v)

                if pinned_state_dicts is not None:
                    if k not in pinned_state_dicts:
                        pinned_state_dicts[k] = _pin_tensor(v)
                    pinned_state_dicts[k].copy_(v)
                    state_[k] = pinned_state_dicts[k]
                elif freshly_gathered:
                    state_[k] = v.detach() if v.device == device else v.detach().to(device)
                else:
                    state_[k] = v.detach().clone().to(device)

        return state_

    def shard_from_complete_optimizer_state(
        self,
        state: OrderedDict,
        current_shape: torch.Size,
        original_shape: torch.Size,
        device: torch.device,
        dtype: torch.dtype,
        inplace: bool,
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

        Returns:
            OrderedDict: The sharded optimizer state of the given parameter.
        """
        state_ = state if inplace else copy.deepcopy(state)
        partition_dim = (
            search_tp_partition_dim(current_shape, original_shape, self.tp_size) if self.tp_size > 1 else None
        )

        for k, v in state_.items():
            if isinstance(v, torch.Tensor) and k != "step":
                # Shard state along tensor parallel group.
                global_shape = current_shape
                if partition_dim is not None:
                    # pad embedding params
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
                if self.use_zero:
                    padding_size = (self.global_dp_size - v.numel() % self.global_dp_size) % self.global_dp_size
                    with torch.no_grad():
                        v = v.flatten()
                        if padding_size > 0:
                            v = torch.nn.functional.pad(v, [0, padding_size])
                        slice_size = v.numel() // self.global_dp_size
                        v = v.split(slice_size, dim=0)[self.dp_rank]

                state_[k] = v.detach().clone().to(device=device, dtype=dtype)

        return state_

    def save_lora_as_pretrained(self, model, checkpoint, use_safetensors, state_dict: Optional[dict] = None):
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
        if self.pp_size > 1:
            lora_state_dict = get_lora_state_dict(peft_model, state_dict)
            gathered_lora_state_dict = gather_state_dict_fast(lora_state_dict, self.pp_group, device="cpu")
            if self.pp_rank == 0:
                state_dict.update(gathered_lora_state_dict)
        state_dict = tree_map(lambda x: x.cpu() if torch.is_tensor(x) else x, state_dict)
        if self.coordinator.is_master():
            return peft_model.save_pretrained(
                checkpoint,
                safe_serialization=use_safetensors,
                state_dict=state_dict,
            )
