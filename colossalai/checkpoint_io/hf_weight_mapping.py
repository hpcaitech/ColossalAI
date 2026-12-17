"""Match the tensor names of a checkpoint with the names used by the in-memory model.

Transformers v5 changed the parameter layout of several models without changing the published checkpoints: the
experts of Mixtral / Qwen3-MoE / DeepSeek-V3 are fused into 3D parameters and the ViT layers were renamed.
``PreTrainedModel.from_pretrained`` converts the checkpoint on the fly, but a booster loads the files itself and
only sees names that do not match. This module applies the same conversion rules, one checkpoint shard at a time.
"""

import copy
from collections import defaultdict
from typing import Dict, Iterable, List, Set

import torch
import torch.nn as nn

from colossalai.interface.model import PeftUnwrapMixin
from colossalai.utils import get_non_persistent_buffers_set

__all__ = ["CheckpointNameMapping"]


def _is_adapter_name(name: str) -> bool:
    return any(part.startswith("lora_") or part in ("modules_to_save", "original_module") for part in name.split("."))


def _local_tensors(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Parameters and persistent buffers held by this rank, under the names a checkpoint uses for them."""
    if isinstance(model, PeftUnwrapMixin):
        base_model, origin_names = model.base_model, model.lora_param_to_origin_param
    else:
        base_model, origin_names = model, {}

    tensors = {}
    for name, param in base_model.named_parameters(remove_duplicate=False):
        if origin_names and _is_adapter_name(name):
            # Adapters are saved and loaded separately from the base model.
            continue
        tensors[origin_names.get(name, name)] = param
    non_persistent_buffers = get_non_persistent_buffers_set(base_model)
    for name, buffer in base_model.named_buffers():
        if buffer is not None and name not in non_persistent_buffers:
            tensors[name] = buffer
    return tensors


def _tied_names(model: nn.Module) -> Dict[str, Set[str]]:
    """Map every name to the names Transformers ties to it, including those held by other pipeline stages."""
    tied_keys = getattr(model, "all_tied_weights_keys", None)
    if not isinstance(tied_keys, dict):
        return {}
    by_source = defaultdict(set)
    for target, source in tied_keys.items():
        by_source[source].update((source, target))
    return {name: names - {name} for names in by_source.values() for name in names}


def _get_weight_transforms(model: nn.Module) -> list:
    """Conversion rules that ``from_pretrained`` would use for ``model``. Empty before Transformers v5."""
    try:
        from transformers import PreTrainedModel
        from transformers.conversion_mapping import get_model_conversion_mapping
    except ImportError:
        return []
    if not isinstance(model, PreTrainedModel):
        return []
    return get_model_conversion_mapping(model)


class _ConversionGroup:
    """The checkpoint tensors that one Transformers converter turns into one or several model tensors."""

    def __init__(self, converter, first_target: str) -> None:
        self.converter = converter
        self.first_target = first_target
        patterns = converter.target_patterns
        self.targets = [first_target.replace(patterns[0], pattern) for pattern in patterns]
        self.source_patterns: Dict[str, str] = {}
        self.tensors: Dict[str, torch.Tensor] = {}

    def add(self, key: str, tensor: torch.Tensor) -> bool:
        """Keep one source tensor. Returns True once all of them are available."""
        self.tensors[key] = tensor
        return len(self.tensors) == len(self.source_patterns)

    def convert(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        from transformers.core_model_loading import dot_natural_key

        converter = copy.deepcopy(self.converter)
        # The order matters: experts are stacked in the order in which they are added.
        for key in sorted(self.tensors, key=dot_natural_key):
            converter.add_tensor(self.first_target, key, self.source_patterns[key], self.tensors[key])
        self.tensors = {}
        converted = converter.convert(self.first_target, model=model, config=model.config)
        return {name: value[0] if isinstance(value, list) else value for name, value in converted.items()}


class CheckpointNameMapping:
    """Translate checkpoint tensors into the tensors that the local part of a model expects.

    A checkpoint that already uses the names of the model, such as one written by ``booster.save_model``, is passed
    through unchanged. The conversion rules of Transformers only apply when some local tensor has no counterpart.

    Args:
        model (nn.Module): The unwrapped model. With pipeline parallelism it only holds the layers of this stage.
        checkpoint_keys (Iterable[str]): Names of all the tensors in the checkpoint, over all of its files.

    Attributes:
        missing_keys (List[str]): Local parameters and persistent buffers that the checkpoint cannot provide.
        required_keys (Set[str]): Checkpoint tensors needed to fill the local part of the model.
    """

    def __init__(self, model: nn.Module, checkpoint_keys: Iterable[str]) -> None:
        self._model = model.base_model if isinstance(model, PeftUnwrapMixin) else model
        self.model_name = type(self._model).__name__
        self._local = _local_tensors(model)
        self._tied = _tied_names(self._model)
        self._same_tensor = defaultdict(set)
        for name, tensor in self._local.items():
            self._same_tensor[id(tensor)].add(name)

        checkpoint_keys = list(checkpoint_keys)
        self._renamed: Dict[str, str] = {}
        self._group_of: Dict[str, _ConversionGroup] = {}
        self._provided: Dict[str, Set[str]] = {key: {key} for key in checkpoint_keys}
        if self._unprovided():
            self._plan_conversion(checkpoint_keys)

        # Transformers stores only one name of a tied weight. The other one may live in another pipeline stage.
        self._copies: Dict[str, List[str]] = defaultdict(list)
        self.missing_keys: List[str] = []
        for name in self._unprovided():
            source = next((tied for tied in sorted(self._tied.get(name, ())) if tied in self._provided), None)
            if source is None:
                self.missing_keys.append(name)
            else:
                self._copies[source].append(name)

        self.required_keys: Set[str] = set()
        for name in list(self._local) + list(self._copies):
            self.required_keys.update(self._provided.get(name, ()))

    def _unprovided(self) -> List[str]:
        return [
            name
            for name, tensor in self._local.items()
            if not any(alias in self._provided for alias in self._same_tensor[id(tensor)])
        ]

    def _plan_conversion(self, checkpoint_keys: List[str]) -> None:
        transforms = _get_weight_transforms(self._model)
        if not transforms:
            return
        from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

        renamings = [transform for transform in transforms if isinstance(transform, WeightRenaming)]
        converters = [transform for transform in transforms if isinstance(transform, WeightConverter)]
        converter_of = {pattern: converter for converter in converters for pattern in converter.source_patterns}
        # The base model prefix is added or removed depending on which of the two names the model knows.
        known_names = dict.fromkeys(self._local, True)
        for name in self._local:
            known_names.update(dict.fromkeys(self._tied.get(name, ()), True))

        groups: Dict[str, _ConversionGroup] = {}
        self._provided = defaultdict(set)
        for key in checkpoint_keys:
            name, pattern = rename_source_key(key, renamings, converters, self._model.base_model_prefix, known_names)
            if name not in known_names and key in known_names:
                # Same rule as Transformers: a name the model knows is not an old name.
                name, pattern = key, None
            if pattern is None:
                self._renamed[key] = name
                self._provided[name].add(key)
                continue
            if name not in groups:
                groups[name] = _ConversionGroup(converter_of[pattern], name)
            group = self._group_of[key] = groups[name]
            group.source_patterns[key] = pattern
            for target in group.targets:
                self._provided[target].add(key)

    def convert(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Translate the content of one checkpoint file.

        The sources of one model tensor may be spread over several files. They are kept until the last one is seen,
        and the converted tensor is returned with the file that completes it.
        """
        if not (self._renamed or self._group_of or self._copies):
            return state_dict

        output = type(state_dict)()
        for key, tensor in state_dict.items():
            group = self._group_of.get(key)
            if group is None:
                output[self._renamed.get(key, key)] = tensor
            elif key in self.required_keys and group.add(key, tensor):
                output.update(group.convert(self._model))
        for source, names in self._copies.items():
            if source in output:
                output.update(dict.fromkeys(names, output[source]))
        metadata = getattr(state_dict, "_metadata", None)
        if metadata is not None:
            output._metadata = metadata
        return output

    def describe_missing_keys(self, limit: int = 20) -> str:
        names = ", ".join(f'"{name}"' for name in self.missing_keys[:limit])
        remaining = len(self.missing_keys) - limit
        return f"{names} and {remaining} more" if remaining > 0 else names
