"""Channel-parallel layout of fused SwiGLU expert weights (EP=1)."""

from functools import partial

import torch
import torch.distributed as dist


def split_expert_weight(tensor, rank, size, fused):
    if fused:
        # [E, (gate, up), H]: each local activation needs matching gate and up channels.
        gate, up = tensor.chunk(2, dim=1)
        return torch.cat((gate.chunk(size, dim=1)[rank], up.chunk(size, dim=1)[rank]), dim=1)
    return tensor.chunk(size, dim=2)[rank].clone(memory_format=torch.contiguous_format)


def merge_expert_shards(shards, fused):
    if fused:
        gates, ups = zip(*(shard.chunk(2, dim=1) for shard in shards))
        return torch.cat((*gates, *ups), dim=1)
    return torch.cat(shards, dim=2)


def _gather_expert_weight(tensor, group, fused):
    shards = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
    dist.all_gather(shards, tensor.contiguous(), group=group)
    return merge_expert_shards(shards, fused)


def shard_expert_parameter(parameter, group, fused):
    from colossalai.tensor.d_tensor.api import (
        customized_distributed_tensor_to_existing_param,
        distribute_tensor_with_customization,
    )

    split = partial(split_expert_weight, rank=dist.get_rank(group), size=dist.get_world_size(group), fused=fused)
    gather = partial(_gather_expert_weight, group=group, fused=fused)
    tensor = distribute_tensor_with_customization(parameter.data, split, gather)
    customized_distributed_tensor_to_existing_param(tensor, parameter)
