"""Hardware selection and expert observations shared by the MoE ZeRO tests."""

import os

import torch


def zero_accelerator(stage):
    if os.environ.get(f"COLOSSAL_RUN_MOE_ZERO{stage}_CUDA") == "1":
        if os.environ.get(f"COLOSSAL_RUN_MOE_ZERO{stage}_NPU") == "1":
            raise ValueError(f"select one accelerator for the ZeRO-{stage} run")
        return "cuda"
    return "npu"


def collective_backend(accelerator):
    return {"cuda": "nccl", "npu": "hccl"}[accelerator]


def moe_backend(accelerator):
    return {"cuda": "torch", "npu": "npu"}[accelerator]


def init_device(accelerator, rank, world):
    if accelerator == "npu":
        import torch_npu  # noqa: F401 -- registers torch.npu

    from colossalai.accelerator import set_accelerator

    runtime = getattr(torch, accelerator)
    assert runtime.device_count() == world, f"expose exactly {world} {accelerator} device(s)"
    runtime.set_device(rank)
    set_accelerator(accelerator)
    return torch.device(accelerator, rank)


def verify_experts(layer, accelerator):
    from colossalai.moe import GroupedMMExperts, NPUExperts

    assert isinstance(layer.experts, NPUExperts if accelerator == "npu" else GroupedMMExperts)


def expert_counter(layer, accelerator):
    if accelerator == "npu":
        return lambda: layer.experts.kernel_calls

    # The CUDA experts have no native kernel counters. Observe entry to the shared
    # layer, including the partial forward during non-reentrant checkpointing.
    counts = {"forward": 0}

    def observe(module, args):
        counts["forward"] += 1

    layer.register_forward_pre_hook(observe)
    return counts.copy
