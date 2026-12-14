"""The plugins and precisions a model is measured under, by name, including the built-in baseline without ColossalAI.

The baseline trains the same model with plain PyTorch FSDP2 (``fully_shard``), so that a report can say how a plugin
compares with what PyTorch gives out of the box. The model is sharded the way torchtitan does it: ``fully_shard`` on
every transformer block, then on the root, with a ``MixedPrecisionPolicy`` that computes in bf16 and reduces gradients
in float32 (the float32 parameters are the master weights). Transformer blocks are found by the class names a
HuggingFace model lists in ``_no_split_modules``.
"""

from dataclasses import dataclass
from functools import partial
from typing import Callable, Dict, List, Optional

import torch
from torch import nn
from torch.distributed.fsdp import MixedPrecision

from colossalai.accelerator import get_accelerator
from colossalai.booster.plugin import (
    GeminiPlugin,
    HybridParallelPlugin,
    LowLevelZeroPlugin,
    MoeHybridParallelPlugin,
    TorchDDPPlugin,
)
from colossalai.booster.plugin.torch_fsdp_plugin import TorchFSDPPlugin


@dataclass(frozen=True)
class PluginConfig:
    """A plugin and precision to measure under. ``plugin_fn`` builds the plugin inside each process; ``dtype`` is what
    the matmuls run in, which selects the device's peak for MFU. A plain-PyTorch baseline has no plugin but a
    ``wrap_fn(model, device)`` that parallelizes the model itself.

    HybridParallelPlugin and MoeHybridParallelPlugin (and GeminiPlugin with tensor parallelism, not used here)
    replace the model's modules by a shardformer policy when boosting. DDP, LowLevelZeRO, FSDP and Gemini without
    tensor parallelism train the model as built."""

    plugin_fn: Optional[Callable]
    dtype: str
    mixed_precision: Optional[str] = None
    wrap_fn: Optional[Callable] = None
    # the plugin replaces modules by a shardformer policy, and takes the model's own (BenchmarkSpec.shardformer_policy)
    takes_policy: bool = False
    # the plugin runs the optimizer on the CPU (offload): AdamW becomes HybridAdam (optimizers.for_cpu)
    cpu_optimizer: bool = False
    # Physical ranks per model replica. The batch is shared within a TP group.
    tp_size: int = 1
    # Require the shared MoE layer and optimizer path, rather than native HF experts.
    moe: bool = False


def _moe_plugin(zero_stage, *, cpu_offload=False, tp_size=1, custom_policy=None, offload_writeback_cache=True):
    accelerator = get_accelerator().name
    if accelerator not in ("cuda", "npu"):
        raise ValueError("MoE benchmark configurations require CUDA or NPU; CPU cannot run this device plugin")
    plugin = MoeHybridParallelPlugin(
        tp_size=tp_size,
        pp_size=1,
        ep_size=1,
        zero_stage=zero_stage,
        precision="bf16",
        cpu_offload=cpu_offload,
        overlap_communication=False,
        overlap_allgather=False,
        offload_writeback_cache=offload_writeback_cache,
        custom_policy=custom_policy,
    )
    plugin.shard_config.extra_kwargs.update(
        moe_backend="npu" if accelerator == "npu" else "torch", moe_combine_mode="hf_eager"
    )
    return plugin


def _fsdp2():
    try:
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    except ImportError:  # torch < 2.6
        from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
    return fully_shard, MixedPrecisionPolicy


def transformer_blocks(model: nn.Module) -> List[nn.Module]:
    """The modules of ``model`` whose class is in its ``_no_split_modules``, outermost first and not nested in one
    another. A model that does not declare any is sharded as one unit."""
    names = set(getattr(model, "_no_split_modules", None) or ())
    blocks, inside = [], set()
    for name, module in model.named_modules():
        if any(name.startswith(prefix + ".") for prefix in inside):
            continue
        if type(module).__name__ in names:
            blocks.append(module)
            inside.add(name)
    return blocks


def fsdp2_bf16(model: nn.Module, device: torch.device) -> nn.Module:
    """Shard ``model`` (float32, on the CPU) over the default process group with FSDP2, bf16 compute and float32
    gradient reduction. ``fully_shard`` moves each block to ``device`` as it shards it, so a device only ever holds one
    whole block besides its shards: moving the whole model first would not fit a model larger than one device."""
    fully_shard, MixedPrecisionPolicy = _fsdp2()
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in transformer_blocks(model):
        fully_shard(block, mp_policy=policy)
    fully_shard(model, mp_policy=policy)
    return model


FSDP_BF16 = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16)
# The names match the configurations of tests/kit/numerics/acceptance.py, so a model's alignment and benchmark reports
# refer to the same setups.
CONFIGS: Dict[str, PluginConfig] = {
    "ddp_fp32": PluginConfig(TorchDDPPlugin, "fp32"),
    # autocast: the matmuls run in fp16
    "ddp_fp16": PluginConfig(TorchDDPPlugin, "fp16", "fp16"),
    "zero1_bf16": PluginConfig(partial(LowLevelZeroPlugin, stage=1, precision="bf16"), "bf16"),
    "zero2_bf16": PluginConfig(partial(LowLevelZeroPlugin, stage=2, precision="bf16"), "bf16"),
    "zero1_bf16_offload": PluginConfig(
        partial(LowLevelZeroPlugin, stage=1, precision="bf16", cpu_offload=True), "bf16", cpu_optimizer=True
    ),
    "zero2_bf16_offload": PluginConfig(
        partial(LowLevelZeroPlugin, stage=2, precision="bf16", cpu_offload=True), "bf16", cpu_optimizer=True
    ),
    "gemini_bf16": PluginConfig(partial(GeminiPlugin, precision="bf16"), "bf16"),
    "fsdp_fp32": PluginConfig(TorchFSDPPlugin, "fp32"),
    "fsdp_bf16": PluginConfig(partial(TorchFSDPPlugin, mixed_precision=FSDP_BF16), "bf16"),
    # data parallel only, with the model's shardformer policy applied: for models whose training uses
    # HybridParallelPlugin (no tensor or pipeline parallelism)
    "hybrid_zero2_bf16": PluginConfig(
        partial(HybridParallelPlugin, tp_size=1, pp_size=1, zero_stage=2, precision="bf16"), "bf16", takes_policy=True
    ),
    # Explicit shared-MoE paths, with HF-compatible combine on both accelerators.
    "moe_zero1_bf16": PluginConfig(partial(_moe_plugin, 1), "bf16", takes_policy=True, moe=True),
    "moe_zero2_bf16": PluginConfig(partial(_moe_plugin, 2), "bf16", takes_policy=True, moe=True),
    "moe_zero1_bf16_offload": PluginConfig(
        partial(_moe_plugin, 1, cpu_offload=True), "bf16", takes_policy=True, cpu_optimizer=True, moe=True
    ),
    "moe_zero2_bf16_offload": PluginConfig(
        partial(_moe_plugin, 2, cpu_offload=True), "bf16", takes_policy=True, cpu_optimizer=True, moe=True
    ),
    "moe_tp2_zero1_bf16_offload": PluginConfig(
        partial(_moe_plugin, 1, cpu_offload=True, tp_size=2),
        "bf16",
        takes_policy=True,
        cpu_optimizer=True,
        tp_size=2,
        moe=True,
    ),
    "moe_tp2_zero2_bf16_offload": PluginConfig(
        partial(_moe_plugin, 2, cpu_offload=True, tp_size=2),
        "bf16",
        takes_policy=True,
        cpu_optimizer=True,
        tp_size=2,
        moe=True,
    ),
    "moe_tp2_zero1_bf16_offload_temporary_writeback": PluginConfig(
        partial(_moe_plugin, 1, cpu_offload=True, tp_size=2, offload_writeback_cache=False),
        "bf16",
        takes_policy=True,
        cpu_optimizer=True,
        tp_size=2,
        moe=True,
    ),
    "moe_tp2_zero2_bf16_offload_temporary_writeback": PluginConfig(
        partial(_moe_plugin, 2, cpu_offload=True, tp_size=2, offload_writeback_cache=False),
        "bf16",
        takes_policy=True,
        cpu_optimizer=True,
        tp_size=2,
        moe=True,
    ),
    # the built-in baseline, without ColossalAI
    "pytorch_fsdp2_bf16": PluginConfig(None, "bf16", wrap_fn=fsdp2_bf16),
}
