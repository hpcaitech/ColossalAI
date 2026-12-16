r"""ShardFormer policy for the diffusers Cosmos 3 omni transformer.

Every :class:`~colossalai.booster.plugin.HybridParallelPlugin` run, including a pure ZeRO one, goes through
ShardFormer, so the policy carries the two things that depend on that pass: it installs
:class:`~colossalai.shardformer.modeling.cosmos3.ColossalTwoWayAttnProcessor` in
:meth:`Cosmos3OmniPolicy.postprocess`, after the module replacements and the lazy materialization, and it adds the
tensor-parallel rewrites for a TP run. A ZeRO-only run (``tp=1``) rewrites no module and gets the processor alone.

The per-sample AR/DM boundaries of a packed batch are runtime data rather than a property of the module graph, so they
are set on the shared processor before each forward, through :meth:`Cosmos3OmniPolicy.set_packed_meta` or
:func:`~colossalai.shardformer.modeling.cosmos3.set_cosmos3_packed_meta`.
"""

from typing import Dict, Optional, Union

import torch.nn as nn

import colossalai.shardformer.layer as col_nn

from ..modeling.cosmos3 import (
    ColossalTwoWayAttnProcessor,
    enable_cosmos3_context_parallel,
    enable_cosmos3_selective_checkpointing,
    install_fp32_sinusoidal_timestep_input,
    install_fp32_timestep_embedding,
)
from .base_policy import ModulePolicyDescription, Policy, SubModuleReplacementDescription

__all__ = ["Cosmos3OmniPolicy"]

# The policy keys on class names rather than imported classes: the policy must stay importable without diffusers,
# and a diffusers install that predates Cosmos 3 would otherwise break `import colossalai.shardformer.policies.cosmos3`.
_ATTENTION_CLS = "Cosmos3PackedMoTAttention"
_MLP_CLS = "Cosmos3VLTextMLP"

# Projections that produce a head-split tensor and are therefore column-parallel, and the two that consume one and are
# row-parallel. The generation pathway has its own copy of all of them.
_COL_PROJECTIONS = ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj")
_ROW_PROJECTIONS = ("to_out", "to_add_out")


class Cosmos3OmniPolicy(Policy):
    """ShardFormer policy for ``diffusers``' ``Cosmos3OmniTransformer``.

    Args:
        backend (str, optional): Attention backend for
            :class:`~colossalai.shardformer.modeling.cosmos3.ColossalTwoWayAttnProcessor`: ``"naive"`` (portable),
            ``"cuda"`` (PyTorch's native packed CUDA kernel), or the ``ColoAttention`` explicit choices
            ``"auto"``, ``"fa2"``, ``"fa3"``, ``"sdpa"`` and ``"npu"``. Defaults to ``"naive"``.
        processor (optional): A ready-made processor to install instead of building one from ``backend``. Use this to
            share a processor with code that already holds one, e.g. a script that pre-sets pack metadata.
        selective_checkpointing (bool, optional): Recompute only the MLP half of each decoder layer and keep the
            attention half live, instead of the whole-layer recompute of ``enable_gradient_checkpointing``. Defaults to
            ``False``. Full ``gradient_checkpointing`` and selective checkpointing are mutually exclusive.
        selective_budget_gib (float, optional): Memory budget for the selective checkpointing. Small packs keep the
            MLP-only path; large packs switch to the official-style SAC path, which checkpoints the whole layer and
            keeps attention op outputs for an estimated number of layers. This is a heuristic, not a hard
            memory cap, and is re-estimated when pack shapes/dtypes change. Defaults to 8.0 GiB.
        fp32_timestep_embedding (bool, optional): Compute the timestep MLP in fp32 with parameters kept in the
            training dtype. Defaults to True.
        fp32_sinusoidal_input (bool, optional): Restore unrounded sinusoidal inputs before the fp32 timestep MLP.
            Applies when fp32_timestep_embedding is enabled. Defaults to True.

    Raises:
        ValueError: If ``backend`` is not a known two-way kernel backend.
    """

    def __init__(
        self,
        backend: str = "naive",
        processor: Optional[ColossalTwoWayAttnProcessor] = None,
        selective_checkpointing: bool = False,
        selective_budget_gib: float = 8.0,
        fp32_timestep_embedding: bool = True,
        fp32_sinusoidal_input: bool = True,
    ) -> None:
        super().__init__()
        self.fp32_timestep_embedding = fp32_timestep_embedding
        self.fp32_sinusoidal_input = fp32_sinusoidal_input
        self.selective_checkpointing = selective_checkpointing
        self.selective_budget_gib = selective_budget_gib
        self.processor = processor if processor is not None else ColossalTwoWayAttnProcessor(backend=backend)

    @property
    def packed_meta(self):
        """The pack metadata currently set on the installed processor, or ``None``."""
        return self.processor.packed_meta

    def set_packed_meta(self, packed_meta) -> None:
        """Set the per-sample AR/DM lengths used by the next forward.

        Args:
            packed_meta (Optional[TwoWayPackedMeta]): Metadata of the next pack, a
                :class:`~colossalai.shardformer.modeling.cosmos_mot.CosmosTwoWayLayout` carrying it, or ``None`` to fall
                back to "the whole pack is one sample".
        """
        self.processor.set_packed_meta(packed_meta)

    def config_sanity_check(self) -> None:
        if self.pipeline_stage_manager is not None:
            raise NotImplementedError(
                "Cosmos3OmniPolicy does not support pipeline parallelism: the omni transformer runs one shared "
                "decoder stack for both pathways, so a stage split has no layer boundary that keeps the two-way "
                "attention intact."
            )
        if self.shard_config.enable_sequence_parallelism:
            # Sequence parallelism here means Ulysses context parallelism: the sequence is split across the group,
            # attention swaps sequence for heads, and the two-way kernel still sees whole per-sample blocks. Only the
            # all-to-all flavour has that property; the split-gather and ring flavours cut inside a block.
            if self.shard_config.sequence_parallelism_mode != "all_to_all":
                raise NotImplementedError(
                    "Cosmos3OmniPolicy supports sequence parallelism only in the 'all_to_all' (Ulysses context "
                    f"parallel) mode, got {self.shard_config.sequence_parallelism_mode!r}."
                )
            if self.shard_config.enable_tensor_parallelism:
                raise NotImplementedError(
                    "Cosmos3OmniPolicy does not combine tensor parallelism with context parallelism yet. The "
                    "diffusers reference composes them on a two-dimensional mesh, but this policy has not validated "
                    "the composed local-head layout in the two-way kernel; run TP and CP separately for now."
                )
            if self.shard_config.fp8_communication:
                raise NotImplementedError(
                    "Cosmos3OmniPolicy does not implement fp8 communication for context parallelism; the Ulysses "
                    "exchange uses the model dtype. Disable fp8_communication or run without CP."
                )
            cp_size = self.shard_config.sequence_parallel_size
            num_heads, num_kv_heads = self._head_counts()
            if num_heads % cp_size != 0 or num_kv_heads % cp_size != 0:
                raise ValueError(
                    f"Cosmos3 attention heads ({num_heads} query, {num_kv_heads} key/value) must be divisible by the "
                    f"context parallel size ({cp_size}); the Ulysses exchange scatters heads across the group. This "
                    "path does not repeat key/value heads, so a CP size larger than the KV head count is unsupported."
                )
        unsupported = [
            flag
            for flag in (
                "enable_fused_normalization",
                "enable_flash_attention",
                "enable_jit_fused",
            )
            if getattr(self.shard_config, flag, False)
        ]
        if unsupported:
            # The Cosmos 3 stack uses diffusers RMSNorm and its own processor-based attention, so none of ShardFormer's
            # fused-norm / flash-attention / JIT-fused rewrites apply; better to say so than to silently skip them.
            raise NotImplementedError(
                "Cosmos3OmniPolicy does not implement ShardFormer's " + ", ".join(unsupported) + "."
            )
        if self.shard_config.gradient_checkpoint_config is not None:
            raise NotImplementedError(
                "Cosmos3OmniPolicy uses the model's own gradient checkpointing configuration; "
                "ShardConfig.gradient_checkpoint_config is not implemented for this policy."
            )
        if not self.shard_config.enable_tensor_parallelism:
            return

        tp_size = self.shard_config.tensor_parallel_size
        num_heads, num_kv_heads = self._head_counts()
        if num_heads % tp_size != 0:
            raise ValueError(
                f"Cosmos3 attention heads ({num_heads}) must be divisible by the tensor parallel size ({tp_size})."
            )
        if num_kv_heads % tp_size != 0:
            raise ValueError(
                f"Cosmos3 key/value heads ({num_kv_heads}) must be divisible by the tensor parallel size ({tp_size})."
            )
        if num_kv_heads // tp_size < 1:
            raise ValueError(
                f"Cosmos3 key/value heads ({num_kv_heads}) must be at least the tensor parallel size ({tp_size})."
            )

    def preprocess(self) -> nn.Module:
        return self.model

    def module_policy(self) -> Dict[Union[str, nn.Module], ModulePolicyDescription]:
        policy = {}
        if not self.shard_config.enable_tensor_parallelism:
            # ZeRO and DDP need no module rewrite at all; the processor install in `postprocess` is the whole job.
            return policy

        tp_size = self.shard_config.tensor_parallel_size
        num_heads, num_kv_heads = self._head_counts()
        # `head_dim` and the per-head q/k norms stay replicated: every rank keeps whole heads, and the two-way kernel
        # runs the same per-head attention on its local head slice.
        policy[_ATTENTION_CLS] = ModulePolicyDescription(
            attribute_replacement={
                "num_attention_heads": num_heads // tp_size,
                "num_key_value_heads": num_kv_heads // tp_size,
            },
            sub_module_replacement=[
                *[
                    SubModuleReplacementDescription(
                        suffix=suffix,
                        target_module=col_nn.Linear1D_Col,
                        kwargs={"fp8_communication": self.shard_config.fp8_communication},
                    )
                    for suffix in _COL_PROJECTIONS
                ],
                *[
                    SubModuleReplacementDescription(
                        suffix=suffix,
                        target_module=col_nn.Linear1D_Row,
                        kwargs={"fp8_communication": self.shard_config.fp8_communication},
                    )
                    for suffix in _ROW_PROJECTIONS
                ],
            ],
        )

        # `gate_proj` only exists for the SwiGLU variants; the `relu2` variant has `up_proj`/`down_proj` alone.
        policy[_MLP_CLS] = ModulePolicyDescription(
            sub_module_replacement=[
                SubModuleReplacementDescription(
                    suffix="gate_proj",
                    target_module=col_nn.Linear1D_Col,
                    kwargs={"fp8_communication": self.shard_config.fp8_communication},
                    ignore_if_not_exist=True,
                ),
                SubModuleReplacementDescription(
                    suffix="up_proj",
                    target_module=col_nn.Linear1D_Col,
                    kwargs={"fp8_communication": self.shard_config.fp8_communication},
                ),
                SubModuleReplacementDescription(
                    suffix="down_proj",
                    target_module=col_nn.Linear1D_Row,
                    kwargs={"fp8_communication": self.shard_config.fp8_communication},
                ),
            ]
        )
        return policy

    def postprocess(self) -> nn.Module:
        # Runs after `_replace_module` and `_materialize`, so this is the last word on the processor: a replacement
        # pass later in the shard would drop it, which is exactly the `set_processor` timing this policy exists to
        # get right.
        if self.shard_config.enable_sequence_parallelism:
            # Context parallelism also owns the model's two CP seams, so it installs the processor itself.
            context_parallel = enable_cosmos3_context_parallel(
                self.model,
                process_group=self.shard_config.sequence_parallel_process_group,
                backend=self.processor.backend,
                packed_meta=getattr(self.processor, "packed_meta", None),
                scale=getattr(self.processor, "scale", None),
                dropout_p=getattr(self.processor, "dropout_p", 0.0),
            )
            self.context_parallel = context_parallel
            self.processor = context_parallel.processor
        installed = 0
        for module in self.model.modules():
            if module.__class__.__name__ != _ATTENTION_CLS:
                continue
            module.set_processor(self.processor)
            installed += 1
        if installed == 0:
            raise RuntimeError(
                f"Cosmos3OmniPolicy found no {_ATTENTION_CLS} module in {type(self.model).__name__}. The policy only "
                "applies to a Cosmos 3 omni transformer; check the model passed to the booster."
            )
        if self.fp32_timestep_embedding:
            # Here rather than in the plugin, and a forward rather than a dtype, because of the order: the
            # plugin casts the module after this pass runs, so a dtype set here would not survive. A forward
            # replacement does, and it reads the parameters at call time.
            wrapped = install_fp32_timestep_embedding(self.model)
            if wrapped == 0 and not any(
                getattr(module, "_colossal_fp32_forward", False) for module in self.model.modules()
            ):
                raise RuntimeError(
                    "fp32_timestep_embedding is on but the model has no time_embedder module, so the timestep "
                    "arithmetic would silently run in the training dtype. Pass fp32_timestep_embedding=False "
                    "if that is intended."
                )
            # Second, and after the first so that it wraps it: the model rounds the sinusoidal projection to
            # the embedder's parameter dtype before the call, and the reference implementation does not round
            # there at all. Running the embedder in fp32 on an input that arrived rounded recovers only half
            # of the difference.
            paired = install_fp32_sinusoidal_timestep_input(self.model) if self.fp32_sinusoidal_input else 1
            if paired == 0 and not any(
                getattr(module, "_colossal_fp32_sinusoid_installed", False) for module in self.model.modules()
            ):
                raise RuntimeError(
                    "fp32_timestep_embedding is on but no module owns both a time_proj and a time_embedder, "
                    "so the sinusoidal features would still be rounded to the training dtype before the "
                    "embedder sees them. Pass fp32_timestep_embedding=False if that is intended."
                )
        if self.selective_checkpointing:
            # Here rather than before the boost so the patch lands on the layers as they come out of the shard pass.
            enable_cosmos3_selective_checkpointing(self.model, budget_gib=self.selective_budget_gib)
        return self.model

    def _head_counts(self):
        """Return ``(num_attention_heads, num_key_value_heads)`` of the model, from its config when present."""
        config = getattr(self.model, "config", None)
        num_heads = getattr(config, "num_attention_heads", None)
        num_kv_heads = getattr(config, "num_key_value_heads", None)
        if num_heads is not None and num_kv_heads is not None:
            return num_heads, num_kv_heads
        for module in self.model.modules():
            if module.__class__.__name__ == _ATTENTION_CLS:
                return module.num_attention_heads, module.num_key_value_heads
        raise RuntimeError(
            f"Cannot read the Cosmos 3 head counts: neither `config.num_attention_heads` nor a {_ATTENTION_CLS} module "
            "was found."
        )
