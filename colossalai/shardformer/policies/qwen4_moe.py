r"""Qwen4-MoE policy for data parallel training (TP=1), with expert parallelism.

The trunk is kept as transformers builds it, and no tensor, sequence or pipeline parallelism. Expert
parallelism is supported rather than refused: ``module_policy`` installs ``Qwen4MoeEPExperts`` whenever the
expert-parallel group holds more than one rank, unconditionally, because the native experts left in place
would let every rank keep every expert while the plugin reduced their gradients over the expert-parallel
group. At one rank the same layer replicated is the grouped-matmul fast path and is opt-in through
``extra_kwargs={"fused_experts": True}``, so the default stays the native experts the numerics compare against.

What Qwen4 adds -- hyper-connections, the QSA indexer, the n-gram table -- is declared in ``COMPONENTS``
rather than described here, and ``take_inventory`` records which entries the built model actually had.

One thing is changed on the model besides the experts: ``preprocess`` sets ``requires_grad=False`` on the QSA
indexer's parameters and lists them in ``frozen_by_policy``. They cannot receive a gradient, and a parameter
that requires one and never gets it leaves ``DistributedDataParallel``'s reducer waiting on its bucket, which
raises at the next forward. This reaches only a model that went through ShardFormer: a caller wrapping an
unsharded model in ``TorchDDPPlugin`` has to freeze the names in ``GRADIENTLESS_BY_CONSTRUCTION`` itself.
"""

from .base_policy import Policy, SubModuleReplacementDescription

#: Every component of the architecture, with how this policy treats it. Patterns are matched against
#: parameter names, so "present" means the component contributed parameters to the model that was built.
COMPONENTS = {
    "gated_delta_net": {
        "patterns": ("linear_attn",),
        "treatment": "native",
        "why": "the linear-attention mixer. transformers dispatches its kernel through the hub "
        "fallback (fla where installed, the reference torch body otherwise); replacing the "
        "module would take that choice away from the model",
    },
    "indexed_attention": {
        "patterns": (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "self_attn.q_norm",
            "self_attn.k_norm",
        ),
        "treatment": "native",
        "why": "ordinary attention projections; nothing to replace at TP=1",
    },
    "qsa_indexer": {
        "patterns": ("self_attn.indexer",),
        "treatment": "native, gradientless by construction; frozen by the policy",
        "why": "returns integer top-k indices, which carry no gradient; its parameters are "
        "unreachable from the loss unless an auxiliary objective trains them, and "
        "transformers implements none. Left requiring a gradient they stall "
        "DistributedDataParallel, whose reducer waits for every such parameter's hook, so "
        "preprocess freezes exactly these by name; the values are unchanged either way",
    },
    "hyper_connection": {
        "patterns": ("hyper_connection",),
        "treatment": "native, replicated",
        "why": "widens the residual stream to hc_count * hidden_size inside the layer stack and "
        "narrows it at the exit, and absorbed the three norms a decoder layer used to have, so "
        "a replacement keyed on input_layernorm, post_attention_layernorm or the final norm "
        "matches nothing. Cannot be switched off (hc_count <= 1 is refused by the config). At "
        "TP=1 there is nothing to split, and block_inject_weight's output dim is hc_count "
        "itself, so a column split would not be meaningful anyway",
    },
    "moe_experts": {
        "patterns": ("mlp.experts",),
        "treatment": "replaced on opt-in (fused_experts), sharded under expert parallelism",
        "why": "the stacked expert tensors. This is the one replacement point; the router is left "
        "alone because its logits reach the auxiliary loss through a recorder keyed on the "
        "router class",
    },
    "moe_router": {
        "patterns": ("mlp.gate.",),
        "treatment": "native",
        "why": "replacing it would break the OutputRecorder that carries its logits to the " "auxiliary loss",
    },
    "shared_expert": {
        "patterns": ("shared_expert",),
        "treatment": "native",
        "why": "a dense MLP with nothing to group",
    },
    "ple_ngram": {
        # NOT "ple_": a substring of "sample_", and entries are walked in order, so a vision tower's
        # downsample_ would be attributed here and subtracted from the tower
        "patterns": ("ngram", ".ple."),
        "treatment": "native, replicated at TP=1; host-resident eligible once frozen",
        "why": "the hashed n-gram table is the largest object in the published model and is NOT an "
        "expert parameter, so expert parallelism does not shard it. Measured on Qwen4-35B-A3B: "
        "20.48 B parameters, 38.1 GiB in bfloat16, against 32.21 B for every routed expert put "
        'together; "ple_" would match 131 of its 1466 keys and claim 0 of the table\'s own 137. '
        "Sharding it needs tensor parallelism (embedding_colwise). Replicated here: a memory "
        "ceiling, not a correctness limit",
        "host_resident_eligible": True,
        "host_resident_why": "a frozen embedding is read only through a gather, so what reaches the "
        "accelerator each step is the gather's OUTPUT and not the table -- 2 MiB of rows at "
        "batch 1 sequence 512 against 38.1 GiB of weights. Upstream expects this: "
        "Qwen4MoePreTrainedModel declares _no_placement_params for this weight, and "
        "Qwen4ExpTextNGramEmbedding.forward gathers on whatever device the weight is on and "
        "returns the result to the indices' device. This entry only DECLARES eligibility; "
        "placement is applied by the caller -- examples/language/qwen4_moe/host_resident.py is "
        "one way -- because where a parameter lives is not a policy's concern",
    },
    "vision_tower": {
        "patterns": ("visual", "vision"),
        "treatment": "native; the caller decides whether to train it",
        "why": "present whenever the conditional-generation class is used. Training the text "
        "backbone means freezing it, which is the caller's call and not the policy's -- but "
        "it must be visible in the inventory so a run cannot quietly include or exclude it",
    },
    "embedding_lm_head": {
        "patterns": ("embed_tokens", "lm_head"),
        "treatment": "native",
        "why": "no vocab parallelism at TP=1",
    },
}

#: Parameter-name substrings that cannot receive a gradient however the model is trained. An audit allows
#: exactly these by name rather than loosening a count until it stops failing, and ``preprocess`` freezes
#: exactly these, so the two lists cannot drift apart.
GRADIENTLESS_BY_CONSTRUCTION = ("self_attn.indexer.",)

#: Qwen4 has no ``full_attention``: its config rewrites that value to ``indexed_attention``.
SUPPORTED_LAYER_TYPES = {"linear_attention", "indexed_attention"}


def _ep_group_size(group):
    """Ranks in ``group``, 1 when there is none, or ``None`` when it cannot be asked.

    An unset group is one rank, not the default one. ``ShardConfig`` reads it that way too, while
    ``dist.get_world_size(None)`` answers with the whole world and ``EPMoELayer`` resolves ``None`` to
    ``dist.group.WORLD``: taken together those would install expert parallelism on any multi-rank
    data-parallel run that never asked for it, and split the experts over the data-parallel group.
    """
    import torch.distributed as dist

    if group is None:
        return 1
    if not dist.is_initialized():
        return None
    try:
        return dist.get_world_size(group)
    except Exception:
        return None


class Qwen4MoePolicy(Policy):
    def __init__(self) -> None:
        super().__init__()
        import transformers
        from packaging.version import Version

        # bisected over the release tags, with qwen3_5_moe at 5.17.0 as the positive control
        assert Version(transformers.__version__) >= Version(
            "5.26.0"
        ), "Qwen4-MoE needs transformers 5.26.0 or higher; earlier releases have no qwen4_moe at all."
        self.component_inventory = {}
        #: Filled by module_policy, so a run that believes it used expert parallelism can check.
        self.expert_replacement = {}
        #: Filled by preprocess: the parameters this policy froze, so the change is on record.
        self.frozen_by_policy = {}

    def text_config(self):
        """The nested text config for the conditional-generation class, which is where the published
        checkpoints live: num_experts and layer_types are not on the outer config."""
        return getattr(self.model.config, "text_config", self.model.config)

    def config_sanity_check(self):
        config = self.shard_config
        if config.tensor_parallel_size != 1 or config.enable_sequence_parallelism or self.pipeline_stage_manager:
            raise NotImplementedError("Qwen4-MoE currently supports data parallelism with TP=1 and no pipeline only")
        # no ep_group check: a wider group installs the expert layer in module_policy rather than being
        # accepted and ignored, so the wrong-group reduction is impossible by construction here
        unknown = sorted(set(config.extra_kwargs) - {"fused_experts"})
        if unknown:
            raise NotImplementedError(
                f"Qwen4-MoE reads no extra_kwargs besides fused_experts, so {unknown} would be silently ignored"
            )
        # enable_flash_attention is deliberately absent: it has its own check below, and listing it here
        # as well made that one unreachable
        inert = ("enable_fused_normalization", "enable_jit_fused", "fp8_communication")
        requested = [name for name in inert if getattr(config, name)]
        if config.gradient_checkpoint_config is not None:
            requested.append("gradient_checkpoint_config")
        if requested:
            raise NotImplementedError(
                f"Qwen4-MoE has no replacement for {', '.join(requested)}; use the native kernels with HF "
                "non-reentrant gradient checkpointing. Qwen4's RMSNorm is unit-offset AND grouped "
                "(group_size=hidden_size across an hc_count*hidden_size tensor), so a fused normalization would "
                "compute a different function here rather than merely be inert"
            )
        if getattr(config, "enable_flash_attention", False):
            raise NotImplementedError(
                "Qwen4-MoE sets _supports_flash_attn = False in transformers (the flash-mla kernel is not wired "
                "there), so only sdpa and eager are reachable"
            )

    def preprocess(self):
        config = self.text_config()
        if config.num_experts_per_tok > config.num_experts:
            raise ValueError(
                f"num_experts_per_tok ({config.num_experts_per_tok}) must not exceed num_experts "
                f"({config.num_experts}); the router's topk would fail inside the model"
            )
        # an unknown layer type builds neither mixer, so the layer silently skips it instead of failing
        unknown = sorted(set(config.layer_types or ()) - SUPPORTED_LAYER_TYPES)
        if unknown:
            raise NotImplementedError(
                f"Qwen4-MoE layer types {unknown} have no decoder block in transformers; it accepts only "
                f"{sorted(SUPPORTED_LAYER_TYPES)} and rewrites 'full_attention' to 'indexed_attention' itself"
            )
        # the inventory first, so requires_grad_at_policy_time reads what the caller handed over
        self.component_inventory = self.take_inventory()
        self.frozen_by_policy = self.freeze_gradientless()
        return self.model

    def freeze_gradientless(self):
        """Freeze the parameters named by ``GRADIENTLESS_BY_CONSTRUCTION`` and return which ones.

        Here rather than in ``module_policy`` because it must not depend on the experts being replaced: the
        default configuration replaces nothing and stalls the reducer just the same. Only parameters that
        still required a gradient are listed, so one the caller froze already is not claimed.
        """
        frozen = []
        for name, param in self.model.named_parameters():
            if param.requires_grad and any(pattern in name for pattern in GRADIENTLESS_BY_CONSTRUCTION):
                param.requires_grad_(False)
                frozen.append(name)
        return {
            "frozen": frozen,
            "why": "unreachable from the loss, and a parameter that requires a gradient and never receives "
            "one leaves DistributedDataParallel's reducer waiting on its bucket",
        }

    def take_inventory(self):
        """Which declared components actually contributed parameters to this model.

        A reduced configuration can switch PLE off, use the text-only class and so drop the vision tower,
        or have no indexed layer at all -- each legitimate, and each silently removing a component from
        whatever a test believed it covered.
        """
        names = [name for name, _ in self.model.named_parameters()]
        sizes = {name: param.numel() for name, param in self.model.named_parameters()}
        trainable = {name: bool(param.requires_grad) for name, param in self.model.named_parameters()}
        claimed = set()
        inventory = {}
        for component, spec in COMPONENTS.items():
            hits = [n for n in names if any(pat in n for pat in spec["patterns"]) and n not in claimed]
            claimed.update(hits)
            flags = {trainable[n] for n in hits}
            inventory[component] = {
                "present": bool(hits),
                "tensors": len(hits),
                "parameters": sum(sizes[n] for n in hits),
                # sampled here, i.e. BEFORE the caller freezes anything, so a vision tower about to be
                # frozen reads as trainable. The run's own "frozen" record is the authority on that.
                "requires_grad_at_policy_time": (
                    "all" if flags == {True} else "none" if flags == {False} else "mixed" if flags else "n/a"
                ),
                "treatment": spec["treatment"],
                "why": spec["why"],
            }
        # a new mechanism in a future transformers release lands here instead of passing unnoticed
        leftover = sorted(n for n in names if n not in claimed)
        inventory["_unaccounted"] = {
            "present": bool(leftover),
            "tensors": len(leftover),
            "parameters": sum(sizes[n] for n in leftover),
            "names": leftover[:16],
            "treatment": "none -- not covered by any entry in COMPONENTS",
            "why": "a parameter this policy's declaration does not mention. Either COMPONENTS is "
            "out of date with transformers, or the model is not the architecture this "
            "policy was written for",
        }
        return inventory

    def module_policy(self):
        policy = {}
        ep_size = _ep_group_size(self.shard_config.ep_group) or 1
        # required above one rank, optional at one: see the module docstring for why the default differs
        wanted = ep_size > 1 or self.shard_config.extra_kwargs.get("fused_experts", False)
        if wanted:
            from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

            from ..modeling.qwen4_moe import Qwen4MoeEPExperts

            # the experts only: replacing the router would break the OutputRecorder that carries its
            # logits to the auxiliary loss, and the shared expert is a dense MLP with nothing to group
            self.append_or_create_submodule_replacement(
                description=SubModuleReplacementDescription(
                    suffix="mlp.experts",
                    target_module=Qwen4MoeEPExperts,
                    kwargs={"ep_group": self.shard_config.ep_group},
                ),
                policy=policy,
                target_key=Qwen4MoeTextDecoderLayer,
            )
        self.expert_replacement = {
            "installed": bool(wanted),
            "ep_size": ep_size,
            "why": (
                "expert parallelism: required at ep_size > 1"
                if ep_size > 1
                else (
                    "fused_experts opt-in at ep_size 1"
                    if wanted
                    else "native experts kept; ep_size is 1 and fused_experts was not requested"
                )
            ),
        }
        return policy

    def postprocess(self):
        return self.model


class Qwen4MoeTextModelPolicy(Qwen4MoePolicy):
    pass


class Qwen4MoeForCausalLMPolicy(Qwen4MoePolicy):
    pass


class Qwen4MoeForConditionalGenerationPolicy(Qwen4MoePolicy):
    pass
