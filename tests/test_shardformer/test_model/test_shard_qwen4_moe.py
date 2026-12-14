"""Qwen4-MoE ShardFormer policy, and its data-parallel arms.

The sparse stack is Qwen3.5-MoE's, so the routed-expert gradients and the router logits reaching the
auxiliary loss carry over. Four checks exist only because of what Qwen4 adds, and each fails on a policy
written for Qwen3.5-MoE: hyper-connections absorbed the three layer norms, so a replacement keyed on one of
them is a silent no-op; the QSA indexer's parameters are unreachable from the loss, so "every parameter got a
gradient" is false here and the exception is named rather than counted; the n-gram table is not an expert
parameter and must not be tagged as one; and expert parallelism is installed rather than refused, which
inverts the Qwen3.5-MoE test of the same name.

Unlike that file this one has no fixture unwrapping the linear-attention dispatch, because Qwen4 routes those
symbols through something that is not a ``functools.wraps`` wrapper and ``inspect.unwrap`` is a no-op on them.
What holds the CPU half on the reference bodies is the hub fallback's own device check, and
:func:`test_the_kernel_dispatch_is_opaque_to_introspection` records that premise.

The device arms train the shipped ``Qwen4MoeForConditionalGeneration`` with its vision tower frozen rather
than deleted: a text-only batch never reaches it, and ``TorchDDPPlugin`` leaves ``find_unused_parameters``
False, so a trainable tower would leave its bucket waiting for a hook that never fires.
"""

import copy
from importlib.util import find_spec

import pytest
import torch
import torch.distributed as dist

import colossalai
from colossalai.accelerator import get_accelerator
from colossalai.booster import Booster
from colossalai.booster.plugin import LowLevelZeroPlugin, TorchDDPPlugin
from colossalai.shardformer import ShardConfig, ShardFormer
from colossalai.shardformer.policies.auto_policy import get_autopolicy
from colossalai.shardformer.policies.qwen4_moe import COMPONENTS, GRADIENTLESS_BY_CONSTRUCTION
from colossalai.testing import parameterize, spawn
from tests.kit.model_zoo.transformers.qwen3_5 import freeze_vision_tower, is_vision_param
from tests.kit.model_zoo.transformers.qwen4_moe import (
    SHAPES,
    is_qsa_indexer_param,
    qwen4_moe_data,
    tiny_qwen4_moe_condgen_shape,
)
from tests.kit.numerics.scenarios._distributed import destroy_worker_process_group


def _has_qwen4_moe() -> bool:
    """Whether the installed transformers ships the family at all.

    Probed rather than read off the version: the repository pins a transformers that predates qwen4_moe, so
    on the default environment this file must skip, and a patched build can carry the family under any
    version string.
    """
    try:
        return find_spec("transformers.models.qwen4_moe") is not None
    except ImportError:  # no transformers at all: find_spec imports the parent package first
        return False


pytestmark = pytest.mark.skipif(
    not _has_qwen4_moe(), reason="Qwen4-MoE needs a transformers that ships transformers.models.qwen4_moe"
)

VOCAB = 64
# the CPU default, smaller than the zoo's: four experts over top-2 still routes a strict subset
NUM_EXPERTS = 4
TOP_K = 2
LAYERS = 4
# equality, not a subset: a subset lets an entry disappear while this file still passes
ZOO_ENTRIES = {
    "transformers_qwen4_moe_for_causal_lm",
    "transformers_qwen4_moe_hc2_for_causal_lm",
    "transformers_qwen4_moe_ratio4_top3_for_causal_lm",
    "transformers_qwen4_moe_no_ple_for_causal_lm",
    "transformers_qwen4_moe_for_conditional_generation",
}
# the TINY_VISION tower plus its merger, pinned so deleting the tower fails instead of passing
VISION_PARAMS = 33
# the three suffixes hyper-connections absorbed. Pinned because a replacement keyed on one of them would be
# a no-op that looks like a successful shard.
ABSORBED_NORM_SUFFIXES = ("input_layernorm", "post_attention_layernorm")

STEPS = 3
# the ZeRO arms snapshot a BF16 working copy, so a step must outrun BF16's resolution
LR = 1e-2
PLUGINS = ["ddp", "zero1", "zero2"]
# ``device_count`` raises on the CPU accelerator, so the name is read first and short-circuits
FEWER_THAN_TWO_DEVICES = get_accelerator().name == "cpu" or get_accelerator().device_count() < 2


# ---------------------------------------------------------------- the policy, on CPU


def _tiny_config(**overrides):
    from transformers import Qwen4MoeTextConfig

    defaults = dict(
        vocab_size=VOCAB,
        hidden_size=64,
        num_hidden_layers=LAYERS,
        num_attention_heads=2,
        num_key_value_heads=1,
        # rotary_dim must not exceed indexer_head_dim, and with no rope_parameters the partial factor is 1.0
        head_dim=64,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=TOP_K,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        use_cache=False,
        attention_dropout=0.0,
        tie_word_embeddings=False,
        attn_implementation="eager",
        experts_implementation="eager",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,  # validate_architecture refuses PLE without one
        full_attention_interval=2,  # over 4 layers: [linear, indexed, linear, indexed]
        hc_count=2,
        hc_lowrank=32,
        ple_layer_ids=[1],  # one-indexed, and only a linear_attention layer may carry it
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=256,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=64,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
    )
    defaults.update(overrides)
    return Qwen4MoeTextConfig(**defaults)


def _tiny_model(seed: int = 0, **overrides):
    from transformers import Qwen4MoeForCausalLM

    torch.manual_seed(seed)
    return Qwen4MoeForCausalLM(_tiny_config(**overrides)).float()


def _ids(batch: int = 2, length: int = 8):
    return torch.randint(1, VOCAB, (batch, length), generator=torch.Generator().manual_seed(1))


def _shard(model, **extra_kwargs):
    config = ShardConfig(enable_tensor_parallelism=False, extra_kwargs=extra_kwargs)
    return ShardFormer(config).optimize(model)[0]


def test_policy_dispatch():
    from transformers import Qwen4MoeTextModel

    from tests.kit.model_zoo.transformers.qwen4_moe import tiny_qwen4_moe_for_conditional_generation

    model = _tiny_model()
    policy = get_autopolicy(model)
    assert type(policy).__name__ == "Qwen4MoeForCausalLMPolicy"
    assert type(get_autopolicy(Qwen4MoeTextModel(model.config))).__name__ == "Qwen4MoeTextModelPolicy"
    # the shipped class, which the published tier declares, so its key is the one that matters
    assert (
        type(get_autopolicy(tiny_qwen4_moe_for_conditional_generation())).__name__
        == "Qwen4MoeForConditionalGenerationPolicy"
    )
    # sharder.py also accepts _{file}_tf4 / _tf5; this family has no version-split siblings
    assert type(policy).__module__ == "colossalai.shardformer.policies.qwen4_moe"


def _policy_with(**shard_config_overrides):
    """A policy whose shard_config asks for one unsupported mode.

    Set after construction because ShardConfig.__post_init__ resolves the parallel sizes with
    dist.get_world_size; set_shard_config is the entry point that calls config_sanity_check.
    """
    model = _tiny_model()
    policy = get_autopolicy(model)
    config = ShardConfig(enable_tensor_parallelism=False)
    for name, value in shard_config_overrides.items():
        setattr(config, name, value)
    policy.set_model(model)
    policy.set_shard_config(config)
    return policy


def test_config_sanity_check_refuses_what_is_not_implemented():
    # the baseline has to pass, or every refusal below could be the same unrelated failure
    assert _policy_with().module_policy() == {}
    assert _policy_with(extra_kwargs={"fused_experts": True}).module_policy(), "the opt-in must install them"

    with pytest.raises(NotImplementedError, match="TP=1 and no pipeline only"):
        _policy_with(_tensor_parallel_size=2)
    with pytest.raises(NotImplementedError, match="TP=1 and no pipeline only"):
        _policy_with(enable_sequence_parallelism=True)
    with pytest.raises(NotImplementedError, match="TP=1 and no pipeline only"):
        _policy_with(pipeline_stage_manager=object())
    for flag in ("enable_fused_normalization", "enable_jit_fused", "fp8_communication"):
        # this phrase, not "silently ignored": that one is also in the extra_kwargs refusal, so it would
        # pass for the wrong reason
        with pytest.raises(NotImplementedError, match="has no replacement for"):
            _policy_with(**{flag: True})
    with pytest.raises(NotImplementedError, match="gradient_checkpoint_config"):
        _policy_with(gradient_checkpoint_config=object())
    # its own message, matched on its own phrase: listing the flag in the inert tuple as well would make
    # this branch unreachable and the assertion would still pass
    with pytest.raises(NotImplementedError, match="_supports_flash_attn"):
        _policy_with(enable_flash_attention=True)
    # a key nobody reads is how asking for the fused path and not getting it stays silent
    with pytest.raises(NotImplementedError, match="fused_experts"):
        _policy_with(extra_kwargs={"fused_expert": True})  # the typo


def test_hyper_connections_absorbed_the_layer_norms():
    """The three norms a Qwen3.5 decoder layer has are absent here: a replacement keyed on one of them
    matches nothing, the shard reports success, and nothing was replaced."""
    model = _tiny_model()
    names = {name for name, _ in model.named_parameters()}
    for suffix in ABSORBED_NORM_SUFFIXES:
        assert not [n for n in names if suffix in n], f"{suffix} exists after all; the absorption claim is stale"
    assert not [n for n in names if n.endswith("model.norm.weight")], "the text model grew a final norm"
    # and the mechanism that replaced them is present on every layer, under its own name
    layer_sites = {n.split(".hc_")[0] for n in names if "hyper_connection" in n}
    assert layer_sites, "no hyper_connection parameters at all"
    assert all("hyper_connection" in site for site in layer_sites)
    # hc_count > 1 is what makes the widening real; the config refuses 1, so assert the refusal rather than
    # assuming nobody will try
    with pytest.raises(Exception, match="hc_count"):
        _tiny_config(hc_count=1)


def test_the_qsa_indexer_is_the_only_parameter_without_a_gradient():
    """Not every parameter gets a gradient here, and the exception is named rather than counted: a count
    loosened until it stops failing would also absorb a real missing gradient somewhere else."""
    model = _tiny_model()
    ids = _ids()
    model(input_ids=ids, labels=ids).loss.backward()

    without = {name for name, param in model.named_parameters() if param.grad is None}
    assert without, "nothing lacked a gradient; the indexer is supposed to"
    assert all(is_qsa_indexer_param(name) for name in without), sorted(without)
    # the other direction too, so a model that simply stopped building indexers passes for the wrong reason
    indexers = {name for name, _ in model.named_parameters() if is_qsa_indexer_param(name)}
    assert without == indexers, sorted(without ^ indexers)
    # two indexed_attention layers in a four-layer stack, three parameters each
    assert len(indexers) == 6, sorted(indexers)
    # and the policy's exported predicate must agree with the zoo's, or an audit built on one of them is
    # allowing a different set than this test pinned
    assert all(any(pat in name for pat in GRADIENTLESS_BY_CONSTRUCTION) for name in indexers)


def test_take_inventory_accounts_for_every_parameter():
    """``_unaccounted`` must be empty, and the PLE axis must move the inventory.

    This is what notices a transformers release adding a mechanism: a parameter no entry matches lands in
    ``_unaccounted`` instead of passing unnoticed.
    """
    for ple, expected in ((True, True), (False, False)):
        model = _tiny_model(ple_layer_ids=[1] if ple else [])
        policy = get_autopolicy(model)
        policy.set_model(model)
        policy.set_shard_config(ShardConfig(enable_tensor_parallelism=False))
        policy.preprocess()
        inventory = policy.component_inventory
        assert set(inventory) == set(COMPONENTS) | {"_unaccounted"}, sorted(set(inventory) ^ set(COMPONENTS))
        unaccounted = inventory["_unaccounted"]
        assert not unaccounted["present"], (unaccounted["tensors"], unaccounted["names"])
        assert inventory["ple_ngram"]["present"] is expected, inventory["ple_ngram"]
        # the components a four-layer text-only tiny model must have whatever the PLE axis says
        for component in (
            "gated_delta_net",
            "indexed_attention",
            "qsa_indexer",
            "hyper_connection",
            "moe_experts",
            "moe_router",
            "shared_expert",
            "embedding_lm_head",
        ):
            assert inventory[component]["present"], component
        # and the one it must not: this is the text-only class
        assert not inventory["vision_tower"]["present"]


def test_nothing_is_tagged_at_one_rank():
    """``is_moe_tensor`` must be false for every parameter of a replicated layer.

    Where the table and the experts are told apart is the two-rank test, which is the only place the
    distinction exists: here the tagging branch does not run at all, so an assertion about the table alone
    would hold however that branch were written.
    """
    from colossalai.tensor.moe_tensor.api import is_moe_tensor

    fused = _shard(_tiny_model(), fused_experts=True)
    tagged = [name for name, param in fused.named_parameters() if is_moe_tensor(param)]
    assert not tagged, (
        f"{tagged} are tagged at ep_size 1; MoeHybridParallelZeroOptimizer branches on is_moe_tensor, so a "
        "genuinely data-parallel parameter must not answer true"
    )


def test_the_policy_freezes_exactly_the_qsa_indexer():
    """Sharding freezes the indexer's parameters and nothing else, whether or not the experts are replaced.

    They cannot receive a gradient, and left requiring one they stall ``DistributedDataParallel``: its reducer
    waits for a hook that never fires and raises at the next forward. The CPU audit above only shows which
    parameters lack a gradient; this is what keeps that from reaching the reducer.
    """
    for extra_kwargs in ({}, {"fused_experts": True}):  # the freeze must not hang off the replacement
        model = _tiny_model()
        before = {name for name, param in model.named_parameters() if not param.requires_grad}
        policy = get_autopolicy(model)
        config = ShardConfig(enable_tensor_parallelism=False, extra_kwargs=extra_kwargs)
        sharded = ShardFormer(config).optimize(model, policy=policy)[0]

        # what the shard froze, so a parameter transformers builds frozen is not laid at the policy's door
        frozen = {name for name, param in sharded.named_parameters() if not param.requires_grad} - before
        indexers = {name for name, _ in sharded.named_parameters() if is_qsa_indexer_param(name)}
        # both directions: a freeze that also caught a trainable parameter would stop it training in silence
        assert frozen == indexers, sorted(frozen ^ indexers)
        assert len(frozen) == 6, sorted(frozen)
        assert set(policy.frozen_by_policy["frozen"]) == frozen, policy.frozen_by_policy
        # sampled before the freeze, so the inventory says what the caller handed over
        assert policy.component_inventory["qsa_indexer"]["requires_grad_at_policy_time"] == "all"

    # a parameter the caller froze already is left alone and not claimed
    model = _tiny_model()
    mine = next(name for name, _ in model.named_parameters() if is_qsa_indexer_param(name))
    model.get_parameter(mine).requires_grad_(False)
    policy = get_autopolicy(model)
    ShardFormer(ShardConfig(enable_tensor_parallelism=False)).optimize(model, policy=policy)
    assert mine not in policy.frozen_by_policy["frozen"]
    assert len(policy.frozen_by_policy["frozen"]) == 5, policy.frozen_by_policy


def test_the_expert_replacement_record_says_what_was_done():
    """``expert_replacement`` is what a run reads to check rather than assume, so it is read here."""
    native = _policy_with()
    native.module_policy()
    assert native.expert_replacement["installed"] is False
    assert native.expert_replacement["ep_size"] == 1
    assert "native experts kept" in native.expert_replacement["why"]

    fused = _policy_with(extra_kwargs={"fused_experts": True})
    fused.module_policy()
    assert fused.expert_replacement["installed"] is True
    assert fused.expert_replacement["ep_size"] == 1
    assert "fused_experts opt-in" in fused.expert_replacement["why"]


def test_the_default_stays_native_and_the_opt_in_replaces_the_experts():
    """The default gives back the modules and weights transformers built, with bit-identical outputs, and
    only the QSA indexer's ``requires_grad`` differs; ``fused_experts: True`` replaces the experts of every
    sparse block and no other module."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextExperts,
        Qwen4MoeTextMLP,
        Qwen4MoeTextSparseMoeBlock,
        Qwen4MoeTextTopKRouter,
    )

    from colossalai.moe import EPMoELayer

    def count(model, cls):
        return sum(isinstance(module, cls) for module in model.modules())

    model = _tiny_model()
    expected = copy.deepcopy(model)
    native = _shard(model)  # no extra_kwargs at all: what a caller gets without asking for anything

    for layer in native.model.layers:
        assert isinstance(layer.mlp, Qwen4MoeTextSparseMoeBlock)
        assert isinstance(layer.mlp.experts, Qwen4MoeTextExperts)
        # the router keeps its class: the router-logits recorder is keyed on it
        assert isinstance(layer.mlp.gate, Qwen4MoeTextTopKRouter)
    assert count(native, EPMoELayer) == 0, "the default must leave the native implementation in place"
    assert count(native, Qwen4MoeTextExperts) == LAYERS

    ids = _ids()
    with torch.no_grad():
        assert torch.equal(native(input_ids=ids).logits, expected(input_ids=ids).logits)

    fresh = _tiny_model()
    # the Parameter objects must survive the replacement: an optimizer built before sharding owns these, and
    # the plugins only prune parameters from an optimizer, never add them back
    native_params = {name: param for name, param in fresh.named_parameters() if ".experts." in name}
    fused = _shard(fresh, fused_experts=True)

    assert count(fused, EPMoELayer) == LAYERS, "one sparse block per layer, so one replacement per layer"
    assert count(fused, Qwen4MoeTextExperts) == 0
    # and what must not be touched
    assert count(fused, Qwen4MoeTextTopKRouter) == count(native, Qwen4MoeTextTopKRouter) == LAYERS
    assert count(fused, Qwen4MoeTextMLP) == count(native, Qwen4MoeTextMLP) == LAYERS

    for module in fused.modules():
        if isinstance(module, EPMoELayer):
            assert module.ep_size == 1, "a sharded layer would give each data-parallel rank different experts"
            assert module.num_local_experts == NUM_EXPERTS

    for name, param in fused.named_parameters():
        if ".experts." in name:
            assert param is native_params[name], f"{name} is a new Parameter; an optimizer would lose the experts"
    assert {name for name, _ in fused.named_parameters()} == {name for name, _ in _tiny_model().named_parameters()}


def test_the_expert_backend_is_chosen_by_running_the_kernel():
    """The chooser's own criterion, given a kernel that is importable and does not work.

    ``GroupedMMExperts`` gates on ``hasattr(torch, "_grouped_mm")``, true on any torch >= 2.8 whatever the
    device implements, so a chooser that trusts the gate is indistinguishable from a correct one on a machine
    where the kernel happens to work. Above one rank this replacement is mandatory, so the failure would have
    no opt-out.
    """
    import warnings
    from unittest.mock import patch

    from colossalai.shardformer.modeling.qwen4_moe import _EXPERT_BACKENDS, _backend_for

    if not hasattr(torch, "_grouped_mm"):
        pytest.skip("this torch has no torch._grouped_mm, so there is no grouped path to break")

    def explode(*args, **kwargs):
        raise NotImplementedError("pretend this device has no grouped matmul")

    saved = dict(_EXPERT_BACKENDS)
    _EXPERT_BACKENDS.clear()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with patch.object(torch, "_grouped_mm", explode):
                chosen = _backend_for(torch.device("cpu"), torch.float32)
        assert type(chosen).__name__ == "ReferenceExperts", type(chosen).__name__
        assert any("fall back to the per-expert loop" in str(e.message) for e in caught), [
            str(e.message) for e in caught
        ]

        # and the fallback has to compute: a chooser that returns something unusable is not a fallback
        _EXPERT_BACKENDS.clear()
        fused = _shard(_tiny_model(), fused_experts=True)
        ids = _ids()
        with patch.object(torch, "_grouped_mm", explode):
            out = fused(input_ids=ids, labels=ids)
        assert torch.isfinite(out.loss), out.loss
    finally:
        _EXPERT_BACKENDS.clear()
        _EXPERT_BACKENDS.update(saved)


def test_the_backend_is_undecided_until_the_first_call():
    """ShardFormer runs while the model is still on the host, so the device cannot be read at replacement."""
    from colossalai.moe import EPMoELayer

    fused = _shard(_tiny_model(), fused_experts=True)
    layers = [m for m in fused.modules() if isinstance(m, EPMoELayer)]
    assert layers
    for layer in layers:
        assert layer.experts.backend is None, f"a backend was chosen at replacement time: {layer.experts!r}"
    ids = _ids()
    fused(input_ids=ids, labels=ids)
    for layer in layers:
        assert layer.experts.backend is not None, "the first call did not choose a backend"


def _unset_ep_group_is_one_rank(rank, world_size, port):
    colossalai.launch(rank=rank, world_size=world_size, port=port, host="localhost", seed=42, backend="gloo")
    try:
        from colossalai.moe import EPMoELayer
        from colossalai.shardformer.policies.qwen4_moe import _ep_group_size

        # fused_experts, so a layer is actually installed: without it nothing is replaced at ep_size 1 and
        # every assertion below would pass over an empty list
        config = ShardConfig(enable_tensor_parallelism=False, extra_kwargs={"fused_experts": True})
        assert config.ep_group is None, config.ep_group
        # the policy must read an unset group the way ShardConfig does, not the way dist.get_world_size does
        assert _ep_group_size(config.ep_group) == 1, _ep_group_size(config.ep_group)
        sharded = ShardFormer(config).optimize(_tiny_model(num_experts=4))[0]
        installed = [m for m in sharded.modules() if isinstance(m, EPMoELayer)]
        assert len(installed) == LAYERS, f"{len(installed)} layers installed, expected {LAYERS}"
        for layer in installed:
            # this is where _local_ep_group earns its place: the layer would otherwise resolve None to
            # dist.group.WORLD and hold half the experts on each rank
            assert layer.ep_size == 1, f"ep_size={layer.ep_size} with no ep_group: the experts were split"
            assert layer.num_local_experts == 4, layer.num_local_experts
    finally:
        destroy_worker_process_group()


def test_an_unset_ep_group_does_not_silently_shard_the_experts():
    """Two ranks with no ep_group must stay data parallel.

    ``dist.get_world_size(None)`` is the whole world and ``EPMoELayer`` resolves ``None`` to
    ``dist.group.WORLD``, so reading an unset group as the default one would shard the experts over the
    data-parallel group and reduce their gradients there -- a wrong answer, with nothing raised.
    """
    spawn(_unset_ep_group_is_one_rank, 2)


def test_model_zoo_entries_do_not_leak_into_the_qwen3_families():
    from tests.kit.model_zoo import model_zoo

    entries = model_zoo.get_sub_registry("transformers_qwen4_moe")
    assert set(entries) == ZOO_ENTRIES
    assert all(name.startswith("transformers_qwen4_moe") for name in entries)

    # get_sub_registry matches by substring. "transformers_qwen3..." cannot match "transformers_qwen4...",
    # which is asserted rather than reasoned about, because the names are one character apart.
    for selector, exclude in (
        ("transformers_qwen3", ["transformers_qwen3_moe", "transformers_qwen3_5"]),
        ("transformers_qwen3_5", "transformers_qwen3_5_moe"),
    ):
        assert all("qwen4" not in name for name in model_zoo.get_sub_registry(selector, exclude=exclude))


@pytest.mark.parametrize("shape", list(SHAPES), ids=list(SHAPES))
def test_forward_backward_at_every_shape(shape):
    """Every shape builds, runs and reaches every parameter the QSA indexer does not own."""
    spec = SHAPES[shape]
    model = _tiny_model(
        linear_num_value_heads=2 * spec["ratio"],
        num_experts=spec["experts"],
        num_experts_per_tok=spec["top_k"],
        hc_count=spec["hc_count"],
        ple_layer_ids=[1] if spec["ple"] else [],
    )
    fused = _shard(model, fused_experts=True)
    ids = _ids()
    out = fused(input_ids=ids, labels=ids)
    assert torch.isfinite(out.loss), out.loss
    out.loss.backward()
    missing = sorted(
        name for name, param in fused.named_parameters() if param.grad is None and not is_qsa_indexer_param(name)
    )
    assert not missing, missing


def test_routing_reaches_the_expert_gradients_and_the_aux_loss():
    """The router is differentiable and its logits reach the auxiliary loss. A zero gradient here is quiet:
    routing would be frozen while the loss kept falling, because the experts train regardless."""
    model = _tiny_model(output_router_logits=True)
    fused = _shard(model, fused_experts=True)
    ids = _ids()
    out = fused(input_ids=ids, labels=ids)
    assert out.router_logits is not None and len(out.router_logits) == LAYERS
    out.loss.backward()

    routers = [(n, p) for n, p in fused.named_parameters() if n.endswith("mlp.gate.weight")]
    assert len(routers) == LAYERS
    for name, param in routers:
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        assert param.grad.abs().sum() > 0, f"{name} has an all-zero gradient; routing is not training"
    # the stacked expert tensors: non-zero as soon as any one expert of that layer was routed
    experts = [(n, p) for n, p in fused.named_parameters() if "mlp.experts" in n]
    assert len(experts) == 2 * LAYERS
    for name, param in experts:
        assert param.grad is not None and param.grad.abs().sum() > 0, name


def test_the_kernel_dispatch_is_opaque_to_introspection():
    """Why this file has no unwrapping fixture, pinned so the reason cannot go stale.

    The Qwen3.5-MoE file unwraps three ``functools.wraps`` wrappers to hold its CPU half on the reference
    bodies, and asserts each really was one, because ``inspect.unwrap`` on a non-wrapper is a silent no-op.
    None of these four is such a wrapper, so that fixture cannot be carried over here.
    """
    import inspect

    from transformers.models.qwen4_moe import modeling_qwen4_moe as mod

    for name in (
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
        "causal_conv1d_fn",
        "causal_conv1d_update",
    ):
        assert hasattr(mod, name), f"{name} is gone from the modeling module"
        body = getattr(mod, name)
        assert inspect.unwrap(body) is body, (
            f"{name} is now unwrappable, so the Qwen3.5-MoE reference fixture would work here and this "
            "file should use it rather than relying on the hub fallback's device check"
        )


def _install_ep_experts(rank, world_size, port):
    colossalai.launch(rank=rank, world_size=world_size, port=port, host="localhost", seed=42, backend="gloo")
    try:
        from colossalai.moe import EPMoELayer
        from colossalai.tensor.moe_tensor.api import (
            get_ep_group,
            get_ep_size,
            get_expert_grad_scale,
            is_moe_tensor,
            is_moe_tensor_ep_fused,
        )

        total = world_size * 2
        # the same seed, so this is the unsharded tensor each rank's slice has to match
        reference = _tiny_model(num_experts=total)
        model = _tiny_model(num_experts=total)
        policy = get_autopolicy(model)
        config = ShardConfig(enable_tensor_parallelism=False, ep_group=dist.group.WORLD)
        sharded = ShardFormer(config).optimize(model, policy=policy)[0]
        installed = [m for m in sharded.modules() if isinstance(m, EPMoELayer)]
        # no extra_kwargs at all: above one rank the replacement is required, not opt-in, so it has to be
        # installed without anyone asking. This is the inverse of the Qwen3.5-MoE test, where it raises.
        assert len(installed) == LAYERS, f"{len(installed)} EP layers, expected {LAYERS}"
        for layer in installed:
            assert layer.ep_size == world_size, layer.ep_size
            assert layer.num_local_experts == 2, layer.num_local_experts

        # the three tags, each of which missing is a wrong number or a wrong file rather than a crash: the
        # wrong reduction group, gradients ep_size times too large, or a save that gathers nobody else's
        for layer in installed:
            for param in (layer.gate_up_proj, layer.down_proj):
                assert is_moe_tensor(param)
                assert get_ep_group(param) is dist.group.WORLD
                assert get_ep_size(param) == world_size
                assert get_expert_grad_scale(param) is layer.expert_grad_scale
                assert is_moe_tensor_ep_fused(param)

        # and the table is not, which is discriminating only here: at one rank nothing is tagged at all
        table = [(n, p) for n, p in sharded.named_parameters() if "ngram" in n]
        assert table, "no n-gram parameters; the PLE axis is off in this config"
        for name, param in table:
            assert not is_moe_tensor(param), f"{name} is tagged as an expert tensor"

        # the right slice, not just the right count: both ranks holding experts 0 and 1 passes a count
        low = rank * 2
        for index, layer in enumerate(installed):
            want = reference.model.layers[index].mlp.experts
            assert torch.equal(layer.gate_up_proj, want.gate_up_proj[low : low + 2]), f"layer {index} gate_up"
            assert torch.equal(layer.down_proj, want.down_proj[low : low + 2]), f"layer {index} down"

        record = policy.expert_replacement
        assert record["installed"] is True and record["ep_size"] == world_size, record
        assert "expert parallelism" in record["why"], record
    finally:
        destroy_worker_process_group()


def test_a_real_two_rank_ep_group_installs_the_sharded_experts():
    """Two ranks, not one: at one rank the layer is opt-in and the sharding is a no-op."""
    spawn(_install_ep_experts, 2)


# ------------------------------------------------- the data-parallel arms, on a device


def _booster(plugin_name):
    if plugin_name == "ddp":
        # TorchDDPPlugin does not control precision: BF16 goes on the Booster, parameters stay FP32
        return Booster(plugin=TorchDDPPlugin(), mixed_precision="bf16")
    return Booster(
        plugin=LowLevelZeroPlugin(
            stage=int(plugin_name[-1]),
            precision="bf16",
            cpu_offload=True,
            overlap_communication=False,
            max_norm=1.0,
        )
    )


def _snapshot(model):
    # float32 on the host: torch.equal refuses a dtype mismatch, and widening bf16 is exact
    return {k: v.detach().to("cpu", torch.float32).clone() for k, v in model.unwrap().state_dict().items()}


def _build(shape, plugin_name, fused=True):
    model = tiny_qwen4_moe_condgen_shape(shape)
    # always explicit, never {}: the fused experts are opt-in, so {} would hand the fused arm the native path
    # under the fused arm's name
    model, _ = ShardFormer(
        ShardConfig(enable_tensor_parallelism=False, extra_kwargs={"fused_experts": fused})
    ).optimize(model)
    from colossalai.moe import EPMoELayer

    installed = [module for module in model.modules() if isinstance(module, EPMoELayer)]
    assert len(installed) == (LAYERS if fused else 0), f"fused={fused} gave {len(installed)} grouped layers"
    for module in installed:
        # the one way this arm could pass while measuring expert parallelism instead: each rank would hold a
        # slice of the experts under the same name and DDP would average unrelated experts
        assert module.ep_size == 1, f"ep_size={module.ep_size} on a data-parallel arm"
    freeze_vision_tower(model)
    frozen = sum(1 for name, param in model.named_parameters() if is_vision_param(name) and not param.requires_grad)
    assert frozen == VISION_PARAMS, f"{frozen} vision parameters frozen, expected {VISION_PARAMS}"
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    booster = _booster(plugin_name)
    model, optimizer, _, _, _ = booster.boost(model=model, optimizer=optimizer)
    return booster, model, optimizer


def _batch():
    return {k: v.to(get_accelerator().get_current_device()) for k, v in qwen4_moe_data().items()}


def _steps(booster, model, optimizer, batch, count=STEPS):
    for step in range(count):
        optimizer.zero_grad()
        loss = model(**batch).loss
        assert torch.isfinite(loss), f"step {step}: loss is {loss}"
        booster.backward(loss, optimizer)
        optimizer.step()


def _train_and_check(shape, plugin_name, fused=True):
    booster, model, optimizer = _build(shape, plugin_name, fused)
    batch = _batch()
    before = _snapshot(model)
    _steps(booster, model, optimizer, batch)
    after = _snapshot(model)

    assert before.keys() == after.keys()
    nonfinite = [name for name, value in after.items() if not torch.isfinite(value).all()]
    assert not nonfinite, nonfinite

    changed = [name for name, value in after.items() if not torch.equal(before[name], value)]
    assert changed, f"no parameter changed in {STEPS} steps"
    assert any(".mlp.experts." in name for name in changed), "no expert parameter was trained"
    # the frozen tower must not move, and the indexer cannot: both would be a wrong answer rather than noise
    assert not [n for n in changed if is_vision_param(n)], "the frozen vision tower moved"
    assert not [n for n in changed if is_qsa_indexer_param(n)], "the gradientless indexer moved"


# colossalai.testing.parameterize, not pytest's: it expands inside the spawned process, so the matrix costs
# one distributed initialisation instead of one per configuration.
@parameterize("plugin_name", PLUGINS)
@parameterize("shape", list(SHAPES))
def _check_training_matrix(shape, plugin_name):
    label = f"shape={shape} plugin={plugin_name}"
    try:
        _train_and_check(shape, plugin_name)
    except Exception as exc:
        exc.add_note(f"configuration: {label}")
        raise
    if dist.get_rank() == 0:
        print(f"  ok  {label}", flush=True)
    get_accelerator().empty_cache()


def _run_matrix(rank, world_size, port):
    colossalai.launch(rank=rank, world_size=world_size, port=port, host="localhost", seed=42)
    try:
        _check_training_matrix()
    finally:
        get_accelerator().empty_cache()
        destroy_worker_process_group()


@pytest.mark.skipif(FEWER_THAN_TWO_DEVICES, reason="requires two allocated devices")
@pytest.mark.parametrize("world_size", [1, 2])
def test_qwen4_moe_training(world_size):
    spawn(_run_matrix, world_size)


# PLUGINS, not a literal subset: the two lists would otherwise drift
@parameterize("plugin_name", PLUGINS)
def _check_native_experts(plugin_name):
    try:
        _train_and_check("r2_e8_top2_hc4", plugin_name, fused=False)
    except Exception as exc:
        exc.add_note(f"configuration: native experts plugin={plugin_name}")
        raise
    if dist.get_rank() == 0:
        print(f"  ok  native experts plugin={plugin_name}", flush=True)
    get_accelerator().empty_cache()


def _run_native(rank, world_size, port):
    colossalai.launch(rank=rank, world_size=world_size, port=port, host="localhost", seed=42)
    try:
        _check_native_experts()
    finally:
        get_accelerator().empty_cache()
        destroy_worker_process_group()


@pytest.mark.skipif(FEWER_THAN_TWO_DEVICES, reason="requires two allocated devices")
@pytest.mark.parametrize("world_size", [1, 2])
def test_qwen4_moe_native_experts_training(world_size):
    spawn(_run_native, world_size)
