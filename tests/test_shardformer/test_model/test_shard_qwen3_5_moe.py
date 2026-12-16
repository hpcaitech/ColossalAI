"""Qwen3.5-MoE ShardFormer policy, and its data-parallel arms.

The trunk is the dense family's, so what is specific to this family is the MLP: every layer is a sparse top-k
block over stacked experts, and there is no dense fallback. Three checks below exist only because of that --
the routed-expert gradient support, the router logits reaching the auxiliary loss, and the refusal of expert
parallelism, which with no expert replacement installed would otherwise leave every rank holding every expert
and finish the run with a wrong result rather than an error.

This policy replaces nothing by default: ``fused_experts: True`` opts in to one replacement per sparse block,
the experts becoming the shared grouped-matmul layer. So the device matrix runs the opt-in and a smaller arm
runs the default, and every ``_build`` passes the flag explicitly -- an empty ``extra_kwargs`` would have
given the fused arm the native path under the fused arm's name.

The CPU half builds its tiny config in this file rather than taking it from the model_zoo, so it pins the
policy on its own. The device arms train in BF16 by opposite routes: ZeRO keeps a BF16 working copy with FP32
masters, DDP keeps FP32 parameters and casts only the computation. They run the shipped
``Qwen3_5MoeForConditionalGeneration``, the class every published tier declares, with its vision tower frozen
rather than deleted: a text-only batch never reaches the tower, and ``TorchDDPPlugin`` leaves
``find_unused_parameters`` False, so a trainable tower would leave its bucket waiting for a hook that never
fires.
"""

import copy
import inspect
import types

import pytest
import torch
import torch.distributed as dist

import colossalai
from colossalai._compat import is_transformers_v5
from colossalai.accelerator import get_accelerator
from colossalai.booster import Booster
from colossalai.booster.plugin import LowLevelZeroPlugin, TorchDDPPlugin
from colossalai.lazy import LazyInitContext
from colossalai.shardformer import ShardConfig, ShardFormer
from colossalai.shardformer.policies.auto_policy import get_autopolicy
from colossalai.testing import parameterize, spawn
from tests.kit.model_zoo.transformers.qwen3_5 import freeze_vision_tower, is_vision_param
from tests.kit.model_zoo.transformers.qwen3_5_moe import SHAPES, qwen3_5_moe_data, tiny_qwen3_5_moe_condgen_shape
from tests.kit.numerics.scenarios._distributed import destroy_worker_process_group

pytestmark = pytest.mark.skipif(not is_transformers_v5(), reason="Qwen3.5-MoE sharding needs transformers v5")

VOCAB = 64
# the CPU default, smaller than the zoo's: four experts over top-2 still routes a strict subset
NUM_EXPERTS = 4
TOP_K = 2
# equality, not a subset: a subset lets an entry disappear while this file still passes
ZOO_ENTRIES = {
    "transformers_qwen3_5_moe_for_causal_lm",
    "transformers_qwen3_5_moe_ratio4_for_causal_lm",
    "transformers_qwen3_5_moe_ratio4_top3_for_causal_lm",
    "transformers_qwen3_5_moe_ratio8_top3_for_causal_lm",
    "transformers_qwen3_5_moe_for_conditional_generation",
}
# the TINY_VISION tower plus its merger, pinned so deleting the tower fails instead of passing
VISION_PARAMS = 33
# the symbols the fixture unwraps, and whether each is a functools.wraps wrapper at the pinned transformers:
# inspect.unwrap on a non-wrapper is a silent no-op, so the fixture could stop working and the tests still pass
WRAPPED = {"torch_chunk_gated_delta_rule": True, "torch_recurrent_gated_delta_rule": True, "causal_conv1d_fn": True}

STEPS = 3
# the ZeRO arms snapshot a BF16 working copy, so a step must outrun BF16's resolution
LR = 1e-2
PLUGINS = ["ddp", "zero1", "zero2"]
# ``device_count`` raises on the CPU accelerator, so the name is read first and short-circuits
FEWER_THAN_TWO_DEVICES = get_accelerator().name == "cpu" or get_accelerator().device_count() < 2


# ---------------------------------------------------------------- the policy, on CPU


@pytest.fixture
def reference_gated_delta_rule(monkeypatch):
    """Unwrap fla's dispatch so a CPU tensor stays on the torch path.

    Requested by name rather than autouse: the device half has that kernel itself under test, and
    use_kernel_func_from_hub_with_fallback resolves it at import time with no device check.
    """
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as mod

    changed = {}
    for name in WRAPPED:
        body = getattr(mod, name)
        unwrapped = inspect.unwrap(body)
        changed[name] = unwrapped is not body
        monkeypatch.setattr(mod, name, unwrapped)
    assert changed == WRAPPED, (
        f"unwrapping changed {changed}, expected {WRAPPED}; a symbol that is no longer a functools.wraps "
        "wrapper makes this fixture a no-op and these tests stop being reference-path tests"
    )


def _tiny_config(**overrides):
    from transformers import Qwen3_5MoeTextConfig

    defaults = dict(
        vocab_size=VOCAB,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=256,  # the mRoPE sections [11, 11, 10] index rotary_dim / 2 of it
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
        full_attention_interval=2,  # over 4 layers: [linear, full, linear, full]
    )
    defaults.update(overrides)
    return Qwen3_5MoeTextConfig(**defaults)


def _tiny_model(seed: int = 0, **overrides):
    from transformers import Qwen3_5MoeForCausalLM

    torch.manual_seed(seed)
    return Qwen3_5MoeForCausalLM(_tiny_config(**overrides)).float()


def _ids(batch: int = 2, length: int = 8):
    return torch.randint(1, VOCAB, (batch, length), generator=torch.Generator().manual_seed(1))


def test_policy_dispatch():
    from transformers import Qwen3_5MoeTextModel

    from tests.kit.model_zoo.transformers.qwen3_5_moe import tiny_qwen3_5_moe_for_conditional_generation

    model = _tiny_model()
    policy = get_autopolicy(model)
    assert type(policy).__name__ == "Qwen3_5MoeForCausalLMPolicy"
    assert type(get_autopolicy(Qwen3_5MoeTextModel(model.config))).__name__ == "Qwen3_5MoeTextModelPolicy"
    # the shipped class, which every published tier declares, so its key is the one that matters
    assert (
        type(get_autopolicy(tiny_qwen3_5_moe_for_conditional_generation())).__name__
        == "Qwen3_5MoeForConditionalGenerationPolicy"
    )
    # sharder.py also accepts _{file}_tf4 / _tf5; this family has no version-split siblings
    assert type(policy).__module__ == "colossalai.shardformer.policies.qwen3_5_moe"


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
    # the baseline has to pass, or every refusal below could be the same unrelated failure. The fused experts
    # are opt-in, so the empty policy is what the default gives and both sides are pinned here.
    assert _policy_with().module_policy() == {}
    assert _policy_with(extra_kwargs={"fused_experts": True}).module_policy(), "the opt-in must install them"

    with pytest.raises(NotImplementedError, match="TP=1 and no pipeline only"):
        _policy_with(_tensor_parallel_size=2)
    with pytest.raises(NotImplementedError, match="TP=1 and no pipeline only"):
        _policy_with(enable_sequence_parallelism=True)
    with pytest.raises(NotImplementedError, match="TP=1 and no pipeline only"):
        _policy_with(pipeline_stage_manager=object())
    for flag in ("enable_flash_attention", "enable_fused_normalization", "enable_jit_fused", "fp8_communication"):
        # this phrase, not "silently ignored": that one is also in the extra_kwargs refusal, so it would pass
        # for the wrong reason
        with pytest.raises(NotImplementedError, match="has no replacement for"):
            _policy_with(**{flag: True})
    with pytest.raises(NotImplementedError, match="gradient_checkpoint_config"):
        _policy_with(gradient_checkpoint_config=object())
    # a key nobody reads is how asking for the fused path and not getting it stays silent
    with pytest.raises(NotImplementedError, match="fused_experts"):
        _policy_with(extra_kwargs={"fused_expert": True})  # the typo


def test_a_wide_ep_group_is_refused_and_a_one_rank_group_is_used_as_given():
    """A group of more than one rank must raise; a one-rank group must be taken as handed over.

    Accepting a wide group would not be a no-op: each rank would keep every expert, the step would
    complete, and the result would be wrong with nothing raised. A one-rank group is what
    ``MoeHybridParallelPlugin(ep_size=1)`` gives, and using it rather than building our own is what puts
    that plugin and the plain data-parallel ones at the same place.
    """
    # a sentinel, not a real ProcessGroup: a single-process test has none to give. Its size cannot be read, and
    # the policy refuses what it cannot confirm to be one rank rather than assuming
    with pytest.raises(NotImplementedError, match="no expert-parallel replacement"):
        _policy_with(ep_group=object())

    # and module_policy must not grow an ep branch behind the refusal's back: what it returns has to be the same
    # whether or not a group is set, so the raise above is the only way an ep_group can reach this policy
    policy = _policy_with()
    without_group = policy.module_policy()
    policy.shard_config.ep_group = object()
    with_group = policy.module_policy()
    assert with_group.keys() == without_group.keys(), (list(with_group), list(without_group))
    for key in without_group:
        before = [sub.suffix for sub in (without_group[key].sub_module_replacement or [])]
        after = [sub.suffix for sub in (with_group[key].sub_module_replacement or [])]
        assert before == after == ["mlp.experts"], (before, after)

    from colossalai.moe import EPMoELayer
    from colossalai.shardformer.modeling.qwen3_5_moe import Qwen3_5MoeFusedExperts

    # a sentinel rather than a real group: one process has none, and the layer only records what it is given
    sentinel = object()
    native = _tiny_model().model.layers[0].mlp.experts
    layer = Qwen3_5MoeFusedExperts.from_native_module(native, ep_group=sentinel)
    assert isinstance(layer, EPMoELayer)
    assert layer.ep_group is sentinel, "the caller's group was dropped and a new one built in its place"
    assert layer.ep_size == 1 and layer.num_local_experts == NUM_EXPERTS


def test_model_zoo_entries_do_not_leak_into_qwen3():
    from tests.kit.model_zoo import model_zoo

    entries = model_zoo.get_sub_registry("transformers_qwen3_5_moe")
    assert set(entries) == ZOO_ENTRIES
    assert all(name.startswith("transformers_qwen3_5_moe") for name in entries)

    # get_sub_registry matches by substring, so "transformers_qwen3" and "transformers_qwen3_5" match these
    # names too; both selectors in the tree already exclude them
    dense_entries = model_zoo.get_sub_registry(
        "transformers_qwen3", exclude=["transformers_qwen3_moe", "transformers_qwen3_5"]
    )
    assert all("qwen3_5" not in name for name in dense_entries)
    qwen3_5_entries = model_zoo.get_sub_registry("transformers_qwen3_5", exclude="transformers_qwen3_5_moe")
    assert all("moe" not in name for name in qwen3_5_entries)


def test_the_default_stays_native_and_the_opt_in_replaces_the_experts(reference_gated_delta_rule):
    """The default gives back the model transformers built, bit for bit; ``fused_experts: True`` replaces
    the experts of every sparse block and nothing else.

    The default is the leg every numerics comparison is measured against: if it quietly replaced something,
    the comparison would be between two replacements and would not notice.
    """
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeAttention,
        Qwen3_5MoeExperts,
        Qwen3_5MoeGatedDeltaNet,
        Qwen3_5MoeMLP,
        Qwen3_5MoeRMSNorm,
        Qwen3_5MoeSparseMoeBlock,
        Qwen3_5MoeTopKRouter,
    )

    from colossalai.moe import EPMoELayer

    def count(model, cls):
        return sum(isinstance(module, cls) for module in model.modules())

    model = _tiny_model()
    expected = copy.deepcopy(model)
    native = _shard(model)  # no extra_kwargs at all: this is what a caller gets without asking for anything

    layers = native.model.layers
    assert isinstance(layers[0].linear_attn, Qwen3_5MoeGatedDeltaNet) and not hasattr(layers[0], "self_attn")
    assert isinstance(layers[1].self_attn, Qwen3_5MoeAttention) and not hasattr(layers[1], "linear_attn")
    # Qwen3.5 norms are unit-offset (zeros-init, normed * (1 + weight)): a qwen3 norm carried over is wrong
    assert isinstance(layers[0].input_layernorm, Qwen3_5MoeRMSNorm)
    for layer in layers:
        assert isinstance(layer.mlp, Qwen3_5MoeSparseMoeBlock)
        assert isinstance(layer.mlp.experts, Qwen3_5MoeExperts)
        # the router keeps its class: the router-logits recorder is keyed on it
        assert isinstance(layer.mlp.gate, Qwen3_5MoeTopKRouter)
    assert count(native, EPMoELayer) == 0, "the default must leave the native implementation in place"
    assert count(native, Qwen3_5MoeExperts) == 4

    ids = _ids()
    with torch.no_grad():
        assert torch.equal(native(input_ids=ids).logits, expected(input_ids=ids).logits)

    fresh = _tiny_model()
    # the Parameter objects must survive the replacement: an optimizer built before sharding owns these, and
    # the plugins only prune parameters from an optimizer, never add them back
    native_params = {name: param for name, param in fresh.named_parameters() if ".experts." in name}
    fused = _shard(fresh, fused_experts=True)

    assert count(fused, EPMoELayer) == 4, "one sparse block per layer, so one replacement per layer"
    assert count(fused, Qwen3_5MoeExperts) == 0
    # and what must not be touched: the router carries the logits to the auxiliary loss through an
    # OutputRecorder keyed on its class, and the shared expert is a dense MLP every token takes
    assert count(fused, Qwen3_5MoeTopKRouter) == count(native, Qwen3_5MoeTopKRouter) == 4
    assert count(fused, Qwen3_5MoeMLP) == count(native, Qwen3_5MoeMLP) == 4

    for module in fused.modules():
        if isinstance(module, EPMoELayer):
            assert module.ep_size == 1, "a sharded layer would give each data-parallel rank different experts"
            assert module.num_local_experts == NUM_EXPERTS

    for name, param in fused.named_parameters():
        if ".experts." in name:
            assert param is native_params[name], f"{name} is a new Parameter; an optimizer would lose the experts"
    assert {name for name, _ in fused.named_parameters()} == {name for name, _ in _tiny_model().named_parameters()}


# the four shipped shapes. The head ratio and the router shape are independent in the real tiers, and the
# shape list comes from the zoo so the two cannot drift; the config itself is this file's own.
@pytest.mark.parametrize("shape", list(SHAPES), ids=list(SHAPES))
def test_forward_backward_reaches_every_parameter(shape, reference_gated_delta_rule):
    spec = SHAPES[shape]
    model = _tiny_model(
        linear_num_value_heads=2 * spec["ratio"], num_experts=spec["experts"], num_experts_per_tok=spec["top_k"]
    )
    config = model.config

    assert set(config.layer_types) == {"linear_attention", "full_attention"}
    assert config.linear_num_value_heads // config.linear_num_key_heads == spec["ratio"]
    assert config.num_experts_per_tok < config.num_experts

    ids = _ids()
    model(input_ids=ids, labels=ids).loss.backward()

    missing = [name for name, param in model.named_parameters() if param.grad is None]
    assert not missing, missing
    nonfinite = [name for name, param in model.named_parameters() if not torch.isfinite(param.grad).all()]
    assert not nonfinite, nonfinite


def test_routing_reaches_the_expert_gradients_and_the_aux_loss(reference_gated_delta_rule):
    """The experts with a non-zero gradient must be exactly the experts the router selected.

    The obvious check is a tautology: the experts of a layer are two stacked tensors, so a non-zero
    gradient on the tensor is true as soon as any one expert was routed. The statement has to be made
    along the expert axis, and the strict-subset assertion keeps the "unselected are zero" half from
    going vacuous if a config change ever made every expert reachable.
    """
    many, top_k, tokens = 32, 2, 4
    model = _tiny_model(num_experts=many, num_experts_per_tok=top_k)

    ids = torch.randint(1, VOCAB, (1, tokens), generator=torch.Generator().manual_seed(1))
    out = model(input_ids=ids, labels=ids, output_router_logits=True)
    out.loss.backward()

    assert len(out.router_logits) == model.config.num_hidden_layers
    for layer, (logits, block) in enumerate(zip(out.router_logits, model.model.layers)):
        # softmax is monotonic, so the top-k of the logits selects the experts the model selected
        selected = set(torch.topk(logits.float(), top_k, dim=-1).indices.flatten().tolist())
        assert 0 < len(selected) < many, (
            f"layer {layer} routed to {len(selected)} of {many} experts; this test needs a strict subset or "
            "the zero-gradient half of the check is vacuous"
        )
        for param_name in ("gate_up_proj", "down_proj"):
            grad = getattr(block.mlp.experts, param_name).grad
            assert grad is not None, f"layer {layer} {param_name} received no gradient at all"
            assert grad.shape[0] == many, f"expected the expert axis first, got shape {tuple(grad.shape)}"
            # reduce every axis but the expert axis, so each expert is judged on its own slice
            per_expert = grad.reshape(many, -1)
            assert torch.isfinite(per_expert).all(), f"layer {layer} {param_name} has a non-finite gradient"
            # a NaN would make `!= 0` true and `> 0` false, so non-finite is ruled out first
            support = set(torch.nonzero(per_expert.abs().sum(dim=1) != 0.0).flatten().tolist())
            assert support == selected, (
                f"layer {layer} {param_name}: the router selected experts {sorted(selected)} but "
                f"{sorted(support)} received a gradient; "
                f"selected-but-dead {sorted(selected - support)}, "
                f"unselected-but-updated {sorted(support - selected)}"
            )

    # the router logits reach the auxiliary loss: the recorder is keyed on the router class, so a
    # replacement that broke it would zero this term rather than fail
    for logits in out.router_logits:
        assert logits.shape[-1] == many and torch.isfinite(logits).all()
    assert torch.isfinite(out.aux_loss) and out.aux_loss > 0


def test_text_only_path_carries_a_frozen_vision_tower(reference_gated_delta_rule):
    """The shipped class keeps its vision tower and freezes it, rather than deleting it.

    TINY_VISION passes deepstack_visual_indexes, which is not a declared field of the @strict
    Qwen3_5MoeVisionConfig: were it rejected, the construction below would raise before anything is checked.
    """
    from tests.kit.model_zoo.transformers.qwen3_5_moe import tiny_qwen3_5_moe_for_conditional_generation

    model = tiny_qwen3_5_moe_for_conditional_generation()
    # prepare_fn's contract: None means "keep this module", the freeze being in place
    assert freeze_vision_tower(model) is None

    # as a module, not merely as parameter names: get_submodule raises if the tower is gone
    tower = model.get_submodule("model.visual")
    assert sum(1 for _ in tower.parameters()) == VISION_PARAMS

    vision = [name for name, _ in model.named_parameters() if is_vision_param(name)]
    assert len(vision) == VISION_PARAMS, vision
    trainable_vision = [
        name for name, param in model.named_parameters() if is_vision_param(name) and param.requires_grad
    ]
    assert not trainable_vision, trainable_vision

    model(**qwen3_5_moe_data()).loss.backward()

    # without the freeze, a text-only batch leaves the trainable tower with no grad and this fires
    missing = [name for name, param in model.named_parameters() if param.requires_grad and param.grad is None]
    assert not missing, missing
    vision_with_grad = [
        name for name, param in model.named_parameters() if is_vision_param(name) and param.grad is not None
    ]
    assert not vision_with_grad, vision_with_grad


def _shard(model, **extra_kwargs):
    config = ShardConfig(enable_tensor_parallelism=False, extra_kwargs=extra_kwargs)
    return ShardFormer(config).optimize(model)[0]


def _amplify(model):
    """Give the router and the experts weights that matter.

    HF initialises the router at a tiny scale and the experts at 0.02, which leaves routing near-uniform and the
    expert contribution near zero: a comparison on that model would pass even if the experts were skipped.
    """
    torch.manual_seed(2)
    for name, param in model.named_parameters():
        if name.endswith("mlp.gate.weight"):
            param.data.normal_()
        elif name.endswith("experts.gate_up_proj"):
            param.data.normal_(std=model.config.hidden_size**-0.5)
        elif name.endswith("experts.down_proj"):
            param.data.normal_(std=model.config.moe_intermediate_size**-0.5)


def _blocks(dtype=torch.float64):
    """The first layer's sparse block twice from one set of weights: native, and with the fused layer installed."""
    model = _tiny_model()
    _amplify(model)
    native = copy.deepcopy(model.model.layers[0].mlp)
    fused = _shard(model, fused_experts=True).model.layers[0].mlp
    inputs = {"hidden_states": torch.randn(2, 8, model.config.hidden_size, generator=_gen(), dtype=dtype)}
    return native, fused, inputs


def _gen(seed: int = 3):
    return torch.Generator().manual_seed(seed)


def _refuse_a_wide_ep_group(rank, world_size, port):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        # the tensor-parallel size is pinned because ShardConfig resolves it from the world size, and this test
        # is about the expert group: without pinning it the run could fail on the wrong refusal
        with pytest.raises(NotImplementedError, match="more than one rank"):
            _policy_with(_tensor_parallel_size=1, ep_group=dist.group.WORLD)
    finally:
        destroy_worker_process_group()


def test_a_real_two_rank_ep_group_is_refused():
    """The refusal above hands over a sentinel, because one process owns no group. This one is the real thing.

    Gloo on CPU: what is under test is the policy's reading of the group's size, which no device takes part in.
    """
    spawn(_refuse_a_wide_ep_group, 2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_experts_match_the_native_block(dtype):
    """Block level, under the baseline-error rule of tests.kit.numerics.

    float64 native is the truth, native at ``dtype`` is the reference whose own error sets the allowance, and the
    block with the layer installed is the test. All three runs share the router and its input, so a difference
    here cannot be a routing flip -- only the order the expert matmuls are grouped in.
    """
    from unittest.mock import patch

    from colossalai.shardformer.modeling.qwen3_5_moe import _backend_for
    from tests.kit.numerics import assert_aligned, run_fwd_bwd

    native, fused, inputs = _blocks()
    # the branch comes from the chooser the code itself uses, not from hasattr: a torch whose _grouped_mm
    # exists but does not run here would otherwise take the else branch with nothing asserted
    backend = type(_backend_for(torch.device("cpu"), dtype)).__name__
    assert backend in {"GroupedMMExperts", "ReferenceExperts"}, backend
    print(f"    expert backend for cpu/{dtype}: {backend}", flush=True)

    truth = run_fwd_bwd(native, inputs, torch.float64, role="truth")
    ref = run_fwd_bwd(native, inputs, dtype, role="ref")
    if backend == "GroupedMMExperts":
        with patch.object(torch, "_grouped_mm", wraps=torch._grouped_mm) as grouped_mm:
            test = run_fwd_bwd(fused, inputs, dtype, role="test")
        assert grouped_mm.call_count > 0, "torch._grouped_mm was never called, so this measured the fallback"
    else:
        test = run_fwd_bwd(fused, inputs, dtype, role="test")
    assert_aligned(test, ref, truth)

    # the same comparison with one expert nudged has to fail, or the green run above proves nothing; once
    # is enough, so it rides on the float32 case
    if dtype is torch.float32:
        with torch.no_grad():
            fused.experts.gate_up_proj[0] += 0.05
        with pytest.raises(AssertionError):
            assert_aligned(run_fwd_bwd(fused, inputs, dtype, role="test"), ref, truth)


def test_the_expert_backend_falls_back_when_the_kernel_fails():
    """The chooser's own criterion, given a kernel that is importable and does not work.

    Without this the trial would be untested: a chooser that always answers ``GroupedMMExperts`` is
    indistinguishable from a correct one on a machine where the kernel happens to work, and the whole point of
    the trial is the machine where it does not.
    """
    import warnings
    from unittest.mock import patch

    from colossalai.shardformer.modeling.qwen3_5_moe import _EXPERT_BACKENDS, _backend_for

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
        assert any("fall back to the per-expert loop" in str(entry.message) for entry in caught), [
            str(entry.message) for entry in caught
        ]

        # and the fallback has to compute: a chooser that returns something unusable is not a fallback
        _EXPERT_BACKENDS.clear()
        _, fused, inputs = _blocks()
        with patch.object(torch, "_grouped_mm", explode):
            output = fused(inputs["hidden_states"].float())
        assert torch.isfinite(output).all(), "the per-expert fallback did not produce finite output"
    finally:
        _EXPERT_BACKENDS.clear()
        _EXPERT_BACKENDS.update(saved)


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


def _build(shape, plugin_name, checkpoint=False, lazy=False, fused=True):
    if lazy:
        with LazyInitContext(default_device=get_accelerator().get_current_device()):
            model = tiny_qwen3_5_moe_condgen_shape(shape)
    else:
        model = tiny_qwen3_5_moe_condgen_shape(shape)
    if checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if lazy:
        LazyInitContext.materialize(model)
    # the DP plugins do not call ShardFormer themselves. Always explicit, never {}: the fused experts are
    # opt-in, so {} would hand the fused arm the native path under the fused arm's name
    extra = {"fused_experts": fused}
    model, _ = ShardFormer(ShardConfig(enable_tensor_parallelism=False, extra_kwargs=extra)).optimize(model)
    from colossalai.moe import EPMoELayer

    installed = [module for module in model.modules() if isinstance(module, EPMoELayer)]
    expected = 4 if fused else 0
    assert len(installed) == expected, f"fused={fused} gave {len(installed)} grouped layers, expected {expected}"
    for module in installed:
        # the one way this arm could pass while measuring expert parallelism instead: each rank would hold a
        # slice of the experts under the same parameter name and DDP would average unrelated experts
        assert module.ep_size == 1, f"ep_size={module.ep_size} on a data-parallel arm"
    if dist.get_rank() == 0 and installed:
        # repr, not the class name: the backend is chosen on the first call, so this says "undecided" here.
        # Which one ran is told by the absence of the chooser's fallback warning in the same log.
        print(f"    fused experts installed: {len(installed)} layers, {installed[0].experts!r}", flush=True)
    # after materialisation: the freeze sets a flag on real parameters, not on lazy ones
    freeze_vision_tower(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    booster = _booster(plugin_name)
    model, optimizer, _, _, _ = booster.boost(model=model, optimizer=optimizer)
    return booster, model, optimizer


def _batch():
    return {k: v.to(get_accelerator().get_current_device()) for k, v in qwen3_5_moe_data().items()}


def _steps(booster, model, optimizer, batch, count=STEPS):
    for step in range(count):
        optimizer.zero_grad()
        loss = model(**batch).loss
        assert torch.isfinite(loss), f"step {step}: loss is {loss}"
        booster.backward(loss, optimizer)
        optimizer.step()


def _train_and_check(shape, plugin_name, checkpoint=False, lazy=False, fused=True):
    """``STEPS`` steps, then the per-layer-kind and per-expert assertions."""
    booster, model, optimizer = _build(shape, plugin_name, checkpoint, lazy, fused)
    batch = _batch()
    before = _snapshot(model)
    _steps(booster, model, optimizer, batch)
    after = _snapshot(model)

    assert before.keys() == after.keys()
    nonfinite = [name for name, value in after.items() if not torch.isfinite(value).all()]
    assert not nonfinite, nonfinite

    changed = [name for name, value in after.items() if not torch.equal(before[name], value)]
    assert changed, f"no parameter changed in {STEPS} steps"

    # a layer owns linear_attn or self_attn and never both, so a delta per kind is what shows the whole
    # interleaved stack moved; the experts are a third kind, which routing can starve on its own
    assert any("linear_attn" in name for name in changed), "no linear-attention parameter was trained"
    assert any("self_attn" in name for name in changed), "no full-attention parameter was trained"
    assert any(".mlp.experts." in name for name in changed), "no expert parameter was trained"

    # per expert, not per tensor: a layer's experts are one stacked [E, 2I, H], so "the tensor changed" is
    # true as soon as a single expert was routed and would read as "every expert trained"
    stacked = sorted(name for name in before if name.endswith("mlp.experts.gate_up_proj"))
    assert len(stacked) == 4, f"expected one stacked expert tensor per layer, found {stacked}"
    for name in stacked:
        num_experts = before[name].shape[0]
        moved = (after[name] - before[name]).reshape(num_experts, -1).abs().sum(dim=1) != 0.0
        assert moved.any(), f"{name}: none of its {num_experts} experts moved in {STEPS} steps"
        if dist.get_rank() == 0:
            print(f"    {name}: {int(moved.sum())}/{num_experts} experts updated", flush=True)

    # kept and frozen, not deleted: the tower is present, and a text-only batch leaves it alone
    assert [name for name in before if is_vision_param(name)], "the shipped class lost its vision tower"
    trained_vision = [name for name in changed if is_vision_param(name)]
    assert not trained_vision, trained_vision


# colossalai.testing.parameterize, not pytest's: it expands inside the spawned process, so the matrix costs
# one distributed initialisation instead of one per configuration.
@parameterize("ckpt_lazy", [(False, False), (True, True)])
@parameterize("plugin_name", PLUGINS)
@parameterize("shape", list(SHAPES))
def _check_training_matrix(shape, plugin_name, ckpt_lazy):
    checkpoint, lazy = ckpt_lazy
    label = f"shape={shape} plugin={plugin_name} checkpoint={checkpoint} lazy={lazy} fused=True"
    try:
        _train_and_check(shape, plugin_name, checkpoint=checkpoint, lazy=lazy)
    except Exception as exc:
        # one pytest item covers the whole matrix, so the failure has to name its own configuration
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
def test_qwen3_5_moe_training(world_size):
    """``fused_experts: True``, so the grouped expert layer is installed in every configuration.

    world_size 2 is the one that exercises the single-rank process group: without it the layer would read the
    world as its expert-parallel group and split the experts across the data-parallel ranks, which is a
    different computation that completes without an error.
    """
    spawn(_run_matrix, world_size)


# ------------------------------------------- the native default, on a device


# PLUGINS, not a literal subset: the two lists would otherwise drift
@parameterize("plugin_name", PLUGINS)
def _check_native_experts(plugin_name):
    """The same training with the default, so the native path is exercised on a device as well.

    One shape is enough: this pins that turning the replacement off still trains, not the shape axis.
    All three plugins, because at this shape the arm costs seconds and ZeRO-1 is the only one that pairs
    the ZeRO optimizer -- bf16 parameters, an fp32 master, CPU offload, gradient clipping -- with an
    all-reduce rather than a reduce-scatter.
    """
    label = f"native shape=r2_e8_top2 plugin={plugin_name}"
    try:
        _train_and_check("r2_e8_top2", plugin_name, fused=False)
    except Exception as exc:
        exc.add_note(f"configuration: {label}")
        raise
    if dist.get_rank() == 0:
        print(f"  ok  {label}", flush=True)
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
def test_qwen3_5_moe_native_experts_training(world_size):
    spawn(_run_native, world_size)


# ------------------------------- a starved expert across ranks, the distributed regression


# the expert rank 0 routes nothing to. Any index below the smallest tier's expert count works.
STARVED_EXPERT = 1


def _force_starved_routing(model):
    """Starve one expert on rank 0 and feed it on rank 1, in every expert layer of ``model``.

    Only the index tensor the experts receive is rewritten, so the router still reaches the auxiliary
    loss. What these arms pin is the cross-rank agreement, not one routing's arithmetic. Returns
    ``{layer: per-expert row counts}`` so the condition can be asserted instead of assumed.
    """
    from colossalai.moe import EPMoELayer

    counts = {}
    rank = dist.get_rank()

    class _Recorder:
        """Records what the dispatcher handed the experts backend, then delegates to it unchanged."""

        def __init__(self, inner, name):
            self._inner, self._name = inner, name

        def __call__(self, dispatched, gate_up_proj, down_proj, act_fn):
            counts[self._name] = dispatched.tokens_per_expert.tolist()
            return self._inner(dispatched, gate_up_proj, down_proj, act_fn)

        def __repr__(self):
            return repr(self._inner)

    def rewrite(layer, name):
        original = layer.forward
        substitute = (STARVED_EXPERT + 1) % layer.num_experts

        def forward(_self, hidden_states, topk_idx, topk_weights):
            if rank == 0:
                # only the starved expert is redirected; the rest of the router's choice stands
                topk_idx = torch.where(topk_idx == STARVED_EXPERT, torch.full_like(topk_idx, substitute), topk_idx)
            else:
                topk_idx = topk_idx.clone()
                topk_idx[..., 0] = STARVED_EXPERT
            return original(hidden_states, topk_idx, topk_weights)

        layer.forward = types.MethodType(forward, layer)
        layer.experts = _Recorder(layer.experts, name)

    layers = [module for module in model.modules() if isinstance(module, EPMoELayer)]
    assert layers, "no expert layer to starve: the replacement is not installed"
    for index, layer in enumerate(layers):
        rewrite(layer, f"layer{index}")
    return counts


def _assert_starvation(counts):
    """The condition itself. A pass in the arms below means nothing without this."""
    rank = dist.get_rank()
    assert counts, "no expert layer recorded a dispatch, so nothing below was exercised"
    for name, seen in sorted(counts.items()):
        if rank == 0:
            assert seen[STARVED_EXPERT] == 0, (
                f"{name}: expert {STARVED_EXPERT} received {seen[STARVED_EXPERT]} rows on rank 0, so the "
                f"condition under test was never produced and a pass would prove nothing ({seen})"
            )
        else:
            assert seen[STARVED_EXPERT] > 0, (
                f"{name}: expert {STARVED_EXPERT} received nothing on rank {rank} either, so the ranks do "
                f"not disagree and a pass would prove nothing ({seen})"
            )


def _check_grad_presence_with_starved_expert(shape="r2_e8_top2"):
    """Both stacked expert tensors get a gradient even on the rank whose routing skipped an expert.

    Read here and not in the training arm because ZeRO nulls a working parameter's gradient as soon as
    it is bucketed (``zero/low_level/bookkeeping/bucket_store.py``), so asserting it there would fail
    for the wrong reason. A per-expert-parameter layout is what fails this.
    """
    model = tiny_qwen3_5_moe_condgen_shape(shape)
    model, _ = ShardFormer(ShardConfig(enable_tensor_parallelism=False, extra_kwargs={"fused_experts": True})).optimize(
        model
    )
    # no freeze_vision_tower here: this arm takes no optimizer step, so there is nothing to freeze
    # against, and a text-only batch never reaches the tower
    model = model.to(get_accelerator().get_current_device())
    counts = _force_starved_routing(model)

    model(**_batch()).loss.backward()
    _assert_starvation(counts)

    from colossalai.moe import EPMoELayer

    absent = [
        f"{name}.{kind}"
        for name, layer in model.named_modules()
        if isinstance(layer, EPMoELayer)
        for kind in ("gate_up_proj", "down_proj")
        if getattr(layer, kind).grad is None
    ]
    assert not absent, (
        f"{absent} have no gradient on rank {dist.get_rank()} while expert {STARVED_EXPERT} is starved: "
        "the stacked layout no longer makes an unrouted parameter impossible, and the ranks will enter "
        "the gradient reduction with different parameter sets"
    )
    if dist.get_rank() == 0:
        print(f"  ok  starved expert {STARVED_EXPERT}: both stacked tensors still have a gradient", flush=True)
    get_accelerator().empty_cache()


@parameterize("plugin_name", ["zero1", "zero2"])
def _check_starved_expert_training(plugin_name):
    """Training completes although one expert is unrouted on one rank and routed on the other.

    This is the condition ``MoeHybridParallelPlugin`` rewrites ``zero_stage=2`` to 1 to avoid. ZeRO-1
    is here too because the mitigation that covers it reaches only parameters tagged as MoE tensors,
    and this replacement tags none. One shape is enough: the axis pinned is the cross-rank agreement.
    """
    shape = "r2_e8_top2"
    label = f"starved expert {STARVED_EXPERT} shape={shape} plugin={plugin_name}"
    try:
        booster, model, optimizer = _build(shape, plugin_name)
        counts = _force_starved_routing(model)
        before = _snapshot(model)
        _steps(booster, model, optimizer, _batch())
        after = _snapshot(model)
        _assert_starvation(counts)
        changed = [name for name, value in after.items() if not torch.equal(before[name], value)]
        assert any(".mlp.experts." in name for name in changed), "no expert parameter was trained"
    except Exception as exc:
        exc.add_note(f"configuration: {label}")
        raise
    if dist.get_rank() == 0:
        print(f"  ok  {label}", flush=True)
    get_accelerator().empty_cache()


def _run_starved(rank, world_size, port):
    colossalai.launch(rank=rank, world_size=world_size, port=port, host="localhost", seed=42)
    try:
        _check_grad_presence_with_starved_expert()
        _check_starved_expert_training()
    finally:
        get_accelerator().empty_cache()
        destroy_worker_process_group()


@pytest.mark.skipif(FEWER_THAN_TWO_DEVICES, reason="requires two allocated devices")
def test_qwen3_5_moe_starved_expert_training():
    """Two ranks, not one: with a single rank there is no second rank to disagree with."""
    spawn(_run_starved, 2)
