"""Qwen3.5 dense ShardFormer policy, and its data-parallel arms.

Data parallelism is all this family supports for now; tensor and pipeline parallelism belong here
too once the policy grows them. The CPU half builds its tiny config in this file rather than taking
it from the model_zoo, so it pins the policy on its own.

The device arms train in BF16 by opposite routes: ZeRO keeps a BF16 working copy with FP32 masters,
DDP keeps FP32 parameters and casts only the computation. They run the shipped
``Qwen3_5ForConditionalGeneration``, the class every published tier declares, with its vision tower
frozen rather than deleted: a text-only batch never reaches the tower, and ``TorchDDPPlugin`` leaves
``find_unused_parameters`` False, so a trainable tower would leave its bucket waiting for a hook
that never fires.
"""

import copy
import inspect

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
from tests.kit.model_zoo.transformers.qwen3_5 import (
    SHAPES,
    freeze_vision_tower,
    is_vision_param,
    qwen3_5_data,
    tiny_qwen3_5_condgen_shape,
)

pytestmark = pytest.mark.skipif(not is_transformers_v5(), reason="Qwen3.5 sharding needs transformers v5")

VOCAB = 64
# equality, not a subset: a subset lets an entry disappear while this file still passes
ZOO_ENTRIES = {
    "transformers_qwen3_5_for_causal_lm",
    "transformers_qwen3_5_ratio2_for_causal_lm",
    "transformers_qwen3_5_ratio2_untied_for_causal_lm",
    "transformers_qwen3_5_ratio3_untied_for_causal_lm",
    "transformers_qwen3_5_for_conditional_generation",
    "transformers_qwen3_5_9b_text",
}
GDN_TINY_ENTRIES = {
    "transformers_qwen3_5_0_8b_tiny",
    "transformers_qwen3_5_0_8b_tiny_conditional",
    "transformers_qwen3_5_2b_tiny",
    "transformers_qwen3_5_2b_tiny_conditional",
    "transformers_qwen3_5_27b_tiny_conditional",
}
# the TINY_VISION tower plus its merger, pinned so deleting the tower fails instead of passing
VISION_PARAMS = 33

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

    Requested by name rather than autouse: the device half of this file has that kernel itself under
    test, and an autouse fixture would quietly unwrap it there too.

    use_kernel_func_from_hub_with_fallback resolves the gated delta rule out of fla at import time
    with no device check, so where fla is installed these CPU tensors would reach a Triton kernel.
    """
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mod

    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn"):
        monkeypatch.setattr(mod, name, inspect.unwrap(getattr(mod, name)))


def _tiny_config(ratio: int = 1, tie: bool = False):
    from transformers import Qwen3_5TextConfig

    return Qwen3_5TextConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=256,  # the mRoPE sections [11, 11, 10] index rotary_dim / 2 of it
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2 * ratio,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        use_cache=False,
        attention_dropout=0.0,
        tie_word_embeddings=tie,
        attn_implementation="eager",
        full_attention_interval=2,  # over 4 layers: [linear, full, linear, full]
    )


def _tiny_model(ratio: int = 1, tie: bool = False, seed: int = 0):
    from transformers import Qwen3_5ForCausalLM

    torch.manual_seed(seed)
    return Qwen3_5ForCausalLM(_tiny_config(ratio, tie)).float()


def _ids(batch: int = 2, length: int = 8):
    return torch.randint(1, VOCAB, (batch, length), generator=torch.Generator().manual_seed(1))


def test_policy_dispatch():
    from transformers import Qwen3_5TextModel

    from tests.kit.model_zoo.transformers.qwen3_5 import tiny_qwen3_5_for_conditional_generation

    model = _tiny_model()
    policy = get_autopolicy(model)
    assert type(policy).__name__ == "Qwen3_5ForCausalLMPolicy"
    assert type(get_autopolicy(Qwen3_5TextModel(model.config))).__name__ == "Qwen3_5TextModelPolicy"
    # the shipped class, and the one every published tier declares, so its key is the one that matters
    assert (
        type(get_autopolicy(tiny_qwen3_5_for_conditional_generation())).__name__
        == "Qwen3_5ForConditionalGenerationPolicy"
    )
    # sharder.py:45-49 also accepts _{file}_tf4 / _tf5; this family has no version-split siblings
    assert type(policy).__module__ == "colossalai.shardformer.policies.qwen3_5"


def test_model_zoo_entries_do_not_leak_into_qwen3():
    from tests.kit.model_zoo import model_zoo

    entries = model_zoo.get_sub_registry("transformers_qwen3_5", exclude="transformers_qwen3_5_moe")
    from tests.kit.model_zoo.transformers.qwen3_5_fused import FUSED_ENTRIES_ENABLED

    expected = ZOO_ENTRIES | GDN_TINY_ENTRIES
    if FUSED_ENTRIES_ENABLED:
        expected.update(f"{name}_fused" for name in GDN_TINY_ENTRIES)
    assert set(entries) == expected
    assert all(name.startswith("transformers_qwen3_5") for name in entries)

    # get_sub_registry matches by substring, so "transformers_qwen3" also matches these names
    dense_entries = model_zoo.get_sub_registry(
        "transformers_qwen3", exclude=["transformers_qwen3_moe", "transformers_qwen3_5"]
    )
    assert all("qwen3_5" not in name for name in dense_entries)


def test_without_sharding_the_model_stays_native(reference_gated_delta_rule):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, Qwen3_5GatedDeltaNet, Qwen3_5RMSNorm

    model = _tiny_model()
    expected = copy.deepcopy(model)
    model, _ = ShardFormer(ShardConfig(enable_tensor_parallelism=False)).optimize(model)

    layers = model.model.layers
    assert isinstance(layers[0].linear_attn, Qwen3_5GatedDeltaNet) and not hasattr(layers[0], "self_attn")
    assert isinstance(layers[1].self_attn, Qwen3_5Attention) and not hasattr(layers[1], "linear_attn")
    # Qwen3.5 norms are unit-offset (zeros-init, normed * (1 + weight)): a qwen3 norm carried over is wrong here
    assert isinstance(layers[0].input_layernorm, Qwen3_5RMSNorm)

    ids = _ids()
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, expected(input_ids=ids).logits)


# the four shipped shapes: the head ratio and the embedding tying are independent, and a
# tied pair is one tensor under two names, so both axes change what this check sees
@pytest.mark.parametrize(
    "ratio,tie",
    [(1, True), (2, True), (2, False), (3, False)],
    ids=["r1_tied", "r2_tied", "r2_untied", "r3_untied"],
)
def test_forward_backward_reaches_every_parameter(ratio, tie, reference_gated_delta_rule):
    model = _tiny_model(ratio=ratio, tie=tie)
    config = model.config

    assert set(config.layer_types) == {"linear_attention", "full_attention"}
    assert config.linear_num_value_heads // config.linear_num_key_heads == ratio

    ids = _ids()
    model(input_ids=ids, labels=ids).loss.backward()

    missing = [name for name, param in model.named_parameters() if param.grad is None]
    assert not missing, missing
    nonfinite = [name for name, param in model.named_parameters() if not torch.isfinite(param.grad).all()]
    assert not nonfinite, nonfinite


def test_text_only_path_carries_a_frozen_vision_tower(reference_gated_delta_rule):
    """The shipped class keeps its vision tower and freezes it, rather than deleting it."""
    from tests.kit.model_zoo.transformers.qwen3_5 import (
        freeze_vision_tower,
        qwen3_5_data,
        tiny_qwen3_5_for_conditional_generation,
    )

    model = tiny_qwen3_5_for_conditional_generation()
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

    model(**qwen3_5_data()).loss.backward()

    # without the freeze, a text-only batch leaves the trainable tower with no grad and this fires
    missing = [name for name, param in model.named_parameters() if param.requires_grad and param.grad is None]
    assert not missing, missing
    vision_with_grad = [
        name for name, param in model.named_parameters() if is_vision_param(name) and param.grad is not None
    ]
    assert not vision_with_grad, vision_with_grad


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


def _build(shape, plugin_name, checkpoint=False, lazy=False):
    if lazy:
        with LazyInitContext(default_device=get_accelerator().get_current_device()):
            model = tiny_qwen3_5_condgen_shape(shape)
    else:
        model = tiny_qwen3_5_condgen_shape(shape)
    if checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if lazy:
        LazyInitContext.materialize(model)
    # the DP plugins do not call ShardFormer themselves
    model, _ = ShardFormer(ShardConfig(enable_tensor_parallelism=False)).optimize(model)
    # after materialisation: the freeze sets a flag on real parameters, not on lazy ones
    freeze_vision_tower(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    booster = _booster(plugin_name)
    model, optimizer, _, _, _ = booster.boost(model=model, optimizer=optimizer)
    return booster, model, optimizer


def _batch():
    return {k: v.to(get_accelerator().get_current_device()) for k, v in qwen3_5_data().items()}


def _steps(booster, model, optimizer, batch, count=STEPS):
    for step in range(count):
        optimizer.zero_grad()
        loss = model(**batch).loss
        assert torch.isfinite(loss), f"step {step}: loss is {loss}"
        booster.backward(loss, optimizer)
        optimizer.step()


def _train_and_check(shape, plugin_name, checkpoint=False, lazy=False):
    """``STEPS`` steps, then the per-layer-kind assertions."""
    booster, model, optimizer = _build(shape, plugin_name, checkpoint, lazy)
    batch = _batch()
    before = _snapshot(model)
    _steps(booster, model, optimizer, batch)
    after = _snapshot(model)

    assert before.keys() == after.keys()
    nonfinite = [name for name, value in after.items() if not torch.isfinite(value).all()]
    assert not nonfinite, nonfinite

    changed = [name for name, value in after.items() if not torch.equal(before[name], value)]
    assert changed, f"no parameter changed in {STEPS} steps"

    # a layer owns linear_attn or self_attn and never both, so a delta per kind is what shows
    # the interleaved stack is optimized rather than half of it
    assert any("linear_attn" in name for name in changed), "no linear-attention parameter was trained"
    assert any("self_attn" in name for name in changed), "no full-attention parameter was trained"

    # kept and frozen, not deleted: the tower is present, and a text-only batch leaves it alone
    assert [name for name in before if is_vision_param(name)], "the shipped class lost its vision tower"
    trained_vision = [name for name in changed if is_vision_param(name)]
    assert not trained_vision, trained_vision


# colossalai.testing.parameterize, not pytest's: it expands inside the spawned process, so the
# matrix costs one distributed initialisation instead of one per configuration. Its own docstring
# gives that as the reason it exists, and each init here is about 28 of the 32 seconds an item took.
@parameterize("ckpt_lazy", [(False, False), (True, True)])
@parameterize("plugin_name", PLUGINS)
@parameterize("shape", list(SHAPES))
def _check_training_matrix(shape, plugin_name, ckpt_lazy):
    checkpoint, lazy = ckpt_lazy
    label = f"shape={shape} plugin={plugin_name} checkpoint={checkpoint} lazy={lazy}"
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
        dist.destroy_process_group()


@pytest.mark.skipif(FEWER_THAN_TWO_DEVICES, reason="requires two allocated devices")
@pytest.mark.parametrize("world_size", [1, 2])
def test_qwen3_5_training(world_size):
    spawn(_run_matrix, world_size)
