import json

import pytest
import torch
import transformers
from peft import LoraConfig, get_peft_model

from colossalai._compat import is_transformers_v5
from colossalai.checkpoint_io.hf_weight_mapping import CheckpointNameMapping
from colossalai.checkpoint_io.utils import load_shard_state_dict, load_state_dict_into_model
from colossalai.interface.model import PeftUnwrapMixin

pytestmark = pytest.mark.cpu

TEXT = dict(
    vocab_size=32,
    hidden_size=16,
    intermediate_size=24,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=4,
    max_position_embeddings=32,
)
# More than ten experts, so that sorting them as strings ("10" < "2") gives a wrong order.
NUM_EXPERTS = 11


def _build(name, seed, **overrides):
    if name == "llama":
        cls, config = transformers.LlamaForCausalLM, transformers.LlamaConfig(**{**TEXT, **overrides})
    elif name == "mixtral":
        cls = transformers.MixtralForCausalLM
        config = transformers.MixtralConfig(**TEXT, num_local_experts=NUM_EXPERTS, num_experts_per_tok=2)
    elif name == "qwen3_moe":
        cls = transformers.Qwen3MoeForCausalLM
        config = transformers.Qwen3MoeConfig(
            **TEXT, head_dim=4, moe_intermediate_size=12, num_experts=NUM_EXPERTS, num_experts_per_tok=2
        )
    elif name == "deepseek_v3":
        cls = transformers.DeepseekV3ForCausalLM
        config = transformers.DeepseekV3Config(
            **TEXT, moe_intermediate_size=12, n_routed_experts=NUM_EXPERTS, first_k_dense_replace=1, n_group=1
        )
    elif name == "vit":
        cls = transformers.ViTForImageClassification
        config = transformers.ViTConfig(
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=8,
            patch_size=4,
            num_labels=3,
        )
    else:
        raise ValueError(name)
    torch.manual_seed(seed)
    return cls(config)


def _save(model, path, shard_size="5KB"):
    """Write the published layout and return a map from tensor name to file."""
    model.save_pretrained(path, max_shard_size=shard_size)
    index = path / "model.safetensors.index.json"
    if index.exists():
        return json.loads(index.read_text())["weight_map"]
    file = "model.safetensors"
    return dict.fromkeys(load_shard_state_dict(path / file, use_safetensors=True), file)


def _load(model, path, weight_map):
    mapping = CheckpointNameMapping(model, weight_map)
    for file in sorted({weight_map[key] for key in mapping.required_keys}):
        state_dict = mapping.convert(load_shard_state_dict(path / file, use_safetensors=True))
        load_state_dict_into_model(model, state_dict, missing_keys=[])
    return mapping


def _assert_same_parameters(model, reference, prefix=""):
    expected = dict(reference.named_parameters(remove_duplicate=False))
    compared = 0
    for name, param in model.named_parameters(remove_duplicate=False):
        torch.testing.assert_close(param, expected[prefix + name], rtol=0, atol=0, msg=lambda m: f"{name}: {m}")
        compared += 1
    assert compared > 0


@pytest.mark.skipif(not is_transformers_v5(), reason="The parameter layouts only differ in Transformers v5")
@pytest.mark.parametrize("name", ["mixtral", "qwen3_moe", "deepseek_v3", "vit"])
def test_load_published_layout(tmp_path, name):
    reference = _build(name, seed=0)
    weight_map = _save(reference, tmp_path)
    model = _build(name, seed=1)
    assert not set(dict(model.named_parameters())) <= set(weight_map), "The layouts are expected to differ"
    assert len(set(weight_map.values())) > 1, "The test must cover experts that are spread over several files"

    mapping = _load(model, tmp_path, weight_map)

    assert mapping.missing_keys == []
    _assert_same_parameters(model, reference)


@pytest.mark.parametrize("name", ["llama", "mixtral", "vit"])
def test_checkpoint_with_model_names_is_not_changed(name):
    reference = _build(name, seed=0)
    state_dict = reference.state_dict()

    mapping = CheckpointNameMapping(_build(name, seed=1), state_dict)

    assert mapping.missing_keys == []
    assert mapping.convert(state_dict) is state_dict
    assert mapping.required_keys == set(state_dict)


@pytest.mark.skipif(not is_transformers_v5(), reason="The parameter layouts only differ in Transformers v5")
def test_pipeline_stage_only_reads_its_own_layers(tmp_path):
    reference = _build("mixtral", seed=0)
    weight_map = _save(reference, tmp_path)
    model = _build("mixtral", seed=1)
    # The last stage: no embedding and no first layer.
    model.model.embed_tokens.weight = None
    for module in model.model.layers[0].modules():
        for param_name in list(module._parameters):
            module._parameters[param_name] = None

    mapping = _load(model, tmp_path, weight_map)

    assert mapping.missing_keys == []
    assert not any(".layers.0." in key or "embed_tokens" in key for key in mapping.required_keys)
    _assert_same_parameters(model, reference)


@pytest.mark.skipif(not is_transformers_v5(), reason="Tied names are only recorded by Transformers v5")
def test_tied_head_in_another_pipeline_stage(tmp_path):
    reference = _build("llama", seed=0, tie_word_embeddings=True)
    weight_map = _save(reference, tmp_path)
    assert "lm_head.weight" not in weight_map
    model = _build("llama", seed=1, tie_word_embeddings=True)
    # The head of the last stage is a separate copy of an embedding that this stage does not hold.
    model.lm_head.weight = torch.nn.Parameter(torch.zeros_like(model.lm_head.weight))
    model.model.embed_tokens.weight = None

    mapping = _load(model, tmp_path, weight_map)

    assert mapping.missing_keys == []
    assert torch.equal(model.lm_head.weight, reference.lm_head.weight)


@pytest.mark.parametrize("name", ["llama", "mixtral"])
def test_lora_model_loads_base_weights(tmp_path, name):
    reference = _build(name, seed=0)
    weight_map = _save(reference, tmp_path)
    peft_model = get_peft_model(_build(name, seed=1), LoraConfig(target_modules=["q_proj", "v_proj"], r=2))
    model = PeftUnwrapMixin(peft_model)

    mapping = _load(model, tmp_path, weight_map)

    assert mapping.missing_keys == []
    expected = reference.state_dict()
    loaded = {key: value for key, value in model.state_dict().items() if "lora_" not in key}
    assert loaded.keys() == expected.keys()
    for key, value in expected.items():
        assert torch.equal(loaded[key], value), key


def test_missing_weights_are_reported():
    model = _build("mixtral", seed=0)
    state_dict = model.state_dict()
    del state_dict["model.layers.1.mlp.gate.weight"]
    del state_dict["lm_head.weight"]

    mapping = CheckpointNameMapping(model, state_dict)

    assert sorted(mapping.missing_keys) == ["lm_head.weight", "model.layers.1.mlp.gate.weight"]
    assert '"lm_head.weight"' in mapping.describe_missing_keys()
    assert mapping.describe_missing_keys(limit=1).endswith(" and 1 more")


def test_model_outside_transformers():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    state_dict = model.state_dict()
    assert CheckpointNameMapping(model, state_dict).missing_keys == []

    del state_dict["1.running_mean"]
    mapping = CheckpointNameMapping(model, state_dict)
    assert mapping.missing_keys == ["1.running_mean"]
    assert mapping.convert(state_dict) is state_dict
