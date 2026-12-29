from types import SimpleNamespace

import pytest
import torch
import transformers

from colossalai._compat import get_linear_rope_factor, get_rope_theta

pytestmark = pytest.mark.cpu

LLAMA3 = {
    "rope_type": "llama3",
    "factor": 8.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 8192,
}


def test_rope_theta_of_installed_transformers():
    assert get_rope_theta(transformers.LlamaConfig()) == 10000.0
    assert get_rope_theta(transformers.LlamaConfig(rope_theta=500000.0)) == 500000.0


def test_rope_theta_of_other_config_layouts():
    assert get_rope_theta(SimpleNamespace(rope_theta=1000.0)) == 1000.0
    assert get_rope_theta(SimpleNamespace(rope_parameters={"rope_type": "default", "rope_theta": 1000.0})) == 1000.0
    assert get_rope_theta(SimpleNamespace()) == 10000.0


@pytest.mark.parametrize(
    "config, factor",
    [
        (transformers.LlamaConfig(), 1.0),
        (transformers.LlamaConfig(rope_scaling={"rope_type": "linear", "factor": 2.0}), 2.0),
        (SimpleNamespace(rope_scaling=None), 1.0),
        (SimpleNamespace(rope_scaling={"type": "linear", "factor": 4.0}), 4.0),
        (SimpleNamespace(), 1.0),
    ],
)
def test_linear_rope_factor(config, factor):
    assert get_linear_rope_factor(config) == factor


def test_unsupported_rope_type_is_rejected():
    with pytest.raises(NotImplementedError, match="llama3"):
        get_linear_rope_factor(transformers.LlamaConfig(rope_scaling=LLAMA3))


def test_unset_generation_options_have_defaults():
    pytest.importorskip("diffusers")
    from colossalai.inference.sampler import get_generation_options

    # Transformers v5 leaves everything that is not passed here as None.
    config = transformers.GenerationConfig(max_new_tokens=4, top_p=0.5)
    options = get_generation_options(config)

    assert options["max_new_tokens"] == 4
    assert options["top_p"] == 0.5
    assert options["repetition_penalty"] == 1.0
    assert options["no_repeat_ngram_size"] == 0
    assert options["temperature"] == 1.0
    assert options["top_k"] == 50
    assert options["num_beams"] == 1
    assert options["do_sample"] is False
    assert options["forced_eos_token_id"] is None
    # RPC workers receive the same config as a dict.
    assert get_generation_options(config.to_dict()) == options


def test_search_tokens_with_unset_generation_options():
    pytest.importorskip("diffusers")
    from colossalai.inference.sampler import search_tokens

    logits = torch.tensor([[0.0, 3.0, 1.0], [2.0, 0.0, 1.0]])
    tokens = search_tokens(transformers.GenerationConfig(max_new_tokens=4), logits)
    assert tokens.tolist() == [1, 0]


def test_search_tokens_with_forced_eos_token_id():
    pytest.importorskip("diffusers")
    from colossalai.inference.sampler import search_tokens

    logits = torch.tensor([[0.0, 3.0, 1.0], [2.0, 0.0, 1.0]])
    config = transformers.GenerationConfig(max_length=4, forced_eos_token_id=2)
    batch_token_ids = [[1, 2, 3], [1]]

    tokens = search_tokens(config, logits.clone(), batch_token_ids=batch_token_ids)
    assert tokens.tolist() == [2, 0]

    tokens_from_dict = search_tokens(config.to_dict(), logits.clone(), batch_token_ids=batch_token_ids)
    assert tokens_from_dict.tolist() == [2, 0]

    tokens_unset_max_length = search_tokens(
        {"forced_eos_token_id": 2, "max_length": None},
        logits.clone(),
        batch_token_ids=batch_token_ids,
    )
    assert tokens_unset_max_length.tolist() == [1, 0]
