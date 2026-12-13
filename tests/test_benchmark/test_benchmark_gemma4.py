import torch
from transformers import Gemma4Config, Gemma4ForConditionalGeneration

from tests.kit.benchmark.config.model import spec_of
from tests.kit.model_zoo.transformers.gemma4 import tiny_gemma4_config


def test_e4b_text_benchmark():
    spec = spec_of("transformers_gemma4_e4b_for_causal_lm")
    assert spec.has_pretrained("e4b")
    config = Gemma4Config(text_config=tiny_gemma4_config("e4b").to_dict(), boi_token_id=100)
    model = Gemma4ForConditionalGeneration(config)
    model.extra_branch = torch.nn.Linear(2, 2)
    spec.prepare_fn(model)
    assert not model.extra_branch.weight.requires_grad
    assert not config.text_config.use_cache
    assert model.lm_head.weight is model.get_input_embeddings().weight
    generator = torch.Generator().manual_seed(7)
    batch = spec.batch_fn(model, 2, 16, generator)
    ids = batch["input_ids"]
    assert ids.shape == (2, 16) and ids.min() > 0 and ids.max() < 100
    assert torch.equal(ids, batch["labels"]) and spec.tokens_fn(batch) == 32
    assert torch.equal(ids, spec.batch_fn(model, 2, 16, generator.manual_seed(7))["input_ids"])
    spec.checkpointing_fn(model)
    loss = spec.loss_fn(model, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.model.language_model.embed_tokens_per_layer.weight.grad is not None
    assert model.extra_branch.weight.grad is None
