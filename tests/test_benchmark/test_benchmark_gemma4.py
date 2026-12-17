from dataclasses import replace

import pytest
import torch
from transformers import Gemma4Config, Gemma4ForConditionalGeneration

from tests.kit.benchmark.config.model import spec_of
from tests.kit.benchmark.metrics.compute import counted_flops_per_token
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


def tiny_conditional():
    config = Gemma4Config(text_config=tiny_gemma4_config("e4b").to_dict(), attn_implementation="sdpa")
    return Gemma4ForConditionalGeneration(config)


@pytest.mark.parametrize("length, batch_size", [(4, 1), (16, 2)])
def test_e4b_flops(length, batch_size):
    spec = replace(spec_of("transformers_gemma4_e4b_for_causal_lm"), models={"tiny": tiny_conditional})
    model = spec.build("tiny")
    expected = spec.flops_fn(model, length)
    # The automatic counter also sees the two no-grad RoPE outer products. Position IDs
    # are shared across the batch, so this overhead is not part of the per-token formula.
    rotary = model.model.language_model.rotary_emb
    rope = 2 * (rotary.sliding_attention_inv_freq.numel() + rotary.full_attention_inv_freq.numel())
    assert counted_flops_per_token(spec, "tiny", length, batch_size) == expected + rope / batch_size


def test_e4b_real_config_builds_offline_on_meta_and_matches_flops():
    spec = spec_of("transformers_gemma4_e4b_for_causal_lm")
    with torch.device("meta"):
        model = spec.build("e4b")
        expected = spec.flops_fn(model, spec.seq_len)
    assert sum(p.numel() for p in model.parameters()) == 7_941_100_832
    assert sum(p.numel() for p in model.model.language_model.parameters()) == 7_463_013_376
    rotary = model.model.language_model.rotary_emb
    rope = 2 * (rotary.sliding_attention_inv_freq.numel() + rotary.full_attention_inv_freq.numel())
    assert counted_flops_per_token(spec, "e4b", spec.seq_len, micro_batch=1) == expected + rope
