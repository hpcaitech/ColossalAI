"""The single-canvas smoke has explicit response AR labels and replayable draws."""

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from examples.language.diffusiongemma.train_zero3 import arguments, prepare_tokens, smoke_batch, witness


def test_real_entry_requests_flat_chat_token_ids(monkeypatch):
    # Exercise the real fast-tokenizer API without a downloaded checkpoint.
    # Its chat-template default can return BatchEncoding rather than token ids.
    from types import SimpleNamespace

    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "Plants": 1, "sunlight": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        chat_template="{{ messages[0]['content'] }}",
    )
    monkeypatch.setattr(
        "examples.language.diffusiongemma.train_zero3.AutoTokenizer.from_pretrained", lambda *a, **kw: tokenizer
    )
    prompt, response = prepare_tokens(SimpleNamespace(tiny=False, model="unused-local-snapshot"))
    assert prompt.ndim == response.ndim == 1
    assert prompt.dtype == response.dtype == torch.long
    assert len(response) == 256
    assert prompt.tolist() == tokenizer.encode("Explain how plants convert sunlight into energy.")


def test_smoke_targets_and_response_ar_shift():
    batch = smoke_batch(torch.tensor([2, 7, 11]), torch.tensor([13, 17, 19, 23]), 64, torch.Generator().manual_seed(9))
    assert batch["prefix_lengths"].tolist() == [3]
    assert batch["clean_input_ids"].tolist() == [[2, 7, 11, 13, 17, 19, 23]]
    mask = batch["encoder_target_mask"]
    assert mask.tolist() == [[False, False, True, True, True, True, False]]
    assert torch.equal(batch["encoder_labels"][mask], batch["canvas_labels"].flatten())
    assert batch["canvas_mask"].all() and batch["valid_mask"].all()


def test_smoke_sampler_resume_does_not_consume_global_rng():
    generator = torch.Generator().manual_seed(9)
    args = (torch.tensor([2, 7, 11]), torch.tensor([13, 17, 19, 23]), 64)
    smoke_batch(*args, generator)
    saved = generator.get_state()
    global_rng = torch.get_rng_state()
    expected = smoke_batch(*args, generator)
    restored = torch.Generator()
    restored.set_state(saved)
    actual = smoke_batch(*args, restored)
    assert torch.equal(torch.get_rng_state(), global_rng)
    for name in expected:
        assert torch.equal(actual[name], expected[name]), name


@pytest.mark.parametrize("size", [1, 4, 2**25])
def test_master_witness_includes_exact_endpoints_for_large_shards(size):
    from types import SimpleNamespace

    # A byte tensor keeps this real >2**24 indexing regression cheap on CPU.
    # FP32 linspace rounds (2**25 - 1) up to 2**25, outside the allocation.
    payload = torch.zeros(size, dtype=torch.uint8)
    payload[0] = 17
    payload[-1] = 23
    sampled = witness(SimpleNamespace(payload=payload))
    assert sampled.shape == (min(32, size),)
    assert sampled[0].item() == (23 if size == 1 else 17)
    assert sampled[-1].item() == 23
    assert torch.count_nonzero(sampled[1:-1]) == 0
    payload.zero_()
    assert sampled[-1].item() == 23  # The update witness owns its snapshot.


@pytest.mark.parametrize("extra,expected", [([], 0.0), (["--offload-optim-frac", "1"], 1.0)])
def test_optimizer_offload_is_explicit(monkeypatch, extra, expected):
    monkeypatch.setattr("sys.argv", ["train_zero3", "--tiny", "--output", "unused", *extra])
    assert arguments().offload_optim_frac == expected


@pytest.mark.parametrize("value", ["-0.1", "1.1", "nan"])
def test_reject_invalid_optimizer_offload(monkeypatch, value):
    monkeypatch.setattr("sys.argv", ["train_zero3", "--tiny", "--output", "unused", "--offload-optim-frac", value])
    with pytest.raises(SystemExit) as error:
        arguments()
    assert error.value.code == 2
