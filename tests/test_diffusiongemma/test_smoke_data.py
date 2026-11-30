"""The single-canvas smoke has explicit response AR labels and replayable draws."""

import torch

from examples.language.diffusiongemma.train_zero3 import smoke_batch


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
