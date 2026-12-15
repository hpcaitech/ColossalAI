"""Uniform categorical extension of the shared 2D2 training objectives."""

import copy

import pytest
import torch

from colossalai.nn.diffusion import sample_categorical_tokens
from colossalai.nn.loss.diffusion import categorical_diffusion_loss


def unweighted_reference(logits, labels, mask):
    values = logits if logits.dtype == torch.float64 else logits.float()
    terms = values.logsumexp(-1) - values.gather(-1, labels[..., None]).squeeze(-1)
    return torch.where(mask, terms, torch.zeros_like(terms)).sum(-1) / mask.sum(-1).clamp_min(1)


def inputs():
    ids = torch.tensor([[1, 2, 3, 4], [2, 4, 0, 0]])
    valid = torch.tensor([[True, True, True, True], [True, True, False, False]])
    target = torch.tensor([[False, True, True, True], [True, False, False, False]])
    return dict(input_ids=ids, vocab_size=8, target_mask=target, valid_mask=valid)


def draws():
    return dict(
        timesteps=torch.tensor([0.5, 0.5]),
        keep_random=torch.tensor([[0.9, 0.1, 0.9, 0.9], [0.9, 0.9, 0.9, 0.9]]),
        noise_ids=torch.tensor([[7, 7, 3, 6], [5, 7, 7, 7]]),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_categorical_loss_matches_independent_formula_and_gradients(dtype):
    generator = torch.Generator().manual_seed(17)
    candidate = torch.randn(2, 4, 8, generator=generator, dtype=dtype).requires_grad_()
    reference = candidate.detach().clone().requires_grad_()
    batch = inputs()
    actual = categorical_diffusion_loss(candidate, batch["input_ids"], batch["target_mask"])
    expected = unweighted_reference(reference, batch["input_ids"], batch["target_mask"])
    assert actual.shape == (2,)
    assert actual.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    tolerance = 1e-14 if dtype == torch.float64 else 1e-6
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    actual.mean().backward()
    expected.mean().backward()
    # Low-precision gradients round after the independently evaluated FP32 CE;
    # allow one dtype-relative spacing, with no absolute-error floor.
    low_precision = dtype in (torch.bfloat16, torch.float16)
    gradient_tolerance = torch.finfo(dtype).eps if low_precision else tolerance
    gradient_absolute = 0 if low_precision else tolerance
    torch.testing.assert_close(candidate.grad, reference.grad, rtol=gradient_tolerance, atol=gradient_absolute)
    assert torch.count_nonzero(candidate.grad[~batch["target_mask"]]) == 0


def test_compatibility_imports_are_the_shared_implementations():
    from colossalai.nn import diffusion_categorical

    assert diffusion_categorical.sample_categorical_tokens is sample_categorical_tokens
    assert diffusion_categorical.categorical_diffusion_loss is categorical_diffusion_loss


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_unit_weight_bridge_matches_three_optimizer_updates(dtype):
    generator = torch.Generator().manual_seed(71)
    candidate = torch.nn.Parameter(torch.randn(3, 4, 8, dtype=dtype, generator=generator))
    reference = torch.nn.Parameter(candidate.detach().clone())
    labels = torch.randint(8, (3, 4), generator=generator)
    mask = torch.tensor([[True, True, True, True], [True, False, False, False], [False, False, False, False]])
    candidate_optim = torch.optim.AdamW([candidate], lr=0.01)
    reference_optim = torch.optim.AdamW([reference], lr=0.01)
    tolerance = 1e-13 if dtype == torch.float64 else 1e-6
    for _ in range(3):
        candidate_optim.zero_grad()
        reference_optim.zero_grad()
        actual = categorical_diffusion_loss(candidate, labels, mask).mean()
        expected = unweighted_reference(reference, labels, mask).mean()
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
        actual.backward()
        expected.backward()
        torch.testing.assert_close(candidate.grad, reference.grad, rtol=tolerance, atol=tolerance)
        candidate_optim.step()
        reference_optim.step()
        torch.testing.assert_close(candidate, reference, rtol=tolerance, atol=tolerance)


def test_categorical_loss_is_per_example_and_supervises_retained_tokens():
    logits = torch.tensor([[[2.0, -1.0], [0.0, 1.0]], [[4.0, 0.0], [0.0, 4.0]]], dtype=torch.float64)
    labels = torch.tensor([[0, 1], [1, 0]])
    mask = torch.tensor([[True, True], [True, False]])
    actual = categorical_diffusion_loss(logits, labels, mask)
    global_mean = torch.nn.functional.cross_entropy(logits[mask], labels[mask])
    assert not torch.isclose(actual.mean(), global_mean)
    assert actual[0] > 0 and actual[1] > 0
    sample = sample_categorical_tokens(
        labels,
        vocab_size=2,
        target_mask=mask,
        timesteps=torch.zeros(2),
        keep_random=torch.full_like(labels, 0.9, dtype=torch.float32),
        noise_ids=torch.ones_like(labels),
    )
    assert not sample["corruption_mask"].any()
    torch.testing.assert_close(categorical_diffusion_loss(logits, sample["labels"], sample["target_mask"]), actual)


def test_empty_supervision_is_differentiable_zero():
    logits = torch.randn(2, 3, 5, dtype=torch.float64, requires_grad=True)
    labels = torch.zeros(2, 3, dtype=torch.long)
    result = categorical_diffusion_loss(logits, labels, torch.zeros_like(labels, dtype=torch.bool))
    assert torch.equal(result, torch.zeros(2, dtype=torch.float64))
    result.sum().backward()
    assert torch.count_nonzero(logits.grad) == 0


def test_explicit_draws_keep_target_mask_independent_of_replacement_and_changes():
    batch = inputs()
    sampled = sample_categorical_tokens(**batch, **draws())
    expected_events = torch.tensor([[False, False, True, True], [True, False, False, False]])
    assert torch.equal(sampled["corruption_mask"], expected_events)
    assert torch.equal(sampled["target_mask"], batch["target_mask"])
    assert torch.equal(sampled["noisy_input_ids"], torch.tensor([[1, 2, 3, 6], [5, 4, 0, 0]]))
    # Token 3 received a fresh uniform ID equal to its clean ID. Token 2 was
    # retained, yet both remain supervised. Context and padding are unchanged.
    assert sampled["corruption_mask"][0, 2] and sampled["noisy_input_ids"][0, 2] == batch["input_ids"][0, 2]
    assert not sampled["corruption_mask"][0, 1] and sampled["target_mask"][0, 1]
    assert not (sampled["corruption_mask"] & ~batch["target_mask"]).any()


def test_explicit_endpoint_times_and_exact_keep_boundary():
    batch = inputs()
    sample_draws = draws()
    sample_draws["timesteps"] = torch.tensor([0.0, 1.0])
    result = sample_categorical_tokens(**batch, **sample_draws)
    assert not result["corruption_mask"][0].any()
    assert torch.equal(result["corruption_mask"][1], batch["target_mask"][1])
    sample_draws["timesteps"].fill_(0.5)
    sample_draws["keep_random"].fill_(0.5)
    result = sample_categorical_tokens(**batch, **sample_draws)
    assert torch.equal(result["corruption_mask"], batch["target_mask"])


def test_explicit_replay_consumes_no_rng_and_snapshots_inputs():
    batch = inputs()
    sample_draws = draws()
    state = torch.get_rng_state().clone()
    first = sample_categorical_tokens(**batch, **sample_draws)
    assert torch.equal(torch.get_rng_state(), state)
    replay = sample_categorical_tokens(
        first["labels"],
        vocab_size=8,
        target_mask=first["target_mask"],
        valid_mask=first["valid_mask"],
        **{name: first[name] for name in ("timesteps", "keep_random", "noise_ids")},
    )
    for name, value in first.items():
        assert torch.equal(replay[name], value), name
    snapshots = copy.deepcopy(first)
    for value in (*batch.values(), *sample_draws.values()):
        if isinstance(value, torch.Tensor):
            value.zero_()
    for name, value in first.items():
        assert torch.equal(value, snapshots[name]), name


def test_generator_checkpoint_replays_all_draws_without_global_rng(tmp_path):
    generator = torch.Generator().manual_seed(109)
    global_state = torch.get_rng_state().clone()
    first = sample_categorical_tokens(**inputs(), generator=generator, probability_range=(0.1, 0.3))
    assert ((first["timesteps"] >= 0.1) & (first["timesteps"] < 0.3)).all()
    path = tmp_path / "sampler.pt"
    torch.save(generator.get_state(), path)
    expected = sample_categorical_tokens(**inputs(), generator=generator)
    restored = torch.Generator()
    restored.set_state(torch.load(path, weights_only=True))
    actual = sample_categorical_tokens(**inputs(), generator=restored)
    for name, value in expected.items():
        assert torch.equal(actual[name], value), name
    assert torch.equal(torch.get_rng_state(), global_state)
    assert ((actual["noise_ids"] >= 0) & (actual["noise_ids"] < 8)).all()


def test_random_draws_match_full_vocabulary_linear_corruption():
    batch = inputs()
    generator = torch.Generator().manual_seed(53)
    actual = sample_categorical_tokens(**batch, generator=generator, probability_range=(0.1, 0.9))
    reference = torch.Generator().manual_seed(53)
    times = 0.1 + 0.8 * torch.rand(2, generator=reference)
    keep = torch.rand(2, 4, generator=reference)
    noise = torch.randint(8, (2, 4), generator=reference)
    events = batch["target_mask"] & (keep >= 1 - times[:, None])
    assert torch.equal(actual["timesteps"], times)
    assert torch.equal(actual["keep_random"], keep)
    assert torch.equal(actual["noise_ids"], noise)
    assert torch.equal(actual["corruption_mask"], events)
    assert torch.equal(actual["noisy_input_ids"], torch.where(events, noise, batch["input_ids"]))
    assert torch.equal(generator.get_state(), reference.get_state())


def test_omitted_valid_mask_defaults_to_all_valid():
    batch = inputs()
    del batch["valid_mask"]
    result = sample_categorical_tokens(**batch, **draws())
    assert result["valid_mask"].all()


@pytest.mark.parametrize("case", ["logits_rank", "logits_dtype", "labels_dtype", "labels_range", "mask_dtype", "shape"])
def test_loss_rejects_invalid_contract(case):
    logits = torch.randn(2, 4, 8)
    labels = inputs()["input_ids"]
    mask = inputs()["target_mask"]
    if case == "logits_rank":
        logits = logits[0]
    elif case == "logits_dtype":
        logits = logits.long()
    elif case == "labels_dtype":
        labels = labels.float()
    elif case == "labels_range":
        labels[0, 0] = -100
    elif case == "mask_dtype":
        mask = mask.long()
    else:
        labels = labels[:, :2]
    with pytest.raises(ValueError):
        categorical_diffusion_loss(logits, labels, mask)


@pytest.mark.parametrize(
    "case",
    [
        "vocabulary",
        "ids",
        "target_dtype",
        "padding_target",
        "partial_draws",
        "generator_and_draws",
        "time_shape",
        "time_range",
        "keep_nan",
        "keep_one",
        "noise_range",
        "noise_shape",
        "probability_range",
    ],
)
def test_sampler_rejects_invalid_contract(case):
    batch = inputs()
    sample_draws = draws()
    if case == "vocabulary":
        batch["vocab_size"] = True
    elif case == "ids":
        batch["input_ids"] = batch["input_ids"].float()
    elif case == "target_dtype":
        batch["target_mask"] = batch["target_mask"].long()
    elif case == "padding_target":
        batch["target_mask"][1, -1] = True
    elif case == "partial_draws":
        del sample_draws["noise_ids"]
    elif case == "generator_and_draws":
        batch["generator"] = torch.Generator()
    elif case == "time_shape":
        sample_draws["timesteps"] = torch.zeros(2, 1)
    elif case == "time_range":
        sample_draws["timesteps"][0] = -0.1
    elif case == "keep_nan":
        sample_draws["keep_random"][0, 0] = float("nan")
    elif case == "keep_one":
        sample_draws["keep_random"][0, 0] = 1
    elif case == "noise_range":
        sample_draws["noise_ids"][0, 0] = 8
    elif case == "noise_shape":
        sample_draws["noise_ids"] = sample_draws["noise_ids"][:, :2]
    else:
        batch["probability_range"] = (0, 1)
    with pytest.raises(ValueError):
        sample_categorical_tokens(**batch, **sample_draws)
