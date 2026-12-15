"""Real CPU native-model contracts, not CUDA/shared-MoE/L2 acceptance."""

import copy

import pytest
import torch
import torch.nn.functional as F

from examples.language.diffusiongemma.training import DiffusionGemmaTrainingModel, freeze_non_text, parameter_aliases
from tests.test_diffusiongemma.reference import (
    align_cpu_parameter_storage,
    official_per_example_loss,
    replay_batch,
    tiny_diffusiongemma,
    training_batch,
)


def build():
    torch.manual_seed(17)
    backbone = tiny_diffusiongemma()
    freeze_non_text(backbone)
    return DiffusionGemmaTrainingModel(backbone, official_per_example_loss)


@pytest.fixture
def single_cpu_thread():
    # Keep the accumulation reference and spawned Gloo ranks on the same
    # reduction recipe. The workers explicitly use one thread as well.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_structure_and_parameter_identity():
    model = build()
    base = model.backbone
    aliases = parameter_aliases(base)
    assert len(base.model.encoder.language_model.layers) == len(base.model.decoder.layers) == 6
    assert base.config.text_config.layer_types == ["sliding_attention"] * 5 + ["full_attention"]
    assert base.config.text_config._experts_implementation == "eager"
    assert base.model.encoder.language_model.embed_tokens.weight is base.model.decoder.embed_tokens.weight
    assert base.lm_head.weight is base.model.decoder.embed_tokens.weight
    encoder = dict(base.model.encoder.language_model.named_parameters())
    decoder = dict(base.model.decoder.named_parameters())
    assert all(parameter is decoder[name] for name, parameter in encoder.items())
    assert any("self_conditioning" in name for name, _ in base.model.decoder.named_parameters())
    assert aliases and len(list(base.parameters())) < len(list(base.named_parameters(remove_duplicate=False)))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    assert len({id(p) for group in opt.param_groups for p in group["params"]}) == len(list(base.parameters()))


@pytest.mark.parametrize("wrapped", [False, True])
def test_native_policy_preserves_parameter_and_optimizer_identity(wrapped):
    from colossalai.shardformer import ShardConfig, ShardFormer
    from colossalai.shardformer.policies.diffusion_gemma import DiffusionGemmaPolicy

    wrapper = build()
    model = wrapper if wrapped else wrapper.backbone
    original = dict(model.named_parameters())
    aliases = parameter_aliases(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model, _ = ShardFormer(ShardConfig(enable_tensor_parallelism=False)).optimize(
        model, policy=DiffusionGemmaPolicy() if wrapped else None
    )
    assert original.keys() == dict(model.named_parameters()).keys()
    assert all(parameter is original[name] for name, parameter in model.named_parameters())
    assert parameter_aliases(model) == aliases
    assert {id(p) for group in optimizer.param_groups for p in group["params"]} == {id(p) for p in model.parameters()}
    from colossalai.shardformer.modeling.gemma4 import Gemma4GroupedExperts

    assert all(isinstance(layer.experts, Gemma4GroupedExperts) for layer in wrapper.backbone.model.decoder.layers)
    wrapper(**training_batch())["loss"].backward()
    assert all(p.grad is not None for p in wrapper.parameters() if p.requires_grad)


@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("conditioning", [False, True])
def test_three_training_steps(checkpoint, conditioning):
    model = build()
    aliases = parameter_aliases(model)
    if checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    batch = training_batch()
    batch["self_conditioning"].fill_(conditioning)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    for _ in range(3):
        optimizer.zero_grad()
        output = model(**batch)
        assert torch.isfinite(output["loss"])
        assert not output["first_pass_logits"].requires_grad
        output["loss"].backward()
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, missing
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
        optimizer.step()
        assert parameter_aliases(model) == aliases
    changed = [n for n, p in model.named_parameters() if not torch.equal(before[n], p)]
    for part in ("router.proj", "experts.gate_up_proj", "experts.down_proj", "mlp.", "self_conditioning"):
        assert any(part in n for n in changed), part


def test_checkpointing_gradient_equivalence():
    reference = build()
    candidate = copy.deepcopy(reference)
    candidate.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for model in (reference, candidate):
        model(**training_batch())["loss"].backward()
    for (name, ref), (other, test) in zip(reference.named_parameters(), candidate.named_parameters()):
        assert name == other
        if not ref.requires_grad:
            assert ref.grad is test.grad is None
            continue
        torch.testing.assert_close(test.grad, ref.grad, rtol=0, atol=0)


def test_decoder_only_gradient_reaches_encoder_cache():
    model = build()
    recorded = []

    def capture(_module, _args, output):
        for layer in output.past_key_values.layers:
            layer.keys.retain_grad()
            recorded.append(layer.keys)

    handle = model.backbone.model.encoder.register_forward_hook(capture)
    try:
        output = model(**training_batch())
        output["decoder_loss"].mean().backward()
    finally:
        handle.remove()
    assert len(recorded) == 6
    assert all(key.grad is not None and torch.isfinite(key.grad).all() and key.grad.abs().sum() > 0 for key in recorded)
    # The cache tensor itself proves this path; shared weight gradients alone do not.
    for keys in recorded:
        assert torch.count_nonzero(keys.grad[0, :, 2:, :]) == 0
        assert torch.count_nonzero(keys.grad[1, :, 4:, :]) == 0


def test_current_and_future_clean_tokens_do_not_leak():
    # Use FP64 expert matmuls: changing future routes changes the native FP32
    # expert GEMM batch shapes and can perturb prefix rounding by ~1e-7.
    # The separate activation-gradient check below proves graph isolation.
    model = build().double().eval()
    batch = training_batch()
    other = copy.deepcopy(batch)
    for row, start in enumerate(batch["prefix_lengths"]):
        mask = other["valid_mask"][row, start:]
        suffix = other["clean_input_ids"][row, start:]
        suffix[mask] = (suffix[mask] + 7) % 54 + 3
    with torch.no_grad():
        before, after = model(**batch), model(**other)
    torch.testing.assert_close(after["logits"], before["logits"], rtol=0, atol=0)
    assert not torch.equal(after["encoder_logits"], before["encoder_logits"])


def test_decoder_gradient_cannot_reach_future_encoder_inputs():
    model = build()
    recorded = []

    def capture(_module, _args, output):
        output.retain_grad()
        recorded.append(output)

    handle = model.backbone.model.encoder.language_model.embed_tokens.register_forward_hook(capture)
    batch = training_batch()
    try:
        model(**batch)["decoder_loss"].mean().backward()
    finally:
        handle.remove()
    assert len(recorded) == 1
    grad = recorded[0].grad
    assert grad is not None
    for row, start in enumerate(batch["prefix_lengths"]):
        assert torch.count_nonzero(grad[row, :start]) > 0
        assert torch.count_nonzero(grad[row, start:]) == 0


def test_disabled_self_conditioning_uses_zero_logits():
    model = build()
    batch = training_batch()
    batch["self_conditioning"].fill_(False)
    calls = []

    def capture(_module, _args, kwargs):
        calls.append(kwargs)

    handle = model.backbone.model.decoder.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        model(**batch)
    finally:
        handle.remove()
    assert len(calls) == 2
    assert "self_conditioning_logits" not in calls[0]
    logits = calls[1]["self_conditioning_logits"]
    assert not logits.requires_grad and torch.count_nonzero(logits) == 0
    assert "self_conditioning_mask" not in calls[1]


def test_cache_is_read_only_for_both_decoder_passes():
    model = build()
    snapshots = []

    def capture(_module, _args, output):
        snapshots.extend((layer.keys, layer.keys.detach().clone()) for layer in output.past_key_values.layers)

    handle = model.backbone.model.encoder.register_forward_hook(capture)
    try:
        model(**training_batch())["loss"].backward()
    finally:
        handle.remove()
    assert len(snapshots) == 6
    for original, saved in snapshots:
        torch.testing.assert_close(original, saved, rtol=0, atol=0)


def test_formula_uses_all_targets_and_per_example_reduction():
    logits = torch.tensor([[[2.0, -1.0], [0.0, 1.0], [3.0, 0.0]], [[0.0, 1.0], [4.0, 0.0], [0.0, 4.0]]]).double()
    logits.requires_grad_()
    labels = torch.tensor([[0, 1, 1], [1, 0, 0]])
    mask = torch.tensor([[True, True, True], [True, False, False]])
    loss = official_per_example_loss(logits, labels, mask)
    expected = torch.stack([F.cross_entropy(logits[0], labels[0]), F.cross_entropy(logits[1, :1], labels[1, :1])])
    torch.testing.assert_close(loss, expected, rtol=1e-14, atol=1e-14)
    assert not torch.isclose(loss.mean(), F.cross_entropy(logits[mask], labels[mask]))
    loss.mean().backward()
    assert torch.count_nonzero(logits.grad[~mask]) == 0


def test_empty_target_is_differentiable_zero():
    logits = torch.randn(2, 3, 7, dtype=torch.float64, requires_grad=True)
    loss = official_per_example_loss(logits, torch.zeros(2, 3, dtype=torch.long), torch.zeros(2, 3, dtype=torch.bool))
    assert torch.equal(loss, torch.zeros(2, dtype=torch.float64))
    loss.sum().backward()
    assert torch.count_nonzero(logits.grad) == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_long_padding_and_empty_canvas_have_finite_gradients(dtype):
    model = build().to(dtype)
    batch = training_batch()
    batch["clean_input_ids"][1, 4:] = 0
    batch["valid_mask"][1, 4:] = False
    batch["canvas_mask"][1] = False
    batch["encoder_target_mask"][1, 3:] = False
    output = model(**batch)
    assert torch.isfinite(output["loss"])
    assert output["decoder_loss"][1] == 0
    output["loss"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)


def test_forward_consumes_no_rng():
    model = build()
    batch = training_batch()
    state = torch.get_rng_state().clone()
    model(**batch)["loss"].backward()
    assert torch.equal(torch.get_rng_state(), state)


def test_native_hf_save_and_readback(tmp_path):
    from transformers import DiffusionGemmaForBlockDiffusion

    model = build().eval()
    batch = training_batch()
    with torch.no_grad():
        expected = model(**batch)
    aliases = parameter_aliases(model.backbone)
    model.backbone.save_pretrained(tmp_path)
    # HF does not serialize the requested runtime expert backend. Its default
    # may select grouped_mm on readback, changing the CPU arithmetic recipe.
    backbone = DiffusionGemmaForBlockDiffusion.from_pretrained(
        tmp_path, attn_implementation="eager", experts_implementation="eager"
    )
    freeze_non_text(backbone)
    restored = DiffusionGemmaTrainingModel(backbone, official_per_example_loss).eval()
    assert parameter_aliases(restored.backbone) == aliases
    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], parameter, rtol=0, atol=0, msg=name)
    align_cpu_parameter_storage(restored)
    assert parameter_aliases(restored.backbone) == aliases
    with torch.no_grad():
        actual = restored(**batch)
    for name in ("loss", "logits", "encoder_logits"):
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


@pytest.mark.parametrize("field", ["valid_mask", "canvas_mask", "encoder_target_mask", "self_conditioning"])
def test_reject_non_boolean_masks(field):
    batch = training_batch()
    batch[field] = batch[field].long()
    with pytest.raises(ValueError, match="boolean"):
        build()(**batch)


def test_reject_missing_shared_objective():
    with pytest.raises(TypeError, match="objective"):
        DiffusionGemmaTrainingModel(tiny_diffusiongemma(), None)


def test_requires_explicit_vision_freeze():
    with pytest.raises(ValueError, match="Freeze non-text"):
        DiffusionGemmaTrainingModel(tiny_diffusiongemma(), official_per_example_loss)


@pytest.mark.parametrize("case", ["empty_prefix", "padding_supervision", "out_of_vocab", "image_placeholder"])
def test_reject_invalid_training_contract(case):
    batch = training_batch()
    if case == "empty_prefix":
        batch["prefix_lengths"][0] = 0
    elif case == "padding_supervision":
        batch["encoder_target_mask"][1, -1] = True
    elif case == "out_of_vocab":
        batch["noisy_canvas_ids"][0, 0] = 64
    elif case == "image_placeholder":
        batch["clean_input_ids"][0, 0] = 61
    with pytest.raises(ValueError):
        build()(**batch)


def test_optimizer_and_sampler_resume(tmp_path):
    reference = build()
    optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    generator = torch.Generator().manual_seed(109)

    def step(model, opt, sched, rng):
        batch = replay_batch(rng)
        opt.zero_grad()
        output = model(**batch)
        output["loss"].backward()
        opt.step()
        sched.step()
        return batch, output["loss"].detach()

    step(reference, optimizer, scheduler, generator)
    path = tmp_path / "training.pt"
    torch.save(
        dict(
            model=reference.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            generator=generator.get_state(),
            torch_rng=torch.get_rng_state(),
            step=1,
        ),
        path,
    )
    expected_batch, expected_loss = step(reference, optimizer, scheduler, generator)
    restored = build()
    restored_opt = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    restored_sched = torch.optim.lr_scheduler.StepLR(restored_opt, step_size=1, gamma=0.9)
    state = torch.load(path, weights_only=True)
    restored.load_state_dict(state["model"])
    restored_opt.load_state_dict(state["optimizer"])
    restored_sched.load_state_dict(state["scheduler"])
    restored_rng = torch.Generator()
    restored_rng.set_state(state["generator"])
    torch.set_rng_state(state["torch_rng"])
    actual_batch, actual_loss = step(restored, restored_opt, restored_sched, restored_rng)
    assert state["step"] == 1
    for name in expected_batch:
        assert torch.equal(actual_batch[name], expected_batch[name]), name
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    for name, param in reference.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], param, rtol=0, atol=0)
    assert parameter_aliases(restored) == parameter_aliases(reference)
    assert restored_sched.state_dict() == scheduler.state_dict()
    for key, expected in optimizer.state_dict()["state"].items():
        for name, value in expected.items():
            torch.testing.assert_close(restored_opt.state_dict()["state"][key][name], value, rtol=0, atol=0)


def _dp_worker(rank, rendezvous, results):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        model = DistributedDataParallel(build())
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
        batch = training_batch()
        # Unequal target lengths distinguish per-example means from a global
        # valid-token average, for both the decoder and the encoder objectives.
        batch["canvas_mask"][1, 2:] = False
        batch = {key: value[rank : rank + 1] for key, value in batch.items()}
        model(**batch)["loss"].backward()
        gradients = {name: param.grad.clone() for name, param in model.module.named_parameters() if param.requires_grad}
        optimizer.step()
        torch.save(dict(model=model.module.state_dict(), gradients=gradients), f"{results}/rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_two_process_gloo_matches_accumulation(tmp_path, single_cpu_thread):
    import torch.multiprocessing as mp

    reference = build()
    optimizer = torch.optim.SGD(reference.parameters(), lr=1e-2)
    batch = training_batch()
    batch["canvas_mask"][1, 2:] = False
    for row in range(2):
        microbatch = {key: value[row : row + 1] for key, value in batch.items()}
        (reference(**microbatch)["loss"] / 2).backward()
    expected_grads = {name: param.grad.clone() for name, param in reference.named_parameters() if param.requires_grad}
    optimizer.step()
    mp.spawn(_dp_worker, args=(str(tmp_path / "gloo-store"), str(tmp_path)), nprocs=2, join=True)
    for rank in range(2):
        actual = torch.load(tmp_path / f"rank{rank}.pt", weights_only=True)
        for name, value in reference.state_dict().items():
            torch.testing.assert_close(actual["model"][name], value, rtol=0, atol=0, msg=name)
        for name, grad in expected_grads.items():
            torch.testing.assert_close(actual["gradients"][name], grad, rtol=0, atol=0, msg=name)
