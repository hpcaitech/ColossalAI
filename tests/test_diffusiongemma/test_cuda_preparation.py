"""Single-GPU native-HF baseline contracts, not shared-MoE/plugin L2 acceptance."""

import copy

import pytest
import torch

from examples.language.diffusiongemma.training import DiffusionGemmaTrainingModel, freeze_non_text, parameter_aliases
from tests.test_diffusiongemma.reference import official_per_example_loss, tiny_diffusiongemma, training_batch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def build(dtype):
    torch.manual_seed(17)
    backbone = tiny_diffusiongemma()
    freeze_non_text(backbone)
    return DiffusionGemmaTrainingModel(backbone, official_per_example_loss).to(device="cuda", dtype=dtype)


def batch_on_cuda():
    return {name: tensor.cuda() for name, tensor in training_batch().items()}


def assert_gradients(model):
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
        else:
            assert parameter.grad is None, name


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("conditioning", [False, True])
def test_cuda_three_training_steps(dtype, checkpoint, conditioning):
    model = build(dtype)
    aliases = parameter_aliases(model)
    if checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    batch = batch_on_cuda()
    batch["self_conditioning"].fill_(conditioning)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, eps=1e-6)
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        output = model(**batch)
        for name in (
            "loss",
            "decoder_loss",
            "encoder_loss",
            "logits",
            "encoder_logits",
        ):
            assert torch.isfinite(output[name]).all(), name
        assert not output["first_pass_logits"].requires_grad
        output["loss"].backward()
        assert_gradients(model)
        optimizer.step()
        assert parameter_aliases(model) == aliases
        assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    changed = [name for name, parameter in model.named_parameters() if not torch.equal(parameter, before[name])]
    for part in (
        "router.proj",
        "experts.gate_up_proj",
        "experts.down_proj",
        "mlp.",
        "self_conditioning",
    ):
        assert any(part in name for name in changed), part
    assert all(
        torch.equal(parameter, before[name])
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_checkpointing_preserves_gradients(dtype):
    reference = build(dtype)
    candidate = copy.deepcopy(reference)
    candidate.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    batch = batch_on_cuda()
    expected = reference(**batch)
    actual = candidate(**batch)
    torch.testing.assert_close(actual["loss"], expected["loss"], rtol=0, atol=0)
    expected["loss"].backward()
    actual["loss"].backward()
    assert_gradients(reference)
    assert_gradients(candidate)
    for (name, parameter), (other, restored) in zip(reference.named_parameters(), candidate.named_parameters()):
        assert name == other
        if parameter.requires_grad:
            torch.testing.assert_close(restored.grad, parameter.grad, rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_cache_gradient_visibility_and_self_conditioning(dtype):
    model = build(dtype)
    cache = []
    calls = []

    def capture_cache(_module, _args, output):
        for layer in output.past_key_values.layers:
            layer.keys.retain_grad()
            cache.append((layer.keys, layer.keys.detach().clone()))

    def capture_decoder(_module, _args, kwargs):
        calls.append(kwargs)

    encoder_hook = model.backbone.model.encoder.register_forward_hook(capture_cache)
    decoder_hook = model.backbone.model.decoder.register_forward_pre_hook(capture_decoder, with_kwargs=True)
    batch = batch_on_cuda()
    try:
        output = model(**batch)
        output["decoder_loss"].mean().backward()
    finally:
        encoder_hook.remove()
        decoder_hook.remove()
    assert len(cache) == 6 and len(calls) == 2
    assert "self_conditioning_logits" not in calls[0]
    conditioning = calls[1]["self_conditioning_logits"]
    assert not conditioning.requires_grad
    torch.testing.assert_close(conditioning[0], output["first_pass_logits"][0], rtol=0, atol=0)
    assert torch.count_nonzero(conditioning[1]) == 0
    assert "self_conditioning_mask" not in calls[1]
    for keys, snapshot in cache:
        torch.testing.assert_close(keys, snapshot, rtol=0, atol=0)
        assert keys.grad is not None and torch.isfinite(keys.grad).all()
        for row, prefix in enumerate(batch["prefix_lengths"].tolist()):
            assert torch.count_nonzero(keys.grad[row, :, :prefix]) > 0
            assert torch.count_nonzero(keys.grad[row, :, prefix:]) == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_long_padding_and_empty_canvas_have_finite_gradients(dtype):
    model = build(dtype)
    batch = batch_on_cuda()
    batch["clean_input_ids"][1, 4:] = 0
    batch["valid_mask"][1, 4:] = False
    batch["canvas_mask"][1] = False
    batch["encoder_target_mask"][1, 3:] = False
    output = model(**batch)
    assert torch.isfinite(output["loss"])
    assert output["decoder_loss"][1] == 0
    output["loss"].backward()
    assert_gradients(model)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_native_policy_preserves_parameter_identity(dtype):
    from transformers.models.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaTextExperts

    from colossalai.shardformer import ShardConfig, ShardFormer
    from colossalai.shardformer.policies.diffusion_gemma import DiffusionGemmaPolicy

    model = build(dtype)
    original = dict(model.named_parameters())
    aliases = parameter_aliases(model)
    model, _ = ShardFormer(ShardConfig(enable_tensor_parallelism=False)).optimize(model, policy=DiffusionGemmaPolicy())
    assert original.keys() == dict(model.named_parameters()).keys()
    assert all(parameter is original[name] for name, parameter in model.named_parameters())
    assert parameter_aliases(model) == aliases
    assert all(isinstance(layer.experts, DiffusionGemmaTextExperts) for layer in model.backbone.model.decoder.layers)
    model(**batch_on_cuda())["loss"].backward()
    assert_gradients(model)
